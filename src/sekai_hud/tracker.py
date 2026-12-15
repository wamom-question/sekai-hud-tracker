"""Live tracking state machine (frame in -> overlay state out).

Design (revised after live testing): judgment words during play are
NOT read.  They display too briefly and are occluded too often for
the counts to be trustworthy, and a wrong "AP over" on stream is
worse than no live count.  Instead:

- Song start: recognize the jacket (title + difficulty + level) and
  show it until the result screen.
- During play: watch only the combo display.  A combo break (width
  collapse) ends FC; nothing else is claimed live.  AP cannot be
  known from the combo, so it is only judged at the result.
- Visibility: the overlay shows nothing at startup.  It appears when
  the song-start jacket is recognized, stays through play and the
  result screen, and hides again once the result screen is left
  (back to song select, where many jackets are on screen) or after
  15s on an unrecognized screen (quit mid-song; the LIVE CLEAR to
  result gap measured ~9s, so the timeout must exceed that).
- Result screen: read the judgment counts and compute the rank-match
  score (PERFECT 3 / GREAT 2 / GOOD 1 / BAD,MISS 0), the point loss
  (GREAT -1 / GOOD -2 / BAD,MISS -3), ALL PERFECT (only PERFECT) and
  FULL COMBO (only PERFECT/GREAT).

Combo-break detection runs with a short lag (``lag_sec``) because the
width collapse completes slightly after the breaking judgment.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from .calibration import Calibration
from .combo import combo_width, find_resets
from .judgment import is_playing
from .result_reader import (
    is_all_perfect,
    is_full_combo,
    point_loss,
    rank_score,
    read_counts,
)
from .rank import diff_offset, read_rank, read_rank_result
from .room import recognize_room_id
from .song import (SongDatabase, recognize_song, recognize_song_result,
                   recognize_song_rank_result)


def _is_dialog(warped_canonical: np.ndarray) -> bool:
    """Large white dialog in the centre (e.g. reward popup)."""
    centre = warped_canonical[400:1300, 500:1900]
    hsv = cv2.cvtColor(centre, cv2.COLOR_BGR2HSV)
    white = (hsv[:, :, 2] > 220) & (hsv[:, :, 1] < 60)
    return float(white.mean()) > 0.45


@dataclass
class Tracker:
    calibration: Calibration
    digit_templates: dict
    result_label_template: np.ndarray
    song_db: SongDatabase = field(default_factory=SongDatabase)
    lag_sec: float = 0.8

    state: str = "waiting"  # waiting | playing | result
    visible: bool = False
    song: dict | None = None
    fc_alive: bool = True
    combo_breaks: int = 0
    result: dict | None = None
    _samples: deque = field(default_factory=deque)  # (t, combo_width)
    _processed_until: float = -1.0
    _breaks_noted: set = field(default_factory=set)
    _last_slow_check: float = 0.0
    _was_playing: bool = False
    _pending_song: dict | None = None
    room_id: str | None = None
    _room_seen_at: float | None = None
    rank: dict | None = None
    counters: dict = field(default_factory=lambda: {
        "win": 0, "lose": 0, "draw": 0, "ap": 0, "fc": 0})
    diff_series: list = field(default_factory=list)
    _diff_last_t: float = 0.0
    _diff_seen_at: float | None = None
    _rank_result_sig: str | None = None
    # Counter keys this match has already added (e.g. ["win", "fc"]).
    # Kept so a corrected re-read replaces the contribution instead
    # of adding a second one on top of the misread.
    _rank_counted: list = field(default_factory=list)
    _result_seen: bool = False
    _result_gone_checks: int = 0
    _other_since: float | None = None

    def reset(self, keep_session: bool = False) -> None:
        self.state = "waiting"
        self.visible = False
        if not keep_session or self.rank is None:
            self.song = None
        self.fc_alive = True
        self.combo_breaks = 0
        self.result = None
        self._samples.clear()
        self._processed_until = -1.0
        self._breaks_noted.clear()
        self._was_playing = False
        self._result_seen = False
        self._result_gone_checks = 0
        self._other_since = None
        self.room_id = None
        self._room_seen_at = None
        if not keep_session:
            self.rank = None
            self.counters = {"win": 0, "lose": 0, "draw": 0, "ap": 0, "fc": 0}
            self.diff_series = []
            self._rank_result_sig = None
            self._rank_counted = []

    def _new_song(self, song: dict) -> None:
        self.visible = True
        self._result_seen = False
        self._result_gone_checks = 0
        self._other_since = None
        self.song = song
        self.fc_alive = True
        self.combo_breaks = 0
        self.result = None
        self._samples.clear()
        self._processed_until = -1.0
        self._breaks_noted.clear()
        if song is not None and not self.rank:
            self.diff_series = []
            self._rank_result_sig = None
            self._rank_counted = []

    # -- per-frame entry point -------------------------------------------
    def feed_frame(self, frame: np.ndarray, t: float | None = None) -> dict:
        t = time.monotonic() if t is None else t
        warped_half = self.calibration.warp(frame, scale=0.5)
        playing = is_playing(warped_half)
        offset = diff_offset(warped_half) if self.rank else None
        if offset is not None:
            self._diff_seen_at = t
            # Rank-match play: sample the YOU/RIVAL bar boundary
            # (top-left only, cheap) for the situation graph.
            playing = True
            if t - self._diff_last_t >= 0.25:
                self._diff_last_t = t
                # Bar boundary moves ~3.7 half-size px per diff point
                # (measured +5 -> 18px, +9 -> 34px); the on-screen
                # number is an integer, so store the estimate as int.
                self.diff_series.append(int(round(offset / 3.7)))
                self.diff_series = self.diff_series[-240:]

        if playing and not self._was_playing and self.state == "result":
            # Next song started without a recognized song-start screen.
            self._new_song(self.song)
        self._was_playing = playing

        if playing:
            self._other_since = None
            self.state = "playing"
            self._samples.append((t, combo_width(warped_half)))
            self._process_lagged(t)
        elif self.state == "playing":
            self._flush()
            self.state = "waiting"

        if not playing and t - self._last_slow_check >= (0.5 if self.rank else 1.0):
            self._last_slow_check = t
            self._check_slow_screens(frame, t)

        return self.snapshot(t)

    # -- combo breaks ------------------------------------------------------
    def _process_lagged(self, now: float) -> None:
        horizon = now - self.lag_sec
        if horizon <= self._processed_until:
            return
        times = [s[0] for s in self._samples]
        widths = [s[1] for s in self._samples]
        for r in find_resets(times, widths):
            # Only breaks newly entering the processed window.  The
            # sliding sample buffer makes find_resets re-report old
            # breaks with slightly shifted times, so re-noting by
            # timestamp alone would count them many times.
            if self._processed_until < r <= horizon:
                self.combo_breaks += 1
                self.fc_alive = False
        self._processed_until = horizon
        while self._samples and self._samples[0][0] < horizon - 5.0:
            self._samples.popleft()

    def _flush(self) -> None:
        if self._samples:
            self._process_lagged(self._samples[-1][0] + self.lag_sec + 1.0)

    # -- song-start / result screens (checked once a second) ---------------
    def _check_slow_screens(self, frame: np.ndarray, t: float) -> None:
        warped = self.calibration.warp(frame, scale=1.0)

        room = recognize_room_id(warped)
        if room is not None:
            self.room_id = room
            self._room_seen_at = t

        rank = read_rank(warped)
        if rank is not None:
            if rank["class"] is None and self.rank:
                rank["class"] = self.rank.get("class")
            self.rank = rank
            self.visible = True
            self._other_since = None
            # Back on the rank screen: previous match display clears.
            self.song = None
            self.result = None
            self.diff_series = []
            self._diff_seen_at = None
            self._rank_result_sig = None
            self._rank_counted = []
            self.state = "waiting"
            return

        rank_result = read_rank_result(warped, self.digit_templates)
        if rank_result is not None:
            # Cross-check with the final diff: a clear negative diff
            # cannot be a WIN (template misread through the camera).
            if self.diff_series and rank_result["outcome"] in ("WIN", "LOSE"):
                final = self.diff_series[-1]
                if final <= -2 and rank_result["outcome"] == "WIN":
                    rank_result["outcome"] = "LOSE"
                elif final >= 2 and rank_result["outcome"] == "LOSE":
                    rank_result["outcome"] = "WIN"
            jacket_song = recognize_song_rank_result(warped, self.song_db)
            if jacket_song is not None:
                difficulty = (self.song or {}).get("difficulty")
                level = jacket_song["levels"].get(
                    difficulty.lower()) if difficulty else None
                self.song = {"title": jacket_song["title"],
                             "difficulty": difficulty if level else None,
                             "level": level,
                             "distance": jacket_song["distance"]}
            counts = rank_result["counts"]
            self.result = {
                "counts": counts,
                "rank_score": rank_score(counts),
                "point_loss": point_loss(counts),
                "all_perfect": is_all_perfect(counts),
                "full_combo": is_full_combo(counts),
                "min_score": rank_result["min_score"],
                "outcome": rank_result["outcome"],
            }
            sig = rank_result["outcome"] + str(counts)
            if sig != self._rank_result_sig:
                self._rank_result_sig = sig
                # Replace this match's previous contribution: a re-read
                # that flips WIN->LOSE (or changes AP/FC) must not leave
                # the first, wrong increment in the persistent counters.
                for key in self._rank_counted:
                    self.counters[key] = max(0, self.counters[key] - 1)
                counted = [rank_result["outcome"].lower()]
                if is_all_perfect(counts):
                    counted.append("ap")
                elif is_full_combo(counts):
                    counted.append("fc")
                for key in counted:
                    self.counters[key] += 1
                self._rank_counted = counted
            self.visible = True
            self._result_seen = True
            self._result_gone_checks = 0
            self.state = "result"
            return

        song = None if self.state == "result" else recognize_song(
            warped, self.song_db, relaxed=self.rank is not None)
        if song is not None:
            same = (self.song is not None
                    and song["title"] == self.song["title"]
                    and song["difficulty"] == self.song.get("difficulty")
                    and self.state != "result")
            if same:
                self._pending_song = None
            elif self._pending_song is not None \
                    and song["title"] == self._pending_song["title"] \
                    and song["difficulty"] == self._pending_song["difficulty"]:
                # Same jacket+difficulty on two consecutive checks:
                # accept.  Single-frame false matches never update.
                self._pending_song = None
                self._new_song(song)
            else:
                self._pending_song = song
                return
            self.visible = True
            self._other_since = None
            self.state = "waiting"
            return
        self._pending_song = None

        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        roi = gray[800:1050, 200:700]
        score = float(
            cv2.matchTemplate(roi, self.result_label_template,
                              cv2.TM_CCOEFF_NORMED).max()
        )
        if score < 0.75:
            self._note_other_screen(t, warped)
            return
        counts = read_counts(warped, self.digit_templates,
                             self.result_label_template)
        values = {label: c["value"] for label, c in counts.items()}
        if any(v is None for v in values.values()):
            self._note_other_screen(t, warped)
            return
        candidate = {
            "counts": values,
            "rank_score": rank_score(values),
            "point_loss": point_loss(values),
            "all_perfect": is_all_perfect(values),
            "full_combo": is_full_combo(values),
            "min_score": min(c["min_score"] for c in counts.values()),
        }
        # Re-read every second; keep the most confident read.
        if self.result is None or candidate["min_score"] > self.result["min_score"]:
            self.result = candidate
        if self.song is None:
            self.song = recognize_song_result(warped, self.song_db)
        self.visible = True
        self._result_seen = True
        self._result_gone_checks = 0
        self._other_since = None
        self.state = "result"

    def _note_other_screen(self, t: float,
                           warped: np.ndarray | None = None) -> None:
        """Neither song-start, playing, nor result (e.g. song select).

        Transition screens between play and result (ALL PERFECT!!,
        LIVE CLEAR!) and dialogs over the result (reward popup) must
        keep the song display up; only leaving to song select hides it.
        """
        if not self.visible:
            return
        if warped is not None and _is_dialog(warped):
            # Reward popup etc. over the result screen.
            self._result_gone_checks = 0
            self._other_since = None
            return
        if self._result_seen:
            # Left the result screen: back to select/home, hide.
            self._result_gone_checks += 1
            if self._result_gone_checks >= 2:
                self.reset(keep_session=True)
            return
        if self._other_since is None:
            self._other_since = t
        elif t - self._other_since >= (25.0 if self.rank else 15.0):
            # Quit mid-song or similar.  The LIVE CLEAR -> result gap
            # measured ~9s, so this must stay comfortably above it.
            self.reset(keep_session=True)

    # -- overlay state ------------------------------------------------------
    def snapshot(self, t: float | None = None) -> dict:
        t = time.monotonic() if t is None else t
        # Room ID stays up for 4 minutes after it was last recognized
        # on the MATCHING screen, then disappears.
        room_id = self.room_id
        if room_id is not None and self._room_seen_at is not None \
                and t - self._room_seen_at > 240:
            room_id = None
            self.room_id = None
            self._room_seen_at = None
        return {
            "visible": self.visible,
            "state": self.state,
            "song": self.song,
            "fc_alive": self.fc_alive,
            "combo_breaks": self.combo_breaks,
            "result": self.result,
            "room_id": room_id,
            "rank": self.rank,
            "counters": self.counters,
            # Graph only on rank-match screens: while the YOU/RIVAL
            # bar was seen recently, or on the rank result.  Solo /
            # multi play (LIFE bar etc.) must not show it.
            "diff_series": self.diff_series if (
                (self._diff_seen_at is not None
                 and t - self._diff_seen_at < 10)
                or (self.result and self.result.get("outcome"))
            ) else [],
        }
