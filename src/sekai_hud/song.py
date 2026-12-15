"""Song recognition from jacket art at song start.

The song-start screen shows the jacket large at bottom-left with the
difficulty label under it, for a few seconds before the chart starts.
We crop that jacket, compute a perceptual hash, and match it against
a local database of jacket hashes + titles + difficulty levels
(``data/songs.json``).  Artwork and master data are not bundled:
each user downloads them once from the settings page and only the
hashes are kept (see ``song_data.py``).

Difficulty is read from the difficulty word printed on the bar under
the jacket, by template matching on a brightness/unsaturation feature
image (white text on a saturated bar).  Colour alone proved unreliable
through the camera (white balance / washout), so the bar colour --
hues measured from real screenshots for all six difficulties -- is
only a fallback when the word match is weak.  The play level then
comes from the database.

The same jacket crop also exists on the result screen (top-left), so
recognition can be retried there if the song-start screen was missed.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

_DB_PATH = Path("data/songs.json")

# Jacket ROI on the song-start screen, canonical (2388x1668) coords.
START_JACKET_ROI = (1060, 1565, 165, 670)  # y0, y1, x0, x1
# Difficulty bar under the jacket.
START_DIFFICULTY_ROI = (1545, 1605, 90, 640)
# Jacket ROI on the result screen.
RESULT_JACKET_ROI = (40, 180, 290, 430)
# Rank result: jacket sits between the WIN/LOSE banners, top centre.
RANK_RESULT_JACKET_ROI = (35, 205, 1105, 1285)

# Difficulty bar colours in HSV hue (OpenCV 0-179), approximate.
# Measured from song-start screenshots (OpenCV hue 0-179).
_DIFFICULTY_HUES = {
    "EASY": 75,     # green
    "NORMAL": 97,   # cyan-blue
    "HARD": 24,     # yellow
    "EXPERT": 172,  # red-pink
    "MASTER": 144,  # saturated magenta
    "APPEND": 155,  # pale pink
}


def phash(image: np.ndarray) -> int:
    """64-bit DCT perceptual hash of a BGR/gray image."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    small = cv2.resize(gray, (32, 32)).astype(np.float32)
    dct = cv2.dct(small)[:8, :8]
    median = np.median(dct[1:, :])
    bits = (dct > median).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def _hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


class SongDatabase:
    def __init__(self, path: Path = _DB_PATH):
        self.songs: list[dict] = []
        if path.exists():
            self.songs = json.loads(path.read_text(encoding="utf-8"))

    def match_jacket(self, jacket_bgr: np.ndarray,
                     max_distance: int = 18) -> dict | None:
        """Nearest song by jacket hash, or None if nothing is close."""
        if not self.songs or jacket_bgr.size == 0:
            return None
        query = phash(jacket_bgr)
        best, best_dist = None, 65
        for song in self.songs:
            dist = _hamming(query, int(song["phash"], 16))
            if dist < best_dist:
                best, best_dist = song, dist
        if best is None or best_dist > max_distance:
            return None
        return {**best, "distance": best_dist}


_DIFFICULTY_TEMPLATES: dict[str, np.ndarray] | None = None


def _difficulty_templates() -> dict[str, np.ndarray]:
    global _DIFFICULTY_TEMPLATES
    if _DIFFICULTY_TEMPLATES is None:
        here = Path(__file__).parent / "templates"
        _DIFFICULTY_TEMPLATES = {}
        for name in ("EASY", "NORMAL", "HARD", "EXPERT", "MASTER", "APPEND"):
            img = cv2.imread(str(here / f"difficulty_{name.lower()}.png"),
                             cv2.IMREAD_GRAYSCALE)
            if img is not None:
                _DIFFICULTY_TEMPLATES[name] = img.astype(np.float32) / 255.0
    return _DIFFICULTY_TEMPLATES


def _difficulty_feature(warped_canonical: np.ndarray) -> np.ndarray:
    """Bright-and-unsaturated feature: white text high, coloured bar low."""
    roi = warped_canonical[1545:1615, 90:560]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    return (hsv[:, :, 2].astype(np.float32) / 255.0) * (
        (255 - hsv[:, :, 1].astype(np.float32)) / 255.0)


def classify_difficulty_text(warped_canonical: np.ndarray) -> tuple[str | None, float]:
    """Difficulty word template match; returns (name, score)."""
    feature = _difficulty_feature(warped_canonical)
    best, best_score = None, -1.0
    for name, tpl in _difficulty_templates().items():
        score = float(cv2.matchTemplate(feature, tpl,
                                        cv2.TM_CCOEFF_NORMED).max())
        if score > best_score:
            best, best_score = name, score
    return best, best_score


def classify_difficulty(warped_canonical: np.ndarray) -> str | None:
    """Difficulty: word template first, bar colour as fallback."""
    name, score = classify_difficulty_text(warped_canonical)
    if name is not None and score >= 0.70:
        return name
    return _classify_difficulty_colour(warped_canonical)


def _classify_difficulty_colour(warped_canonical: np.ndarray) -> str | None:
    """Difficulty from the coloured bar under the song-start jacket."""
    y0, y1, x0, x1 = START_DIFFICULTY_ROI
    roi = warped_canonical[y0:y1, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # Saturated, bright pixels are the bar; background is muted purple.
    mask = (hsv[:, :, 1] > 120) & (hsv[:, :, 2] > 100)
    if mask.sum() < 200:
        return None
    hue = float(np.median(hsv[:, :, 0][mask]))
    saturation = float(np.median(hsv[:, :, 1][mask]))
    # APPEND's pale pink vs MASTER's saturated magenta.
    if 135 <= hue <= 165:
        return "APPEND" if saturation < 170 else "MASTER"
    return min(
        _DIFFICULTY_HUES,
        key=lambda name: min(abs(hue - _DIFFICULTY_HUES[name]),
                             180 - abs(hue - _DIFFICULTY_HUES[name])),
    )


def _match_with_shifts(warped: np.ndarray, roi: tuple, db: SongDatabase,
                       max_distance: int = 12) -> dict | None:
    # True matches measured at distance 5-11; looser thresholds let
    # other screens (song select, play background) false-match.
    """Match a jacket ROI, tolerating calibration residual via shifts."""
    y0, y1, x0, x1 = roi
    best = None
    for dy in (-30, -15, 0, 15, 30):
        for dx in (-30, -15, 0, 15, 30):
            crop = warped[max(0, y0 + dy):y1 + dy, max(0, x0 + dx):x1 + dx]
            match = db.match_jacket(crop, max_distance=64)
            if match and (best is None or match["distance"] < best["distance"]):
                best = match
    if best is None or best["distance"] > max_distance:
        return None
    return best


def recognize_song(warped_canonical: np.ndarray,
                   db: SongDatabase, relaxed: bool = False) -> dict | None:
    """Recognize song + difficulty from a song-start warped frame.

    Jacket alone false-matches on other screens (song select, unit
    confirmation, play background), so a song is only accepted when
    the jacket AND the difficulty word are both detected, and that
    difficulty actually exists for the matched song.
    """
    match = _match_with_shifts(warped_canonical, START_JACKET_ROI, db,
                               max_distance=14 if relaxed else 12)
    if match is None:
        return None
    difficulty, score = classify_difficulty_text(warped_canonical)
    if difficulty is None or score < 0.70:
        if not relaxed:
            return None
        # Rank-match song-start: difficulty label is smaller and the
        # word template does not fit; colour classification measured
        # correct there.  Still a jacket+difficulty set.
        difficulty = classify_difficulty(warped_canonical)
        if difficulty is None:
            return None
    level = match.get("levels", {}).get(difficulty.lower())
    if level is None:
        return None
    return {
        "title": match["title"],
        "difficulty": difficulty,
        "level": level,
        "distance": match["distance"],
        "difficulty_score": round(score, 3),
    }


def recognize_song_result(warped_canonical: np.ndarray,
                          db: SongDatabase) -> dict | None:
    """Retry song recognition from the result-screen jacket (no difficulty)."""
    match = _match_with_shifts(warped_canonical, RESULT_JACKET_ROI, db,
                               max_distance=8)
    if match is None:
        return None
    return {"title": match["title"], "difficulty": None, "level": None,
            "distance": match["distance"]}


def recognize_song_rank_result(warped_canonical: np.ndarray,
                               db: SongDatabase) -> dict | None:
    """Song from the rank-result centre jacket (no difficulty shown).

    The loading screen before the rank result false-matches jackets
    (blue background read as a NORMAL song), so the result jacket is
    the reliable place to correct the title.
    """
    match = _match_with_shifts(warped_canonical,
                               RANK_RESULT_JACKET_ROI, db,
                               max_distance=12)
    if match is None:
        return None
    return {"title": match["title"], "difficulty": None, "level": None,
            "levels": match.get("levels", {}),
            "distance": match["distance"]}
