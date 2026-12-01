"""Font management: download static TTFs from Google Fonts when missing."""
from __future__ import annotations

import re
import urllib.request
from functools import lru_cache
from pathlib import Path

from PIL import ImageFont

FONT_DIR = Path(__file__).resolve().parent.parent / "fonts"

# file name -> (Google Fonts family, weight)
FONTS = {
    "Montserrat-Regular.ttf": ("Montserrat", 400),
    "Montserrat-SemiBold.ttf": ("Montserrat", 600),
    "Montserrat-Bold.ttf": ("Montserrat", 700),
    "ArchivoBlack-Regular.ttf": ("Archivo Black", 400),
}

_CSS_API = "https://fonts.googleapis.com/css2?family={family}:wght@{weight}"
# A non-browser User-Agent makes the CSS API return plain TrueType URLs.
_UA = {"User-Agent": "Mozilla/4.0 (compatible; poster-tool)"}


def _download(name: str) -> Path:
    family, weight = FONTS[name]
    css_url = _CSS_API.format(family=family.replace(" ", "+"), weight=weight)
    req = urllib.request.Request(css_url, headers=_UA)
    css = urllib.request.urlopen(req, timeout=30).read().decode()
    m = re.search(r"url\((https://[^)]+\.ttf)\)", css)
    if not m:
        raise RuntimeError(f"No TTF found for {family} {weight} in Google Fonts response")
    data = urllib.request.urlopen(urllib.request.Request(m.group(1), headers=_UA), timeout=60).read()
    FONT_DIR.mkdir(parents=True, exist_ok=True)
    path = FONT_DIR / name
    path.write_bytes(data)
    return path


def ensure_fonts() -> None:
    for name in FONTS:
        if not (FONT_DIR / name).exists():
            print(f"  downloading font {name} ...")
            _download(name)


@lru_cache(maxsize=64)
def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    path = FONT_DIR / name
    if not path.exists():
        _download(name)
    return ImageFont.truetype(str(path), max(1, int(round(size))))


def size_for_cap_height(name: str, cap_px: float) -> int:
    """Font size (px) whose capital 'H' is cap_px tall."""
    ref = font(name, 1000)
    l, t, r, b = ref.getbbox("H", anchor="ls")
    return max(1, int(round(cap_px * 1000 / (b - t))))
