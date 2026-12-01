"""Hand-drawn national flags with official proportions and colours.

Every flag is drawn at 4x supersampling and downsampled with Lanczos,
so edges stay crisp at any print size.
"""
from __future__ import annotations

import math

from PIL import Image, ImageDraw

SS = 4  # supersampling factor

# ratio = height / width
FLAG_SPECS = {
    "SE": 10 / 16, "DE": 3 / 5, "GB": 1 / 2, "US": 10 / 19, "IT": 2 / 3,
    "JP": 2 / 3, "FR": 2 / 3, "NL": 2 / 3, "AT": 2 / 3, "BE": 13 / 15,
    "CH": 1.0, "DK": 28 / 37, "NO": 16 / 22, "FI": 11 / 18,
}
ALIASES = {"UK": "GB", "USA": "US", "GER": "DE", "SWE": "SE", "ITA": "IT", "JPN": "JP",
           "FRA": "FR", "NED": "NL", "NLD": "NL", "AUT": "AT", "BEL": "BE", "SUI": "CH"}


def _star(draw, cx, cy, r_outer, fill, rotation=-math.pi / 2):
    r_inner = r_outer * math.sin(math.radians(18)) / math.sin(math.radians(126))
    pts = []
    for i in range(10):
        r = r_outer if i % 2 == 0 else r_inner
        a = rotation + i * math.pi / 5
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    draw.polygon(pts, fill=fill)


def _nordic(d, w, h, bg, cross, cross_w, cross_x, inner=None, inner_w=None):
    """Nordic cross. cross_x / cross_w are fractions of width, centred vertically."""
    d.rectangle([0, 0, w, h], fill=bg)
    cw = cross_w * w
    cx = cross_x * w
    d.rectangle([cx, 0, cx + cw, h], fill=cross)
    d.rectangle([0, h / 2 - cw / 2, w, h / 2 + cw / 2], fill=cross)
    if inner:
        iw = inner_w * w
        off = (cw - iw) / 2
        d.rectangle([cx + off, 0, cx + off + iw, h], fill=inner)
        d.rectangle([0, h / 2 - iw / 2, w, h / 2 + iw / 2], fill=inner)


def _tricolour(d, w, h, colours, vertical=True):
    n = len(colours)
    for i, c in enumerate(colours):
        if vertical:
            d.rectangle([w * i / n, 0, w * (i + 1) / n, h], fill=c)
        else:
            d.rectangle([0, h * i / n, w, h * (i + 1) / n], fill=c)


def _band(d, x0, y0, x1, y1, width, fill):
    dx, dy = x1 - x0, y1 - y0
    L = math.hypot(dx, dy)
    nx, ny = -dy / L * width / 2, dx / L * width / 2
    d.polygon([(x0 + nx, y0 + ny), (x1 + nx, y1 + ny), (x1 - nx, y1 - ny), (x0 - nx, y0 - ny)], fill=fill)


def _gb(d, w, h):
    """Union Flag 1:2 (units of h/30): white saltire 6u, red saltire 2u
    counterchanged (broad white 3u uppermost at the hoist), white cross 10u,
    red cross 6u."""
    blue, red, white = "#012169", "#C8102E", "#FFFFFF"
    u = h / 30
    cx, cy = w / 2, h / 2
    d.rectangle([0, 0, w, h], fill=blue)
    _band(d, 0, 0, w, h, 6 * u, white)
    _band(d, 0, h, w, 0, 6 * u, white)
    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):  # the four arms
        vx, vy = sx * w / 2, sy * h / 2
        L = math.hypot(vx, vy)
        vx, vy = vx / L, vy / L
        # offset visually clockwise around the centre: on the hoist side the
        # broad white lies uppermost, the red below it
        ox, oy = -vy * u, vx * u
        ex, ey = cx + vx * L * 1.2, cy + vy * L * 1.2
        _band(d, cx + ox, cy + oy, ex + ox, ey + oy, 2 * u, red)
    d.rectangle([cx - 5 * u, 0, cx + 5 * u, h], fill=white)
    d.rectangle([0, cy - 5 * u, w, cy + 5 * u], fill=white)
    d.rectangle([cx - 3 * u, 0, cx + 3 * u, h], fill=red)
    d.rectangle([0, cy - 3 * u, w, cy + 3 * u], fill=red)


def _us(d, w, h):
    red, white, blue = "#B22234", "#FFFFFF", "#3C3B6E"
    A = h  # hoist
    stripe = A / 13
    for i in range(13):
        d.rectangle([0, i * stripe, w, (i + 1) * stripe], fill=red if i % 2 == 0 else white)
    C, D = 7 * stripe, 0.76 * A
    d.rectangle([0, 0, D, C], fill=blue)
    E = F = 0.054 * A
    G = H = 0.063 * A
    K = 0.0616 * A
    for row in range(9):
        y = E + row * F
        n = 6 if row % 2 == 0 else 5
        for col in range(n):
            x = H + (col * 2 + (0 if row % 2 == 0 else 1)) * G
            _star(d, x, y, K / 2, white)


def _draw(code: str, w: int, h: int) -> Image.Image:
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    if code == "SE":
        # 5-2-9 horizontally, 4-2-4 vertically
        _nordic(d, w, h, "#006AA7", "#FECC02", 2 / 16, 5 / 16)
    elif code == "DK":
        _nordic(d, w, h, "#C8102E", "#FFFFFF", 4 / 37, 12 / 37)
    elif code == "NO":
        _nordic(d, w, h, "#BA0C2F", "#FFFFFF", 4 / 22, 6 / 22, "#00205B", 2 / 22)
    elif code == "FI":
        _nordic(d, w, h, "#FFFFFF", "#002F6C", 3 / 18, 5 / 18)
    elif code == "DE":
        _tricolour(d, w, h, ["#000000", "#DD0000", "#FFCE00"], vertical=False)
    elif code == "NL":
        _tricolour(d, w, h, ["#AE1C28", "#FFFFFF", "#21468B"], vertical=False)
    elif code == "AT":
        _tricolour(d, w, h, ["#C8102E", "#FFFFFF", "#C8102E"], vertical=False)
    elif code == "IT":
        _tricolour(d, w, h, ["#009246", "#FFFFFF", "#CE2B37"])
    elif code == "FR":
        _tricolour(d, w, h, ["#000091", "#FFFFFF", "#E1000F"])
    elif code == "BE":
        _tricolour(d, w, h, ["#000000", "#FDDA24", "#EF3340"])
    elif code == "JP":
        r = h * 3 / 10
        d.ellipse([w / 2 - r, h / 2 - r, w / 2 + r, h / 2 + r], fill="#BC002D")
    elif code == "CH":
        d.rectangle([0, 0, w, h], fill="#DA291C")
        u = w / 32  # arms 6u wide, 7u long from centre square of 6u
        c = w / 2
        d.rectangle([c - 3 * u, c - 10 * u, c + 3 * u, c + 10 * u], fill="white")
        d.rectangle([c - 10 * u, c - 3 * u, c + 10 * u, c + 3 * u], fill="white")
    elif code == "GB":
        _gb(d, w, h)
    elif code == "US":
        _us(d, w, h)
    else:
        raise ValueError(f"Unknown flag '{code}'. Available: {', '.join(sorted(FLAG_SPECS))}")
    return img


def render_flag(code: str, width: int, outline: bool = True) -> Image.Image:
    """Return an RGBA flag `width` px wide with correct aspect ratio."""
    code = ALIASES.get(code.upper(), code.upper())
    if code not in FLAG_SPECS:
        raise ValueError(f"Unknown flag '{code}'. Available: {', '.join(sorted(FLAG_SPECS))}")
    h = max(1, round(width * FLAG_SPECS[code]))
    big = _draw(code, width * SS, h * SS)
    if outline:
        # hairline so white parts (JP, FI, ...) stay visible on a light background
        d = ImageDraw.Draw(big, "RGBA")
        lw = max(1, round(SS * width / 400))
        d.rectangle([0, 0, big.width - 1, big.height - 1], outline=(0, 0, 0, 40), width=lw)
    return big.resize((width, h), Image.LANCZOS).convert("RGBA")
