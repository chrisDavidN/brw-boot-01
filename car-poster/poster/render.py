"""Step 4 - layout & compositing. Every dimension is relative to the poster
width W (vertical anchors to the height H), so all formats share one design."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import color as col
from .cutout import cut_out_car, find_ground, load_rgba, save_rgba
from .flags import render_flag
from .fonts import ensure_fonts, font, size_for_cap_height
from .shadow import SHADOW_RGB, build_shadow
from .upscale import Upscaler, plan_scale, resize_float

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache"

MM_PER_INCH = 25.4
SIZES_MM = {  # trim size, portrait (w, h)
    "A5": (148, 210), "A4": (210, 297), "A3": (297, 420), "A2": (420, 594), "A1": (594, 841),
    "30x40": (300, 400), "40x50": (400, 500), "50x70": (500, 700), "70x100": (700, 1000),
    "13x18": (130, 180), "21x30": (210, 300),
}

# ---- design tokens -------------------------------------------------------
BG_CENTER, BG_EDGE = "#F2F2F2", "#E4E4E4"
BRAND_GREY = "#58585C"
TEXT_DARK = "#151515"
VALUE_GREY = "#6E6E73"

F_BRAND = "Montserrat-SemiBold.ttf"
F_MODEL = "ArchivoBlack-Regular.ttf"
F_LABEL = "Montserrat-Bold.ttf"
F_VALUE = "Montserrat-Regular.ttf"

L = {  # fractions of W unless suffixed _h (fraction of H)
    "brand_baseline_h": 0.150, "brand_cap": 0.026, "brand_tracking": 0.08,
    "model_gap": 0.030, "model_cap": 0.080, "model_max_w": 0.84,
    "suffix_ratio": 0.42, "suffix_gap": 0.018,
    "subtitle_cap": 0.0155, "subtitle_gap": 0.026, "subtitle_tracking": 0.08,
    "car_width": 0.85, "car_min_gap": 0.045,
    "specs_baseline_h": 0.775, "spec_cap": 0.0105, "row_pitch": 0.036,
    "margin": 0.065, "year_cx": 0.100, "rule_x": 0.165, "rule_w": 0.0022,
    "label_x": 0.192, "col_gap": 0.045, "flag_w": 0.045, "flag_gap": 0.022,
}


@dataclass
class PosterConfig:
    brand: str
    model: str
    image: str
    suffix: str = ""
    subtitle: str = ""
    accent_color: str = "auto"
    year: int | str | None = None
    specs_left: list = field(default_factory=list)
    specs_right: list = field(default_factory=list)
    flag: str | None = None
    size: str = "A3"
    name: str | None = None
    # optional fine tuning
    car_width: float | None = None
    shadow: dict = field(default_factory=dict)
    mirror: bool = False

    @classmethod
    def from_dict(cls, d: dict) -> "PosterConfig":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        unknown = set(d) - set(known)
        if unknown:
            print(f"  note: ignoring unknown config keys: {', '.join(sorted(unknown))}")
        return cls(**known)

    @property
    def slug(self) -> str:
        base = self.name or f"{self.brand}_{self.model}_{self.suffix}".strip("_")
        return "".join(c if c.isalnum() else "_" for c in base).strip("_").lower()


def poster_pixels(size: str, dpi: int, bleed_mm: float = 0.0) -> tuple[int, int, int]:
    s = size.upper().replace("CM", "").replace(" ", "")
    if s in SIZES_MM:
        wmm, hmm = SIZES_MM[s]
    elif "X" in s:  # "50x70" = cm, "300x400MM" = mm
        mm = s.endswith("MM")
        a, b = s.replace("MM", "").split("X")
        f = 1 if mm else 10
        wmm, hmm = float(a) * f, float(b) * f
    else:
        raise ValueError(f"Unknown size '{size}'. Use one of {', '.join(SIZES_MM)} or e.g. 50x70 / 300x400mm")
    px = lambda mm: int(round(mm / MM_PER_INCH * dpi))
    return px(wmm), px(hmm), px(bleed_mm)


# ---- helpers ---------------------------------------------------------------
def _background(w, h, ox, oy, tw, th, seed=0) -> np.ndarray:
    """Near-white with a subtle radial vignette (relative to the trim area)."""
    c0 = np.array(col.hex_to_rgb(BG_CENTER), np.float32)
    c1 = np.array(col.hex_to_rgb(BG_EDGE), np.float32)
    y = (np.arange(h, dtype=np.float32) - (oy + th * 0.45)) / (th * 0.62)
    x = (np.arange(w, dtype=np.float32) - (ox + tw / 2)) / (tw * 0.62)
    r = np.sqrt(x[None, :] ** 2 + y[:, None] ** 2)
    t = np.clip((r - 0.35) / 0.85, 0, 1)
    t = t * t * (3 - 2 * t)  # smoothstep
    bg = c0[None, None] * (1 - t[..., None]) + c1[None, None] * t[..., None]
    # 1/2 LSB dither prevents banding in print and on screens
    bg += np.random.default_rng(seed).uniform(-0.5, 0.5, (h, w, 1)).astype(np.float32)
    return bg


def _text_tracked(draw, xy, text, fnt, fill, tracking, anchor="ls"):
    """Draw text with letterspacing (fraction of em). xy = left baseline."""
    x, y = xy
    em = fnt.size
    for i, ch in enumerate(text):
        draw.text((x, y), ch, font=fnt, fill=fill, anchor=anchor)
        x += fnt.getlength(ch) + (tracking * em if i < len(text) - 1 else 0)


def _tracked_width(text, fnt, tracking):
    if not text:
        return 0.0
    return sum(fnt.getlength(c) for c in text) + tracking * fnt.size * (len(text) - 1)


def _cap_top(fnt):
    return fnt.getbbox("H", anchor="ls")[1]  # negative: distance above baseline


def _hash_file(path, *extra) -> str:
    h = hashlib.sha1(Path(path).read_bytes())
    for e in extra:
        h.update(str(e).encode())
    return h.hexdigest()[:16]


# ---- car preparation ---------------------------------------------------------
def prepare_car(cfg: PosterConfig, image_path: Path, model: str | None, use_cache=True, log=print):
    CACHE.mkdir(exist_ok=True)
    key = _hash_file(image_path, model or "auto", "v6")
    cpath = CACHE / f"cutout_{key}.png"
    if use_cache and cpath.exists():
        log(f"  cutout from cache ({cpath.name})")
        rgb, alpha = load_rgba(cpath)
    else:
        res = cut_out_car(str(image_path), model=model, log=log)
        save_rgba(res["rgb"], res["alpha"], cpath)
        rgb, alpha = load_rgba(cpath)  # identical data whether cached or fresh -> same accent
    if cfg.mirror:
        rgb, alpha = rgb[:, ::-1].copy(), alpha[:, ::-1].copy()
        key += "m"
    return rgb, alpha, key


def scale_car(rgb, alpha, target_w, target_h, key, allow_esrgan=True, use_cache=True, log=print,
              prefer_scale=None):
    h, w = alpha.shape
    f = min(target_w / w, target_h / h)
    out_size = (max(1, round(w * f)), max(1, round(h * f)))
    sc = plan_scale(f, prefer_scale) if allow_esrgan else None
    if sc is None:
        if f > 1.3:
            why = "draft mode" if not allow_esrgan else "factor"
            log(f"  {'note' if why == 'draft mode' else 'WARNING'}: enlarging x{f:.2f} with Lanczos "
                f"only ({'draft / --no-upscale' if not allow_esrgan else why})")
        log(f"  resize x{f:.2f} (Lanczos)")
        return resize_float(rgb, out_size), upscale_alpha(alpha, out_size, f)
    if f > 4.0:
        log(f"  WARNING: source is small; needs x{f:.1f}, Real-ESRGAN gives x4, rest is Lanczos")
    cpath = CACHE / f"esrgan{sc}_{key}.png"
    up = None
    if use_cache and cpath.exists():
        up = np.asarray(Image.open(cpath).convert("RGB"), np.float32)
        if up.shape[:2] != (h * sc, w * sc):
            up = None
    if up is None:
        ups = Upscaler(sc)
        log(f"  Real-ESRGAN x{sc} ({ups.backend}) for x{f:.2f} ...")
        last = [-1]

        def prog(i, n):
            pct = int(100 * i / n)
            if pct // 10 != last[0]:
                last[0] = pct // 10
                log(f"        {pct}%")
        up = ups.upscale(rgb, progress=prog)
        Image.fromarray(up.round().astype(np.uint8)).save(cpath)
    return resize_float(up, out_size), upscale_alpha(alpha, out_size, f)


def upscale_alpha(alpha, size, factor):
    """Lanczos-enlarge the matte, then tighten the edge ramp by ~the enlargement
    so edges stay as crisp as in the source instead of growing soft."""
    a = np.clip(resize_float(alpha, size), 0, 1)
    k = float(np.clip(factor * 0.8, 1.0, 3.0))
    if k > 1.0:
        a = np.clip((a - 0.5) * k + 0.5, 0, 1)
        a = a * a * (3 - 2 * a) * 0.5 + a * 0.5  # gentle S-curve keeps it smooth
    return a


# ---- main render ---------------------------------------------------------
def render_poster(cfg: PosterConfig, image_path: Path, dpi=300, bleed_mm=0.0, model=None,
                  allow_esrgan=True, use_cache=True, log=print, esrgan_scale=None) -> tuple[Image.Image, dict]:
    ensure_fonts()
    TW, TH, B = poster_pixels(cfg.size, dpi, bleed_mm)
    W, H = TW + 2 * B, TH + 2 * B
    ox = oy = B
    u = lambda f: f * TW  # relative to trim width
    info = {"size_px": (W, H), "trim_px": (TW, TH), "dpi": dpi}

    # --- car cutout & accent colour
    rgb, alpha, key = prepare_car(cfg, image_path, model, use_cache, log)
    if str(cfg.accent_color).lower() == "auto":
        paint, chromatic = col.dominant_paint_color(rgb, alpha)
        accent = col.accent_from_paint(paint, chromatic, BG_CENTER)
        info["paint"] = col.rgb_to_hex(col.lab_to_rgb(paint))
    else:
        accent = cfg.accent_color
    info["accent"] = accent
    info["contrast"] = round(col.contrast_ratio(col.hex_to_rgb(accent), col.hex_to_rgb(BG_CENTER)), 2)
    log(f"  accent {accent} (contrast {info['contrast']}:1)")
    if info["contrast"] < 3.0:
        log("  WARNING: accent colour contrast below 3:1")

    # --- fonts
    f_brand = font(F_BRAND, size_for_cap_height(F_BRAND, u(L["brand_cap"])))
    model_cap = u(L["model_cap"])
    for _ in range(40):  # shrink long names to fit
        f_model = font(F_MODEL, size_for_cap_height(F_MODEL, model_cap))
        f_suffix = font(F_MODEL, size_for_cap_height(F_MODEL, model_cap * L["suffix_ratio"]))
        mw = f_model.getlength(cfg.model.upper())
        sw = f_suffix.getlength(cfg.suffix.upper()) if cfg.suffix else 0
        gw = mw + (u(L["suffix_gap"]) * model_cap / u(L["model_cap"]) + sw if cfg.suffix else 0)
        if gw <= u(L["model_max_w"]):
            break
        model_cap *= 0.95
    f_sub = font(F_BRAND, size_for_cap_height(F_BRAND, u(L["subtitle_cap"])))
    spec_cap = u(L["spec_cap"])

    # --- vertical skeleton of the title block
    brand_bl = oy + TH * L["brand_baseline_h"]
    model_bl = brand_bl + u(L["model_gap"]) + model_cap
    sub_bl = model_bl + u(L["subtitle_gap"]) + u(L["subtitle_cap"]) if cfg.subtitle else model_bl
    title_bottom = sub_bl + (f_sub.getbbox("Q", anchor="ls")[3] if cfg.subtitle else f_model.getbbox("Q", anchor="ls")[3] * 0.3)
    specs_bl = oy + TH * L["specs_baseline_h"]
    specs_top = specs_bl - spec_cap

    # --- car size & placement (equal white space above and below)
    gap = u(L["car_min_gap"])
    avail_h = specs_top - title_bottom - 2 * gap
    car_w_frac = cfg.car_width or L["car_width"]
    ys, xs = np.where(alpha > 0.5)
    cw0 = xs.max() - xs.min() + 1
    g0 = find_ground(alpha)
    ground_low = max([c[1] for c in g0["contacts"]] or [ys.max()])
    vis_h0 = (ground_low - ys.min()) * 1.04  # include a little shadow under the tyres
    f_w = u(car_w_frac) / cw0
    f_h = avail_h / vis_h0
    f = min(f_w, f_h)
    target = (alpha.shape[1] * f, alpha.shape[0] * f)
    car_rgb, car_a = scale_car(rgb, alpha, target[0] + 0.5, target[1] + 0.5, key, allow_esrgan, use_cache, log,
                               esrgan_scale)
    ch, cw = car_a.shape
    ys, xs = np.where(car_a > 0.5)
    vis_top = ys.min()
    vis_bot = (ys.min() + vis_h0 * f)
    vis_h = vis_bot - vis_top
    region_top, region_bot = title_bottom, specs_top
    cy0 = region_top + (region_bot - region_top - vis_h) / 2 - vis_top
    cx0 = ox + TW / 2 - (xs.min() + xs.max()) / 2
    px, py = int(round(cx0)), int(round(cy0))
    info["car_px"] = (cw, ch)

    # --- background, shadow, car (float compositing)
    canvas = _background(W, H, ox, oy, TW, TH)
    unit = TW / 3508.0  # spec blur radii are for A3 @ 300 dpi
    pad = int(160 * unit * 3) + 10
    x0, y0 = max(px - pad, 0), max(py - pad, 0)
    x1, y1 = min(px + cw + pad, W), min(py + ch + pad, H)
    A = np.zeros((y1 - y0, x1 - x0), np.float32)
    Crgb = np.zeros((y1 - y0, x1 - x0, 3), np.float32)
    sx0, sy0 = px - x0, py - y0
    # clip car to region (should normally fit)
    cx_a, cy_a = max(0, -sx0), max(0, -sy0)
    cx_b, cy_b = min(cw, A.shape[1] - sx0), min(ch, A.shape[0] - sy0)
    A[sy0 + cy_a:sy0 + cy_b, sx0 + cx_a:sx0 + cx_b] = car_a[cy_a:cy_b, cx_a:cx_b]
    Crgb[sy0 + cy_a:sy0 + cy_b, sx0 + cx_a:sx0 + cx_b] = car_rgb[cy_a:cy_b, cx_a:cx_b]
    log("  building shadow ...")
    sh = build_shadow(A, unit=unit, params=cfg.shadow)
    region = canvas[y0:y1, x0:x1]
    region = region * (1 - sh[..., None]) + np.array(SHADOW_RGB, np.float32) * sh[..., None]
    region = Crgb * A[..., None] + region * (1 - A[..., None])
    canvas[y0:y1, x0:x1] = region
    img = Image.fromarray(np.clip(canvas, 0, 255).round().astype(np.uint8), "RGB")
    del canvas

    # --- typography
    d = ImageDraw.Draw(img)
    brand = cfg.brand.upper()
    bw = _tracked_width(brand, f_brand, L["brand_tracking"])
    _text_tracked(d, (ox + TW / 2 - bw / 2, brand_bl), brand, f_brand, BRAND_GREY, L["brand_tracking"])

    model_txt, suffix_txt = cfg.model.upper(), cfg.suffix.upper()
    s_gap = u(L["suffix_gap"]) * model_cap / u(L["model_cap"])
    mw = f_model.getlength(model_txt)
    sw = f_suffix.getlength(suffix_txt) if suffix_txt else 0
    gw = mw + (s_gap + sw if suffix_txt else 0)
    mx = ox + TW / 2 - gw / 2
    d.text((mx, model_bl), model_txt, font=f_model, fill=accent, anchor="ls")
    right_edge = mx + mw
    if suffix_txt:
        d.text((mx + mw + s_gap, model_bl), suffix_txt, font=f_suffix, fill=TEXT_DARK, anchor="ls")
        right_edge = mx + gw
    if cfg.subtitle:
        st = cfg.subtitle.upper()
        stw = _tracked_width(st, f_sub, L["subtitle_tracking"])
        _text_tracked(d, (right_edge - stw, sub_bl), st, f_sub, BRAND_GREY, L["subtitle_tracking"])

    _draw_specs(d, img, cfg, ox, specs_bl, TW, spec_cap, u)
    info["accent"] = accent
    return img, info


def _draw_specs(d, img, cfg, ox, specs_bl, TW, spec_cap, u):
    left = [(str(a), str(b)) for a, b in cfg.specs_left]
    right = [(str(a), str(b)) for a, b in cfg.specs_right]
    right_x = ox + TW - u(L["margin"])
    for _ in range(30):  # shrink if the two groups would collide
        f_lab = font(F_LABEL, size_for_cap_height(F_LABEL, spec_cap))
        f_val = font(F_VALUE, size_for_cap_height(F_VALUE, spec_cap))
        pitch = u(L["row_pitch"]) * spec_cap / u(L["spec_cap"])
        lab_x = ox + u(L["label_x"])
        lab_w = max([f_lab.getlength(a) for a, _ in left] or [0])
        val_x = lab_x + lab_w + u(L["col_gap"]) * 0.6
        left_end = val_x + max([f_val.getlength(b) for _, b in left] or [0])
        rlab_w = max([f_lab.getlength(a) for a, _ in right] or [0])
        rval_w = max([f_val.getlength(b) for _, b in right] or [0])
        rlab_x = right_x - rval_w - u(L["col_gap"]) * 0.6 - rlab_w
        if not right or left_end + u(L["col_gap"]) <= rlab_x:
            break
        spec_cap *= 0.95

    n = max(len(left), 1)
    # year block, vertically centred on the left rows
    if cfg.year is not None:
        mid = specs_bl + (n - 1) * pitch / 2
        cx = ox + u(L["year_cx"])
        d.text((cx, mid - pitch * 0.12), "Year", font=f_lab, fill=TEXT_DARK, anchor="ms")
        d.text((cx, mid + pitch * 0.12 + spec_cap), str(cfg.year), font=f_val, fill=VALUE_GREY, anchor="ms")
        # thin vertical rule spanning the rows
        rx = ox + u(L["rule_x"])
        rw = max(1, u(L["rule_w"]))
        top = specs_bl - spec_cap - pitch * 0.15
        bot = specs_bl + (n - 1) * pitch + pitch * 0.15
        d.rectangle([rx - rw / 2, top, rx + rw / 2, bot], fill=TEXT_DARK)
    for i, (a, b) in enumerate(left):
        y = specs_bl + i * pitch
        d.text((lab_x, y), a, font=f_lab, fill=TEXT_DARK, anchor="ls")
        d.text((val_x, y), b, font=f_val, fill=VALUE_GREY, anchor="ls")
    for i, (a, b) in enumerate(right):
        y = specs_bl + i * pitch
        d.text((rlab_x, y), a, font=f_lab, fill=TEXT_DARK, anchor="ls")
        d.text((right_x, y), b, font=f_val, fill=VALUE_GREY, anchor="rs")
    if cfg.flag:
        fw = int(round(u(L["flag_w"])))
        flag = render_flag(cfg.flag, fw)
        last = specs_bl + (max(len(right), 1) - 1) * pitch
        fy = int(round(last + u(L["flag_gap"])))
        img.paste(flag, (int(round(right_x - fw)), fy), flag)
