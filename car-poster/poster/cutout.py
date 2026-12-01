"""Step 1 - background removal.

Pipeline:
  1. BiRefNet (rembg "birefnet-general", fallback "isnet-general-use") -> soft mask
  2. trimap from that mask -> closed-form alpha matting (pymatting)
  3. drop floor / shadow pixels (semi-transparent floor-coloured pixels,
     everything under the ground line, thin floor slivers between wheels)
  4. keep only the largest connected object
  5. colour decontamination (multi-level foreground estimation) so no
     halo of the old background survives
  6. tight crop
Returns an RGBA float image (premultiplication-free, colours decontaminated).
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.signal import find_peaks

MODELS = ("birefnet-general", "isnet-general-use")


def _model_mask(img: Image.Image, model: str | None) -> tuple[np.ndarray, str]:
    from rembg import new_session, remove

    errors = []
    for name in ([model] if model else []) + [m for m in MODELS if m != model]:
        try:
            session = new_session(name)
            mask = remove(img, session=session, only_mask=True, post_process_mask=False)
            return np.asarray(mask, dtype=np.float32) / 255.0, name
        except Exception as e:  # model download / runtime failure -> next model
            errors.append(f"{name}: {e}")
    raise RuntimeError("Background removal failed:\n" + "\n".join(errors))


def _trimap(mask: np.ndarray, band: int) -> np.ndarray:
    fg = mask > 0.95
    bg = mask < 0.05
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1, 2 * band + 1))
    fg = cv2.erode(fg.astype(np.uint8), k).astype(bool)
    bg = cv2.erode(bg.astype(np.uint8), k).astype(bool)
    tri = np.full(mask.shape, 0.5, np.float64)
    tri[fg] = 1.0
    tri[bg] = 0.0
    return tri


def _matting(rgb: np.ndarray, mask: np.ndarray, band: int) -> np.ndarray:
    from pymatting import estimate_alpha_cf

    tri = _trimap(mask, band)
    unknown = tri == 0.5
    if not unknown.any():
        return mask
    # Only solve inside the bbox of the unknown region (+ margin) for speed.
    ys, xs = np.where(unknown)
    m = band * 3
    y0, y1 = max(ys.min() - m, 0), min(ys.max() + m + 1, mask.shape[0])
    x0, x1 = max(xs.min() - m, 0), min(xs.max() + m + 1, mask.shape[1])
    alpha = tri.copy()
    sub = estimate_alpha_cf(rgb[y0:y1, x0:x1].astype(np.float64), tri[y0:y1, x0:x1])
    alpha[y0:y1, x0:x1] = sub
    alpha = np.clip(alpha, 0, 1).astype(np.float32)
    # Matting may never *add* object far outside the model's opinion.
    hard_out = mask < 0.02
    hard_out = cv2.erode(hard_out.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    alpha[hard_out] = 0
    return alpha


def _feather(mask: np.ndarray, sigma: float = 1.2) -> np.ndarray:
    """Binary mask -> soft 0..1 mask, so morphological edits never leave stair steps."""
    return np.clip(cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma), 0, 1)


def _largest_component(alpha: np.ndarray) -> np.ndarray:
    lbl, n = ndi.label(alpha > 0.5)
    if n <= 1:
        return alpha
    sizes = ndi.sum(np.ones_like(lbl), lbl, index=np.arange(1, n + 1))
    keep = lbl == (1 + int(np.argmax(sizes)))
    # Grow a little so the soft edge of the kept object survives.
    keep = cv2.dilate(keep.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    # ...but don't re-attach soft pixels that belong to other blobs.
    soft_lbl, _ = ndi.label(alpha > 0.02)
    ids = np.unique(soft_lbl[keep & (alpha > 0.5)])
    ids = ids[ids > 0]
    region = (np.isin(soft_lbl, ids) & keep) | (lbl == (1 + int(np.argmax(sizes))))
    return alpha * _feather(region)


def bottom_profile(alpha: np.ndarray, thr: float = 0.5) -> np.ndarray:
    """Lowest opaque pixel row per column (-1 where the column is empty)."""
    m = alpha > thr
    h = m.shape[0]
    rev = m[::-1]
    has = rev.any(0)
    low = h - 1 - rev.argmax(0)
    return np.where(has, low, -1)


def _lower_hull(xs: np.ndarray, ys: np.ndarray) -> list[tuple[float, float]]:
    """Lower convex hull in image coordinates (= the points with the largest y)."""
    pts = sorted(zip(xs.tolist(), ys.tolist()))
    hull: list[tuple[float, float]] = []
    for p in pts:
        # keep a chain that is "below" every point: cross product sign for max-y side
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = hull[-2], hull[-1]
            if (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1) >= 0:
                hull.pop()
            else:
                break
        hull.append(p)
    return hull


def find_ground(alpha: np.ndarray, thr: float = 0.5) -> dict:
    """Ground plane line and tyre contact points, derived from the silhouette.

    The car rests on its tyres, so the ground line is a supporting line of the
    silhouette from below: the longest edge of the lower convex hull of the
    bottom profile. In a 3/4 view this edge runs from the front to the rear
    tyre on the near side and is therefore sloped - perspective included.
    Returns dict(slope, intercept, contacts=[(x, y), ...], profile).
    """
    prof = bottom_profile(alpha, thr)
    xs = np.where(prof >= 0)[0]
    if len(xs) < 10:
        h = alpha.shape[0]
        return {"slope": 0.0, "intercept": float(h - 1), "contacts": [], "profile": prof,
                "hull": [], "span": (0, 0), "height": 0.0}
    ys = prof[xs].astype(float)
    width = xs.max() - xs.min() + 1
    hgt = ys.max() - np.where(alpha > thr)[0].min()
    # Tyre candidates: local lowest points with a real drop on both sides.
    sm = ndi.uniform_filter1d(ys, max(3, width // 150))
    peaks, _ = find_peaks(sm, prominence=max(2, hgt * 0.015), distance=max(5, width // 12))
    cand = [(int(xs[i]), float(ys[i])) for i in peaks]
    # Ground = the lower-hull edge that is tangent to two different tyres
    # (supporting line: no part of the car pokes below it). Tangent points on a
    # round tyre shift away from its lowest point when the line is sloped, so
    # match hull vertices to tyre candidates within a tyre radius.
    hull = _lower_hull(xs, ys)
    r = width * 0.07

    def tyre_of(x):
        d = [abs(x - cx) for cx, _ in cand]
        return int(np.argmin(d)) if d and min(d) <= r else None

    best = None
    for i in range(len(hull) - 1):
        for j in (i + 1,):  # supporting lines are hull edges (adjacent vertices)
            ti, tj = tyre_of(hull[i][0]), tyre_of(hull[j][0])
            if ti is None or tj is None or ti == tj:
                continue
            if hull[j][0] - hull[i][0] < width * 0.2:
                continue
            if best is None or hull[j][0] - hull[i][0] > best[1][0] - best[0][0]:
                best = (hull[i], hull[j])
    if best is None:  # fall back to the widest lower-hull edge
        best = max(zip(hull[:-1], hull[1:]), key=lambda e: e[1][0] - e[0][0])
    (xa, ya), (xb, yb) = best
    slope = float(np.clip((yb - ya) / max(xb - xa, 1), -0.6, 0.6))
    if xb - xa < width * 0.2:  # no clear two-wheel support -> flat
        slope = 0.0
        ya = ys.max()
        xa = xb = xs[np.argmax(ys)]
    b = float(ya - slope * xa)
    # contacts: tyre candidates on or near the ground line (far-side tyres sit higher)
    contacts = [(x, int(y)) for x, y in cand if (slope * x + b) - y < hgt * 0.12]
    for x, y in ((xa, ya), (xb, yb)):
        if all(abs(x - cx) > width * 0.07 for cx, _ in contacts):
            contacts.append((int(x), int(y)))
    return {"slope": slope, "intercept": b, "contacts": sorted(contacts), "profile": prof,
            "hull": hull, "span": (int(min(xa, xb)), int(max(xa, xb))), "height": float(hgt)}


def _remove_floor(alpha: np.ndarray, mask_model: np.ndarray) -> np.ndarray:
    """Remove floor, reflections and baked-in shadow strips from the matte.

    Geometry only (colour tests confuse dark floors with black tyres):
      * the car is entirely above its ground line -> cut everything below it
      * close to the ground, use the model's smooth mask instead of the matte
        (matting on textured floors gives ragged tyre bottoms)
      * thin horizontal slivers just above the ground, away from the tyres,
        are floor/shadow strips -> remove (vertical morphological opening)
    """
    h, w = alpha.shape
    ys, xs = np.where(mask_model > 0.5)
    if len(ys) == 0:
        return alpha
    ch = ys.max() - ys.min() + 1
    cw = xs.max() - xs.min() + 1
    g = find_ground(mask_model)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    gl = g["slope"] * xx + g["intercept"]
    dist = gl - yy  # >0 above ground

    band = max(3.0, ch * 0.08)  # matting is unreliable on dark tyre vs dark floor
    wgt = np.clip((dist - band) / band, 0, 1)
    # Same for every downward-facing edge (spoilers, sills): there the car meets
    # its own dark floor shadow and matting frays. Use the model mask within a
    # band above each column's lowest car pixel.
    prof = bottom_profile(mask_model).astype(np.float32)
    d_bot = np.where(prof[None, :] >= 0, prof[None, :] - yy, 1e6)
    b2 = max(3.0, ch * 0.035)
    wgt = np.minimum(wgt, np.clip((d_bot - b2) / b2, 0, 1))
    out = wgt * alpha + (1 - wgt) * mask_model

    tol = max(1.5, ch * 0.004)
    out *= np.clip((dist + tol) / 1.5, 0, 1)  # soft cut at the ground line

    band_h = max(3, int(ch * 0.035))
    kern = cv2.getStructuringElement(cv2.MORPH_RECT, (1, band_h))
    solid = (out > 0.5).astype(np.uint8)
    opened = cv2.morphologyEx(solid, cv2.MORPH_OPEN, kern).astype(bool)
    near = (dist < band_h) & (dist > -tol)
    tyre = np.zeros((h, w), bool)
    r = int(cw * 0.06)
    for cx, _ in g["contacts"]:
        tyre[:, max(0, cx - r):cx + r] = True
    sliver = near & ~tyre & solid.astype(bool) & ~opened
    if sliver.any():
        sliver = cv2.dilate(sliver.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & near & ~tyre
        out *= 1 - _feather(sliver)
    return out.astype(np.float32)


def _decontaminate(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Estimate pure foreground colours (removes halo/fringing)."""
    from pymatting import estimate_foreground_ml

    fg = estimate_foreground_ml(rgb.astype(np.float64) / 255.0, alpha.astype(np.float64))
    fg = np.clip(fg, 0, 1)
    # Fully-opaque interior keeps its original pixels exactly.
    solid = alpha >= 0.999
    fg[solid] = rgb[solid] / 255.0
    return (fg * 255).astype(np.float32)


def cut_out_car(path: str, model: str | None = None, max_side: int = 2400,
                log=print) -> dict:
    """Return dict(rgb=float32 HxWx3 decontaminated, alpha=float32 HxW, model=str)."""
    img = Image.open(path)
    img = Image.Image.convert(img, "RGB")
    from PIL import ImageOps
    img = ImageOps.exif_transpose(img)
    scale = 1.0
    if max(img.size) > max_side:  # matting cost grows fast; 2400px is plenty before ESRGAN
        scale = max_side / max(img.size)
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    rgb = np.asarray(img, dtype=np.float32)

    log("  [1/6] segmentation ...")
    mask, used = _model_mask(img, model)
    log(f"        model: {used}")

    edge = 2
    touches = [n for n, v in (("top", mask[:edge].max()), ("bottom", mask[-edge:].max()),
                              ("left", mask[:, :edge].max()), ("right", mask[:, -edge:].max())) if v > 0.5]
    if touches:
        log(f"  WARNING: the car touches the photo's {'/'.join(touches)} edge - it is probably "
            "cut off in the source; use a photo with some space around the car")

    log("  [2/6] alpha matting ...")
    band = max(3, int(round(min(img.size) * 0.006)))
    alpha = _matting(rgb / 255.0, mask, band)

    log("  [3/6] removing floor / old shadow ...")
    alpha = _remove_floor(alpha, mask)
    alpha[alpha < 0.03] = 0

    log("  [4/6] keeping largest object ...")
    alpha = _largest_component(alpha)

    log("  [5/6] edge decontamination ...")
    fg = _decontaminate(rgb, alpha)

    log("  [6/6] tight crop ...")
    ys, xs = np.where(alpha > 0.01)
    pad = 2
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, alpha.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, alpha.shape[1])
    return {"rgb": fg[y0:y1, x0:x1], "alpha": alpha[y0:y1, x0:x1], "model": used}


def save_rgba(rgb: np.ndarray, alpha: np.ndarray, path) -> None:
    arr = np.dstack([np.clip(rgb, 0, 255), np.clip(alpha * 255, 0, 255)]).round().astype(np.uint8)
    Image.fromarray(arr, "RGBA").save(path)


def load_rgba(path) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(Image.open(path).convert("RGBA"), dtype=np.float32)
    return arr[..., :3], arr[..., 3] / 255.0
