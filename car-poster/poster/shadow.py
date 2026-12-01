"""Step 3 - realistic three-layer ground shadow, derived from the car's mask.

Ground model
------------
`cutout.find_ground` gives the supporting line through the two near-side tyre
contacts (sloped in a 3/4 view). Between those tyres that line *is* the ground.
Outside them (e.g. under a front bumper seen at 3/4) the ground follows the
silhouette's lower convex hull, lowered by the measured ground clearance, so
the shadow tucks under the overhangs instead of running off along the
extended tyre line. Result: a per-column ground height g(x).

Layers (all built by remapping the car's own alpha relative to g(x)):
  1. contact   - tyre footprints, small sharp near-black
  2. occlusion - silhouette squashed to ~8% height around the ground,
                 darker in the middle
  3. ambient   - broad very soft pool, ~110% of the car width
"""
from __future__ import annotations

import cv2
import numpy as np

from .cutout import find_ground

SHADOW_RGB = (34, 30, 27)  # very dark, slightly warm grey


def _interp_hull(hull, xs):
    hx = np.array([p[0] for p in hull], float)
    hy = np.array([p[1] for p in hull], float)
    return np.interp(xs, hx, hy)


def ground_function(alpha: np.ndarray, ground: dict | None = None) -> tuple[np.ndarray, dict]:
    """Per-column ground y (float array of len W) and the ground dict."""
    g = ground or find_ground(alpha)
    h, w = alpha.shape
    xs = np.arange(w, dtype=float)
    line = g["slope"] * xs + g["intercept"]
    if not g["hull"]:
        return line, g
    hull_y = _interp_hull(g["hull"], xs)
    xa, xb = g["span"]
    car_w = max(1, g["hull"][-1][0] - g["hull"][0][0])
    prof = g["profile"].astype(float)

    # ground clearance: gap between ground line and body between the tyres
    mid = np.arange(int(xa + 0.3 * (xb - xa)), int(xb - 0.3 * (xb - xa)) + 1)
    mid = mid[(mid >= 0) & (mid < w)]
    mid = mid[prof[mid] >= 0] if len(mid) else mid
    if len(mid) > 5:
        clearance = float(np.median(line[mid] - prof[mid]))
    else:
        clearance = g["height"] * 0.04
    clearance = float(np.clip(clearance, 0, g["height"] * 0.07))

    gx = line.copy()
    ramp = car_w * 0.10
    left, right = xs < xa, xs > xb
    # outside the tyre span: hull lowered by clearance, ramping in from the contact
    dl = np.clip((xa - xs) / ramp, 0, 1)
    dr = np.clip((xs - xb) / ramp, 0, 1)
    under = hull_y + clearance * np.where(left, dl, dr)
    # The outer tyres are the points nearest the camera's ground: beyond them the
    # ground recedes, so it never drops below their contact height (or the line).
    ya, yb = line[int(np.clip(xa, 0, w - 1))], line[int(np.clip(xb, 0, w - 1))]
    cap = np.where(left, ya, yb)
    gx = np.where(left | right, np.minimum(np.minimum(under, line), cap), line)
    # beyond the car ends: flat continuation
    x_first, x_last = g["hull"][0][0], g["hull"][-1][0]
    gx[xs < x_first] = gx[int(x_first)]
    gx[xs > x_last] = gx[min(int(x_last), w - 1)]
    return cv2.GaussianBlur(gx[None].astype(np.float32), (0, 0), sigmaX=max(1, car_w * 0.01))[0], g


def _flatten(alpha, gx, squash, offset, max_src=None):
    """Squash the silhouette vertically towards the ground.

    Output pixel at height d above ground (d = g(x) - y) samples the source at
    height (d - offset) / squash. Pixels below the ground get d < 0.
    """
    h, w = alpha.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = gx[None, :] - yy
    d_src = (d - offset) / squash
    if max_src is not None:
        d_src = np.where(d_src > max_src, 1e6, d_src)  # outside the sampled band
    map_y = (gx[None, :] - d_src).astype(np.float32)
    return cv2.remap(alpha.astype(np.float32), xx, map_y, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _blur(a, sigma, work_scale=1.0):
    if sigma <= 0:
        return a
    if work_scale < 1.0:
        h, w = a.shape
        small = cv2.resize(a, (max(1, int(w * work_scale)), max(1, int(h * work_scale))), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), sigma * work_scale)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(a, (0, 0), sigma)


def _shift_down(a: np.ndarray, dy: int) -> np.ndarray:
    if dy <= 0:
        return a
    out = np.zeros_like(a)
    out[dy:] = a[:-dy]
    return out


def build_shadow(alpha: np.ndarray, unit: float = 1.0, params: dict | None = None,
                 debug: dict | None = None) -> np.ndarray:
    """Return shadow opacity (HxW float 0..1) for a car alpha placed on a canvas.

    Deliberately simple and smooth: every layer is the car's own silhouette,
    nudged down and blurred, restricted to the lower part of the car by a
    smooth weight. The result is a dark band right under every bottom edge
    (tyres, bumper, sills - perspective included, because it follows the
    real silhouette) with no hard edges anywhere.

      1. contact   - small shift, tight blur, dark  -> car stands on the floor
      2. occlusion - larger shift, medium blur      -> shade under the body
      3. ambient   - broad soft pool, ~110% car width

    `unit` scales the blur radii (1.0 = A3 at 300 dpi).
    """
    p = {
        "contact_blur": 12, "contact_opacity": 0.95,
        "occlusion_blur": 50, "occlusion_opacity": 0.75,
        "ambient_blur": 125, "ambient_opacity": 0.26, "ambient_width": 1.10,
    }
    p.update(params or {})
    h, w = alpha.shape
    a = (alpha > 0.5).astype(np.float32)
    ys, xs = np.where(a > 0)
    car_h = ys.max() - ys.min() + 1
    x0, x1 = xs.min(), xs.max()
    car_w = x1 - x0 + 1
    xc = (x0 + x1) / 2
    X = np.arange(w, dtype=np.float32)
    Y = np.arange(h, dtype=np.float32)[:, None]

    # smooth lower edge of the car (per column, heavily smoothed -> no steps)
    has = a.any(0)
    low = np.where(has, h - 1 - a[::-1].argmax(0), 0).astype(np.float32)
    if (~has).any():
        idx = np.where(has)[0]
        low = np.interp(X, idx, low[idx]).astype(np.float32)
    low_s = cv2.GaussianBlur(low[None], (0, 0), max(2, car_w * 0.03))[0]

    def lower_part(height):
        """1 at/below the car's lower edge, fading to 0 `height` px above it."""
        return np.clip((Y - (low_s[None, :] - height)) / height, 0, 1)

    # 1. contact
    c = _shift_down(a, int(car_h * 0.012))
    c = _blur(c, p["contact_blur"] * unit) * lower_part(car_h * 0.08)
    contact = np.clip(c * 1.6, 0, 1) * p["contact_opacity"]

    # 2. occlusion
    o = _shift_down(a, int(car_h * 0.03))
    o = _blur(o, p["occlusion_blur"] * unit, 0.5 if unit > 0.6 else 1.0) * lower_part(car_h * 0.25)
    occl = np.clip(o * 1.5, 0, 1) * p["occlusion_opacity"]

    # 3. ambient: soft pool following the smoothed lower edge
    half = car_w * p["ambient_width"] / 2
    cols = np.clip(1 - np.abs(X - xc) / half, 0, 1) ** 0.5
    d = (Y - (low_s[None, :] - car_h * 0.01)) / (car_h * 0.06)
    amb = np.exp(-d ** 2) * cols[None, :]
    amb = _blur(amb.astype(np.float32), p["ambient_blur"] * unit, 0.25 if unit > 0.3 else 1.0)
    amb = np.clip(amb / max(amb.max(), 1e-6), 0, 1) * p["ambient_opacity"]

    total = 1 - (1 - contact) * (1 - occl) * (1 - amb)
    if debug is not None:
        debug.update(contact=contact, occlusion=occl, ambient=amb, ground=low_s, info={})
    return total.astype(np.float32)
