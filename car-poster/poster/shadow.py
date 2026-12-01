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


def build_shadow(alpha: np.ndarray, unit: float = 1.0, params: dict | None = None,
                 debug: dict | None = None) -> np.ndarray:
    """Return shadow opacity (HxW float 0..1) for a car alpha placed on a canvas.

    `unit` scales the pixel blur radii (1.0 = A3 at 300 dpi, the reference
    size for the spec values).
    """
    p = {
        "contact_blur": 6, "contact_opacity": 0.9,
        "occlusion_blur": 32, "occlusion_opacity": 0.55, "occlusion_height": 0.08,
        "ambient_blur": 125, "ambient_opacity": 0.20, "ambient_width": 1.10,
    }
    p.update(params or {})
    h, w = alpha.shape
    gx, g = ground_function(alpha)
    ys, xs = np.where(alpha > 0.5)
    car_h = ys.max() - ys.min() + 1
    x0, x1 = xs.min(), xs.max()
    car_w = x1 - x0 + 1
    xc = (x0 + x1) / 2
    X = np.arange(w, dtype=np.float32)

    # 1. contact: tyre footprints = silhouette within a thin band above ground,
    #    pressed flat onto the ground and pushed slightly in front of the tyre
    #    so a crisp dark line shows where rubber meets floor.
    band = car_h * 0.025
    contact = _flatten(alpha, gx, squash=0.30, offset=-band * 0.45, max_src=band)
    near = np.zeros(w, np.float32)
    for cx, _ in g["contacts"]:
        near = np.maximum(near, np.exp(-((X - cx) / (car_w * 0.06)) ** 2))
    contact *= near[None, :]
    spread = max(3, int(car_w * 0.012)) | 1  # a touch wider than the tread
    contact = cv2.dilate(contact, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (spread, 3)))
    contact = _blur(np.clip(contact * 1.5, 0, 1), p["contact_blur"] * unit)
    contact = np.clip(contact * 1.4, 0, 1) * p["contact_opacity"]

    # 2. occlusion: squashed silhouette centred on the ground, darker in the middle
    hh = p["occlusion_height"]
    occl = _flatten(alpha, gx, squash=hh, offset=-hh * car_h * 0.45)
    centre = 0.45 + 0.55 * np.exp(-((X - xc) / (car_w * 0.38)) ** 2)
    occl *= centre[None, :]
    occl = _blur(occl, p["occlusion_blur"] * unit, 0.5 if unit > 0.6 else 1.0)
    occl = np.clip(occl / max(occl.max(), 1e-6), 0, 1) * p["occlusion_opacity"]

    # 3. ambient: broad soft pool, ~110% of the car's width, following g(x)
    half = car_w * p["ambient_width"] / 2
    cols = np.clip(1 - np.abs(X - xc) / half, 0, 1) ** 0.5
    yy = np.arange(h, dtype=np.float32)[:, None]
    d = (yy - (gx[None, :] - car_h * 0.01)) / (car_h * 0.05)
    amb = np.exp(-d ** 2) * cols[None, :]
    amb = _blur(amb.astype(np.float32), p["ambient_blur"] * unit, 0.25 if unit > 0.3 else 1.0)
    amb = np.clip(amb / max(amb.max(), 1e-6), 0, 1) * p["ambient_opacity"]

    total = 1 - (1 - contact) * (1 - occl) * (1 - amb)
    if debug is not None:
        debug.update(contact=contact, occlusion=occl, ambient=amb, ground=gx, info=g)
    return total.astype(np.float32)
