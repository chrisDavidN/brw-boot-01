"""Accent colour: dominant paint colour via k-means, darkened to reach contrast."""
from __future__ import annotations

import numpy as np
from skimage import color as skcolor
from sklearn.cluster import KMeans


def hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def rgb_to_hex(rgb) -> str:
    return "#{:02X}{:02X}{:02X}".format(*[int(round(c)) for c in rgb])


def rel_luminance(rgb) -> float:
    c = np.asarray(rgb, dtype=float) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return float(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2])


def contrast_ratio(a, b) -> float:
    la, lb = rel_luminance(a), rel_luminance(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def dominant_paint_color(rgb: np.ndarray, alpha: np.ndarray, k: int = 6, seed: int = 0):
    """Return (lab_paint, is_chromatic) of the body colour.

    1. opaque car pixels without tyres/glass (very dark) and specular highlights
    2. k-means in CIELAB
    3. if >= 35% of the pixels sit in clusters with real chroma, the car is
       "coloured": the paint is the hue family of the cluster with the largest
       share x chroma (merging clusters of the same hue: lit side, shaded side,
       reflections of the paint)
    4. paint = 60th percentile lightness and 75th percentile chroma of that
       family (robust against shadowed panels and desaturated reflections)
    """
    m = alpha > 0.97
    px = rgb[m].reshape(-1, 3).astype(np.float32) / 255.0
    if len(px) == 0:
        raise ValueError("No opaque car pixels for colour extraction")
    lab = skcolor.rgb2lab(px[None])[0]
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    keep = (lab[:, 0] > 14) & ~((lab[:, 0] > 88) & (chroma < 12))
    lab = lab[keep] if keep.sum() > 500 else lab
    if len(lab) > 60000:
        lab = lab[np.random.default_rng(seed).choice(len(lab), 60000, replace=False)]
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(lab)
    labels = km.labels_
    share = np.bincount(labels, minlength=k) / len(labels)
    centers = km.cluster_centers_
    c_chroma = np.hypot(centers[:, 1], centers[:, 2])
    hue = np.arctan2(centers[:, 2], centers[:, 1])

    coloured = c_chroma >= 6
    if share[coloured].sum() < 0.35:
        best = int(np.argmax(share))
        return centers[best], False
    anchor = int(np.argmax(np.where(coloured, share * c_chroma, -1)))
    dh = np.abs(np.angle(np.exp(1j * (hue - hue[anchor]))))
    family = np.where(coloured & (dh < 0.5))[0]
    sel = lab[np.isin(labels, family)]
    pch = np.hypot(sel[:, 1], sel[:, 2])
    L = np.percentile(sel[:, 0], 60)
    C = np.percentile(pch, 75)
    h = np.arctan2(np.median(sel[:, 2]), np.median(sel[:, 1]))
    return np.array([L, C * np.cos(h), C * np.sin(h)]), True


def lab_to_rgb(lab) -> np.ndarray:
    return np.clip(skcolor.lab2rgb(np.asarray(lab, float)[None, None])[0, 0] * 255, 0, 255)


def accent_from_paint(paint_lab, chromatic: bool, background="#F2F2F2",
                      min_contrast: float = 3.0, darken: float = 6.0, chroma_boost: float = 1.2):
    """Paint colour -> poster accent: a bit darker and livelier, then darker
    still until the WCAG contrast against the background is >= min_contrast.
    Achromatic paint (black / grey / white / silver) gives near-black, like the
    classic spec-sheet posters."""
    bg = hex_to_rgb(background)
    if not chromatic:
        return "#151515"
    lab = np.asarray(paint_lab, float).copy()
    lab[0] = float(np.clip(lab[0] - darken, 22, 52))
    c = np.hypot(lab[1], lab[2])
    if c > 0:
        lab[1:] *= min(c * chroma_boost, 85) / c
    rgb = lab_to_rgb(lab)
    for _ in range(100):
        if contrast_ratio(rgb, bg) >= min_contrast:
            break
        lab[0] -= 1.0
        rgb = lab_to_rgb(lab)
    return rgb_to_hex(rgb)
