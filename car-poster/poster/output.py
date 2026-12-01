"""Step 5 - output files and social-media mockups."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

from .fonts import font, size_for_cap_height


def save_outputs(img: Image.Image, out_dir: Path, slug: str, size: str, dpi: int,
                 formats=("png", "pdf", "jpg")) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / f"{slug}_{size.lower()}"
    written = []
    if "png" in formats:  # master: lossless, sRGB, dpi tagged
        p = base.with_suffix(".png")
        img.save(p, dpi=(dpi, dpi), optimize=False, compress_level=6)
        written.append(p)
    if "pdf" in formats:  # print shop: exact physical size
        p = base.with_suffix(".pdf")
        img.save(p, "PDF", resolution=dpi)
        written.append(p)
    if "jpg" in formats:  # web / social preview
        p = out_dir / f"{slug}_{size.lower()}_preview.jpg"
        prev = img.copy()
        prev.thumbnail((1600, 1600), Image.LANCZOS)
        prev.save(p, quality=90, optimize=True, progressive=True)
        written.append(p)
    return written


def _framed(poster: Image.Image, height: int) -> Image.Image:
    """Poster in a thin black frame with a white passe-partout, RGBA with drop shadow."""
    w = int(height * poster.width / poster.height)
    frame = max(4, int(w * 0.035))
    inner = poster.resize((w - 2 * frame, height - 2 * frame), Image.LANCZOS)
    f = Image.new("RGB", (w, height), (18, 18, 18))
    # bevel hint
    d = ImageDraw.Draw(f)
    d.rectangle([frame * 0.35, frame * 0.35, w - frame * 0.35, height - frame * 0.35], outline=(40, 40, 40), width=max(1, frame // 6))
    f.paste(inner, (frame, frame))
    # inner shadow cast by the frame on the print
    sh = Image.new("L", (w, height), 0)
    ds = ImageDraw.Draw(sh)
    ds.rectangle([frame, frame, w - frame, frame + frame * 0.6], fill=70)
    ds.rectangle([frame, frame, frame + frame * 0.5, height - frame], fill=50)
    sh = sh.filter(ImageFilter.GaussianBlur(frame * 0.35))
    f = Image.composite(Image.new("RGB", f.size, (0, 0, 0)), f, sh.point(lambda v: v // 2))
    f.paste(Image.new("RGB", (w, frame), (18, 18, 18)), (0, 0))
    return f


def mockup(posters: list[Image.Image], label: str | None = None, canvas=(1080, 1350),
           wall=(196, 196, 200)) -> Image.Image:
    """Framed poster(s) on a neutral wall - TikTok/Instagram 4:5 format."""
    W, H = canvas
    img = Image.new("RGB", canvas, wall)
    n = len(posters)
    gap = int(W * 0.012)
    margin = int(W * 0.04)
    ratio = posters[0].height / posters[0].width
    fw = (W - 2 * margin - (n - 1) * gap) / n
    fh = int(min(fw * ratio, H * 0.66))
    fw = int(fh / ratio)
    total = n * fw + (n - 1) * gap
    x = (W - total) // 2
    y = int(H * 0.53 - fh / 2)
    shadow = Image.new("L", canvas, 0)
    ds = ImageDraw.Draw(shadow)
    for i in range(n):
        xi = x + i * (fw + gap)
        ds.rectangle([xi + fw * 0.02, y + fh * 0.03, xi + fw * 1.02, y + fh * 1.025], fill=150)
    shadow = shadow.filter(ImageFilter.GaussianBlur(W * 0.012))
    img = Image.composite(Image.new("RGB", canvas, (40, 40, 44)), img, shadow)
    for i, p in enumerate(posters):
        img.paste(_framed(p, fh), (x + i * (fw + gap), y))
    if label:
        d = ImageDraw.Draw(img)
        f = font("ArchivoBlack-Regular.ttf", size_for_cap_height("ArchivoBlack-Regular.ttf", W * 0.05))
        tw = f.getlength(label)
        padx, pady = W * 0.035, W * 0.022
        cap = W * 0.05
        bx0 = W / 2 - tw / 2 - padx
        by1 = y - W * 0.012
        by0 = by1 - cap - 2 * pady
        d.rounded_rectangle([bx0, by0, W / 2 + tw / 2 + padx, by1], radius=W * 0.018, fill=(10, 10, 10))
        d.text((W / 2, by1 - pady), label, font=f, fill="white", anchor="ms")
    return img
