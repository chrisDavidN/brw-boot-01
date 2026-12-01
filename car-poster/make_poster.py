#!/usr/bin/env python3
"""Spec-sheet car poster generator.

  python make_poster.py configs/volvo_ex60.json
  python make_poster.py configs/*.json --size 50x70 --bleed 3
  python make_poster.py configs/a.json configs/b.json --duo "DUO 01"
  python make_poster.py configs/volvo_ex60.json --draft      # fast 100 dpi check
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from poster.output import mockup, save_outputs  # noqa: E402
from poster.render import PosterConfig, render_poster  # noqa: E402


def load_jsonc(path: Path) -> dict:
    """JSON with // and /* */ comments allowed (as in the example config)."""
    src, out, i, in_str = path.read_text(encoding="utf-8"), [], 0, False
    while i < len(src):
        c = src[i]
        if in_str:
            out.append(c)
            if c == "\\":
                out.append(src[i + 1]); i += 1
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True; out.append(c)
        elif src.startswith("//", i):
            i = src.find("\n", i); i = len(src) if i < 0 else i; continue
        elif src.startswith("/*", i):
            i = src.find("*/", i) + 2; continue
        else:
            out.append(c)
        i += 1
    return json.loads("".join(out))


def resolve_image(img: str, cfg_path: Path) -> Path:
    for base in (Path.cwd(), cfg_path.parent, cfg_path.parent.parent, ROOT):
        p = (base / img).resolve()
        if p.exists():
            return p
    raise FileNotFoundError(f"image '{img}' not found (relative to cwd, config dir or {ROOT})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="+", type=Path, help="JSON config file(s)")
    ap.add_argument("--size", help="override size: A4, A3, A2, 30x40, 50x70, 300x400mm ...")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--draft", action="store_true", help="100 dpi, no Real-ESRGAN (fast layout check)")
    ap.add_argument("--bleed", type=float, default=0.0, help="bleed in mm for print shops (e.g. 3)")
    ap.add_argument("--out", type=Path, default=ROOT / "output")
    ap.add_argument("--formats", default="png,pdf,jpg", help="comma list of png,pdf,jpg")
    ap.add_argument("--model", choices=["birefnet-general", "isnet-general-use"], help="force segmentation model")
    ap.add_argument("--no-upscale", action="store_true", help="never use Real-ESRGAN")
    ap.add_argument("--esrgan", type=int, choices=[2, 4],
                    help="force Real-ESRGAN scale (default: x2 when enough, else x4)")
    ap.add_argument("--no-cache", action="store_true", help="recompute cutout and upscale")
    ap.add_argument("--mockup", action="store_true", help="also write a framed 4:5 social mockup per poster")
    ap.add_argument("--duo", metavar="LABEL", help="render all configs side by side in one mockup with this label")
    a = ap.parse_args(argv)

    dpi = 100 if a.draft else a.dpi
    formats = tuple(f.strip() for f in a.formats.split(","))
    rendered = []
    for cpath in a.configs:
        t = time.time()
        raw = load_jsonc(cpath)
        cfg = PosterConfig.from_dict(raw)
        if a.size:
            cfg.size = a.size
        print(f"> {cpath.name}: {cfg.brand} {cfg.model} {cfg.suffix} - {cfg.size} @ {dpi} dpi")
        img, info = render_poster(cfg, resolve_image(cfg.image, cpath), dpi=dpi, bleed_mm=a.bleed,
                                  model=a.model, allow_esrgan=not (a.no_upscale or a.draft),
                                  use_cache=not a.no_cache, esrgan_scale=a.esrgan)
        slug = cfg.slug + ("_draft" if a.draft else "")
        files = save_outputs(img, a.out, slug, cfg.size, dpi, formats)
        if a.mockup:
            m = a.out / f"{slug}_mockup.jpg"
            mockup([img]).save(m, quality=92)
            files.append(m)
        rendered.append(img)
        print(f"  {info['size_px'][0]}x{info['size_px'][1]} px, accent {info['accent']}, "
              f"{time.time() - t:.0f}s")
        for f in files:
            print(f"  -> {f}")
    if a.duo:
        if len(rendered) < 2:
            ap.error("--duo needs at least two configs")
        m = a.out / f"{a.duo.lower().replace(' ', '_')}_mockup.jpg"
        mockup(rendered, label=a.duo).save(m, quality=92)
        print(f"  -> {m}")


if __name__ == "__main__":
    main()
