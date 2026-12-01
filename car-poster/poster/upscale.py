"""Step 2 - Real-ESRGAN upscaling (x2 / x4), CPU or GPU.

Self-contained: the RRDBNet architecture is defined here and the official
weights (xinntao/Real-ESRGAN releases) are downloaded on first use, so the
fragile `basicsr` / `realesrgan` pip packages are not needed.

Backends:
  * ONNX Runtime, if models/RealESRGAN_x{2,4}plus.onnx exists (fast, no torch)
  * PyTorch otherwise (export to ONNX once with `python -m poster.upscale --export`)
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
WEIGHTS = {
    4: ("RealESRGAN_x4plus.pth",
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"),
    2: ("RealESRGAN_x2plus.pth",
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth"),
}


def _weights(scale: int) -> Path:
    name, url = WEIGHTS[scale]
    path = MODEL_DIR / name
    if not path.exists():
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        print(f"  downloading {name} ...")
        urllib.request.urlretrieve(url, path)
    return path


def _build_rrdbnet(scale: int):
    import torch
    from torch import nn
    from torch.nn import functional as F

    class RDB(nn.Module):
        def __init__(self, nf=64, gc=32):
            super().__init__()
            self.conv1 = nn.Conv2d(nf, gc, 3, 1, 1)
            self.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1)
            self.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1)
            self.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1)
            self.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1)
            self.lrelu = nn.LeakyReLU(0.2, inplace=True)

        def forward(self, x):
            x1 = self.lrelu(self.conv1(x))
            x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
            x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
            x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
            x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
            return x5 * 0.2 + x

    class RRDB(nn.Module):
        def __init__(self, nf, gc=32):
            super().__init__()
            self.rdb1, self.rdb2, self.rdb3 = RDB(nf, gc), RDB(nf, gc), RDB(nf, gc)

        def forward(self, x):
            return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x

    class RRDBNet(nn.Module):
        def __init__(self, scale, nf=64, nb=23, gc=32):
            super().__init__()
            self.scale = scale
            in_ch = 3 * (16 if scale == 1 else 4 if scale == 2 else 1)
            self.conv_first = nn.Conv2d(in_ch, nf, 3, 1, 1)
            self.body = nn.Sequential(*[RRDB(nf, gc) for _ in range(nb)])
            self.conv_body = nn.Conv2d(nf, nf, 3, 1, 1)
            self.conv_up1 = nn.Conv2d(nf, nf, 3, 1, 1)
            self.conv_up2 = nn.Conv2d(nf, nf, 3, 1, 1)
            self.conv_hr = nn.Conv2d(nf, nf, 3, 1, 1)
            self.conv_last = nn.Conv2d(nf, 3, 3, 1, 1)
            self.lrelu = nn.LeakyReLU(0.2, inplace=True)

        def forward(self, x):
            if self.scale == 2:
                x = F.pixel_unshuffle(x, 2)
            feat = self.conv_first(x)
            feat = feat + self.conv_body(self.body(feat))
            feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
            feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
            return self.conv_last(self.lrelu(self.conv_hr(feat)))

    net = RRDBNet(scale)
    state = torch.load(_weights(scale), map_location="cpu", weights_only=True)
    state = state.get("params_ema", state.get("params", state))
    net.load_state_dict(state, strict=True)
    return net.eval()


class Upscaler:
    def __init__(self, scale: int, tile: int = 256, pad: int = 12):
        assert scale in (2, 4)
        self.scale, self.tile, self.pad = scale, tile, pad
        onnx_path = MODEL_DIR / f"RealESRGAN_x{scale}plus.onnx"
        self.ort = None
        if onnx_path.exists():
            import onnxruntime as ort
            self.ort = ort.InferenceSession(str(onnx_path), providers=ort.get_available_providers())
            self.backend = "onnxruntime"
        else:
            try:
                import torch
            except ImportError as e:
                raise RuntimeError(
                    "Real-ESRGAN needs PyTorch (pip install torch) or an exported ONNX model "
                    f"in {MODEL_DIR}") from e
            self.torch = torch
            self.dev = "cuda" if torch.cuda.is_available() else "cpu"
            self.net = _build_rrdbnet(scale).to(self.dev)
            if self.dev == "cpu":
                torch.set_num_threads(max(1, torch.get_num_threads()))
            self.backend = f"torch/{self.dev}"

    def _run(self, x: np.ndarray) -> np.ndarray:
        """x: 1x3xHxW float32 in [0,1]."""
        if self.ort is not None:
            name = self.ort.get_inputs()[0].name
            return self.ort.run(None, {name: x})[0]
        with self.torch.inference_mode():
            t = self.torch.from_numpy(x).to(self.dev)
            return self.net(t).float().cpu().numpy()

    def upscale(self, rgb: np.ndarray, progress=None) -> np.ndarray:
        """rgb: HxWx3 float/uint8 0-255 -> (H*s)x(W*s)x3 float32 0-255. Tiled."""
        img = rgb.astype(np.float32) / 255.0
        h, w = img.shape[:2]
        s, T, P = self.scale, self.tile, self.pad
        # x2 model uses pixel_unshuffle -> dimensions must be even
        ph, pw = (h % 2, w % 2) if s == 2 else (0, 0)
        if ph or pw:
            img = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="edge")
        H, W = img.shape[:2]
        out = np.zeros((H * s, W * s, 3), np.float32)
        tiles = [(y, x) for y in range(0, H, T) for x in range(0, W, T)]
        for n, (y, x) in enumerate(tiles):
            y0, x0 = max(y - P, 0), max(x - P, 0)
            y1, x1 = min(y + T + P, H), min(x + T + P, W)
            patch = img[y0:y1, x0:x1]
            if s == 2 and ((y1 - y0) % 2 or (x1 - x0) % 2):
                patch = np.pad(patch, ((0, (y1 - y0) % 2), (0, (x1 - x0) % 2), (0, 0)), mode="edge")
            res = self._run(np.ascontiguousarray(patch.transpose(2, 0, 1)[None]))[0].transpose(1, 2, 0)
            ty1, tx1 = min(y + T, H), min(x + T, W)
            oy, ox = (y - y0) * s, (x - x0) * s
            out[y * s:ty1 * s, x * s:tx1 * s] = res[oy:oy + (ty1 - y) * s, ox:ox + (tx1 - x) * s]
            if progress:
                progress(n + 1, len(tiles))
        out = out[:h * s, :w * s]
        return np.clip(out * 255.0, 0, 255)


RESIZE_LIMIT = 1.3  # plain Lanczos enlargement is only allowed up to this factor


def plan_scale(factor: float, prefer: int | None = None) -> int | None:
    """Real-ESRGAN scale for a required enlargement factor (None = plain resize).

    x2 is ~4x cheaper than x4 on CPU, so it is used whenever the leftover
    enlargement after x2 stays within RESIZE_LIMIT (factor <= 2.6).
    """
    if factor <= RESIZE_LIMIT:
        return None
    if prefer in (2, 4):
        return prefer if prefer == 4 or factor <= 2 * RESIZE_LIMIT else 4
    return 2 if factor <= 2 * RESIZE_LIMIT else 4


def resize_float(arr: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """High quality Lanczos resize of a float image (any channel count). size=(w,h)."""
    import cv2
    interp = cv2.INTER_AREA if size[0] < arr.shape[1] else cv2.INTER_LANCZOS4
    return cv2.resize(arr.astype(np.float32), size, interpolation=interp)


def export_onnx(scale: int) -> Path:
    import torch
    net = _build_rrdbnet(scale)
    path = MODEL_DIR / f"RealESRGAN_x{scale}plus.onnx"
    dummy = torch.rand(1, 3, 64, 64)
    torch.onnx.export(net, dummy, str(path), input_names=["input"], output_names=["output"],
                      dynamic_axes={"input": {2: "h", 3: "w"}, "output": {2: "h", 3: "w"}},
                      opset_version=17)
    return path


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Real-ESRGAN helper")
    ap.add_argument("--export", action="store_true", help="export x2 and x4 to ONNX")
    a = ap.parse_args()
    if a.export:
        for sc in (2, 4):
            print("exported", export_onnx(sc))
