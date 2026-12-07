"""Test-time image degradations for the robustness evaluation (14 §3 E2), applied to the aligned 256x256 RGB crop before
normalisation. Deterministic: the noise seed is derived from the crop path, so every run sees the same corrupted frames.
Codes: none | jpeg-q<quality> | blur-s<sigma> | noise-s<std on 0-255> | down-<scale>."""
from __future__ import annotations

import zlib

import cv2
import numpy as np

from .data.dataset import FrameDataset

PERTURBS = ["jpeg-q50", "jpeg-q30", "blur-s1", "blur-s2", "noise-s5", "noise-s10", "down-0.5"]


def perturb_image(img: np.ndarray, code: str, seed: int = 0) -> np.ndarray:
    """img: RGB uint8 (H,W,3) -> degraded RGB uint8 of the same size."""
    if code == "none":
        return img
    kind, val = code.split("-", 1)
    if kind == "jpeg":
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(val[1:])])
        assert ok
        return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if kind == "blur":
        return cv2.GaussianBlur(img, (0, 0), sigmaX=float(val[1:]), borderType=cv2.BORDER_REFLECT_101)
    if kind == "noise":
        n = np.random.default_rng(seed).normal(0.0, float(val[1:]), img.shape)
        return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)
    if kind == "down":
        h, w = img.shape[:2]
        sc = float(val)
        small = cv2.resize(img, (max(1, round(w * sc)), max(1, round(h * sc))), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    raise ValueError(code)


class PerturbedDataset(FrameDataset):
    def __init__(self, *args, perturb: str = "none", **kwargs):
        super().__init__(*args, **kwargs)
        self.perturb = perturb

    def _read_image(self, row) -> np.ndarray:
        img = super()._read_image(row)
        return perturb_image(img, self.perturb, seed=zlib.crc32(str(row.crop_path).encode()))
