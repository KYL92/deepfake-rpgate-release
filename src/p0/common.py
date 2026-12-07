"""Shared helpers for the P0 pilot measurements (protocol "P0 per-item procedures")."""
from __future__ import annotations
import os
import numpy as np, cv2, yaml

from ..data import catalog

METHODS = ["DF", "F2F", "FaceSwap", "NT", "FSh"]
SWAP_METHODS = ["DF", "FaceSwap", "FSh"]  # face replacement; F2F and NT are re-enactment
FOLDER = {v: k for k, v in catalog.FF_METHODS.items()}  # method code -> FF++ folder name
CROP = 256
DS = (4, 8, 16)
EPS = 0.05           # P0-1 residual floor epsilon [assumption]
F_MIN_PIX = 1000     # far background F must have >= this many pixels, else fall back to full-frame background
P0_ROOT = os.path.join(catalog.DERIVED_ROOT, "p0")
PAIR_ROOT = os.path.join(P0_ROOT, "pairs")
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def luma_bgr(bgr: np.ndarray) -> np.ndarray:
    """BT.601 luminance as float32 from a BGR uint8 frame."""
    b, g, r = bgr[..., 0].astype(np.float32), bgr[..., 1].astype(np.float32), bgr[..., 2].astype(np.float32)
    return 0.299 * r + 0.587 * g + 0.114 * b


def luma_rgb(rgb: np.ndarray) -> np.ndarray:
    r, g, b = rgb[..., 0].astype(np.float32), rgb[..., 1].astype(np.float32), rgb[..., 2].astype(np.float32)
    return 0.299 * r + 0.587 * g + 0.114 * b


def dct_matrix(n: int = 8) -> np.ndarray:
    k = np.arange(n)[:, None]
    x = np.arange(n)[None, :]
    D = np.cos(np.pi * (2 * x + 1) * k / (2 * n)) * np.sqrt(2.0 / n)
    D[0] /= np.sqrt(2.0)
    return D.astype(np.float32)


_D8 = dct_matrix(8)
_U, _V = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
HF_MASK = ((_U + _V) >= 8).astype(np.float32)  # Σ_{u+v>=8} C^2


def dct_hf_energy(Y: np.ndarray) -> np.ndarray:
    """8x8 orthonormal block DCT on the crop grid -> high-frequency energy per block, shape (32, 32)."""
    h, w = Y.shape
    blk = Y.reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3)       # (bh, bw, 8, 8)
    C = np.einsum("ij,abjk,lk->abil", _D8, blk, _D8)
    return ((C * C) * HF_MASK).sum((-1, -2))


def load_srm() -> list[np.ndarray]:
    with open(os.path.join(REPO, "configs", "hf", "srm3.yaml")) as f:
        cfg = yaml.safe_load(f)
    return [np.array(k["values"], np.float32) * float(k["scale"]) for k in cfg["kernels"]]


_SRM = None


def srm_energy(Y: np.ndarray) -> np.ndarray:
    """Mean squared SRM residual over the 3 fixed kernels (fp32), per pixel."""
    global _SRM
    if _SRM is None:
        _SRM = load_srm()
    acc = np.zeros_like(Y, dtype=np.float32)
    for k in _SRM:
        r = cv2.filter2D(Y, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT_101)
        acc += r * r
    return acc / len(_SRM)


def block_weights(mask: np.ndarray, b: int = 8) -> np.ndarray:
    h, w = mask.shape
    return mask.astype(np.float32).reshape(h // b, b, w // b, b).mean((1, 3))


def region_mean(m: np.ndarray, mask: np.ndarray) -> float:
    """Mean of a pixel map (same shape as mask) or a block map (mask average-pooled to block weights)."""
    if m.shape == mask.shape:
        return float(m[mask].mean()) if mask.any() else float("nan")
    w = block_weights(mask, mask.shape[0] // m.shape[0])
    s = w.sum()
    return float((m * w).sum() / s) if s > 0 else float("nan")
