"""Training augmentation reproducing DeepfakeBench (albumentations 1.1.0 behaviour) with albumentations 2.0.8.

Geometric part (HorizontalFlip p0.5 -> Rotate ±10° p0.5) is applied by this module to the RGB crop, the SDF map
and landmarks with identical parameters: RGB uses INTER_LINEAR + BORDER_REFLECT_101 (1.1.0 Rotate defaults), the SDF
uses INTER_LINEAR with a large positive constant outside (= far from the face). Photometric part (GaussianBlur k∈{3,5,7}
with sigma from the kernel, OneOf[brightness/contrast ±0.1, FancyPCA, HSV] p0.5, JPEG Q40–100 p0.5) is RGB-only.
IsotropicResize is a no-op for 256² crops and is omitted.
"""
from __future__ import annotations

import random

import albumentations as A
import cv2
import numpy as np

SDF_FILL = 64.0


class DFBGaussianBlur(A.ImageOnlyTransform):
    """albumentations 1.1.0 GaussianBlur(blur_limit=(3,7), sigma_limit=0): odd kernel, sigma computed by OpenCV."""

    def __init__(self, blur_limit=(3, 7), p=0.5):
        super().__init__(p=p)
        self.blur_limit = blur_limit

    def apply(self, img, ksize=3, **params):
        return cv2.GaussianBlur(img, (ksize, ksize), sigmaX=0)

    def get_params(self):
        return {"ksize": int(self.py_random.choice(list(range(self.blur_limit[0], self.blur_limit[1] + 1, 2))))}


def build_photometric(cfg: dict, seed: int | None = None) -> A.Compose:
    a = cfg
    return A.Compose([
        DFBGaussianBlur(tuple(a["gaussian_blur"]["blur_limit"]), p=a["gaussian_blur"]["p"]),
        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=a["color_oneof"]["brightness"], contrast_limit=a["color_oneof"]["contrast"], p=1.0),
            A.FancyPCA(alpha=a["color_oneof"]["fancy_pca_alpha"], p=1.0),
            A.HueSaturationValue(*a["color_oneof"]["hsv"], p=1.0),
        ], p=a["color_oneof"]["p"]),
        A.ImageCompression(quality_range=tuple(a["jpeg"]["quality_range"]), p=a["jpeg"]["p"]),
    ], seed=seed)


def sample_geometry(cfg: dict, rng: random.Random) -> dict:
    flip = rng.random() < cfg["hflip_p"]
    angle = 0.0
    if rng.random() < cfg["rotate"]["p"]:
        lo, hi = cfg["rotate"]["limit"]
        angle = rng.uniform(lo, hi)
    return {"flip": flip, "angle": angle}


def rotation_matrix(angle: float, w: int, h: int) -> np.ndarray:
    # albumentations 1.1.0 F.rotate: cv2.getRotationMatrix2D((width/2, height/2), angle, 1.0)
    return cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)


def apply_geometry(img: np.ndarray, sdf: np.ndarray | None, pts: np.ndarray | None, geo: dict):
    """Apply flip then rotation to image (H,W,3 uint8), sdf (H,W float32) and points (N,2)."""
    h, w = img.shape[:2]
    if geo["flip"]:
        img = np.ascontiguousarray(img[:, ::-1])
        if sdf is not None:
            sdf = np.ascontiguousarray(sdf[:, ::-1])
        if pts is not None:
            pts = pts.copy()
            pts[:, 0] = (w - 1) - pts[:, 0]
    if geo["angle"] != 0.0:
        M = rotation_matrix(geo["angle"], w, h)
        img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        if sdf is not None:
            sdf = cv2.warpAffine(sdf, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=SDF_FILL)
        if pts is not None:
            pts = pts @ M[:, :2].T + M[:, 2]
    return img, sdf, pts


def to_tensor_normalized(img: np.ndarray, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)) -> np.ndarray:
    x = img.astype(np.float32) / 255.0
    x = (x - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1))
