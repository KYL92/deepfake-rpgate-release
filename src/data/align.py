"""Face alignment identical to DeepfakeBench preprocessing/preprocess.py::img_align_crop.

DeepfakeBench uses scikit-image SimilarityTransform (Umeyama, estimate_scale=True).
scikit-image is not installed here, so the same algorithm is implemented in numpy.
"""
from __future__ import annotations

import cv2
import numpy as np

# ArcFace 112x112 five-point template (left eye, right eye, nose, left mouth, right mouth)
ARCFACE_112 = np.array(
    [[30.2946, 51.6963], [65.5318, 51.5014], [48.0252, 71.7366], [33.5493, 92.3655], [62.7299, 92.2041]],
    dtype=np.float32,
)
# 0-based indices into the dlib 81/68-point shape that DeepfakeBench feeds to the template
FIVE_POINT_IDX = (37, 44, 30, 49, 55)


def dfb_template(outsize: int = 256, scale: float = 1.3) -> np.ndarray:
    """Destination points exactly as DeepfakeBench computes them (outsize square)."""
    dst = ARCFACE_112.copy()
    dst[:, 0] += 8.0  # target_size[1] == 112 branch
    dst *= outsize / 112.0
    margin = outsize * (scale - 1) / 2.0
    dst += margin
    dst *= outsize / (outsize + 2 * margin)
    return dst


def umeyama(src: np.ndarray, dst: np.ndarray, estimate_scale: bool = True) -> np.ndarray:
    """Least-squares similarity transform (Umeyama 1991), as in scikit-image `_umeyama`.

    Returns the 3x3 homogeneous matrix T with dst ~ T @ src.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    num, dim = src.shape
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_demean = src - src_mean
    dst_demean = dst - dst_mean
    A = dst_demean.T @ src_demean / num
    d = np.ones((dim,), dtype=np.float64)
    if np.linalg.det(A) < 0:
        d[dim - 1] = -1
    T = np.eye(dim + 1, dtype=np.float64)
    U, S, V = np.linalg.svd(A)
    rank = np.linalg.matrix_rank(A)
    if rank == 0:
        return np.full_like(T, np.nan)
    if rank == dim - 1:
        if np.linalg.det(U) * np.linalg.det(V) > 0:
            T[:dim, :dim] = U @ V
        else:
            s = d[dim - 1]
            d[dim - 1] = -1
            T[:dim, :dim] = U @ np.diag(d) @ V
            d[dim - 1] = s
    else:
        T[:dim, :dim] = U @ np.diag(d) @ V
    scale = 1.0 / src_demean.var(axis=0).sum() * (S @ d) if estimate_scale else 1.0
    T[:dim, dim] = dst_mean - scale * (T[:dim, :dim] @ src_mean.T)
    T[:dim, :dim] *= scale
    return T


def estimate_align_matrix(landmarks: np.ndarray, outsize: int = 256, scale: float = 1.3) -> np.ndarray:
    """2x3 affine matrix mapping original-frame coords -> crop coords.

    `landmarks` is the full dlib shape (81 or 68 points, (N,2)); the five DeepfakeBench points are selected here.
    """
    src = np.asarray(landmarks, dtype=np.float32)[list(FIVE_POINT_IDX)]
    T = umeyama(src, dfb_template(outsize, scale), estimate_scale=True)
    return T[:2, :].astype(np.float64)


def warp(img: np.ndarray, M: np.ndarray, outsize: int = 256, flags: int = cv2.INTER_LINEAR) -> np.ndarray:
    """cv2.warpAffine with the DeepfakeBench defaults (linear interpolation, constant black border)."""
    return cv2.warpAffine(img, M.astype(np.float64), (outsize, outsize), flags=flags)


def transform_points(pts: np.ndarray, M: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64)
    return pts @ M[:, :2].T + M[:, 2]


def matrix_scale_rotation(M: np.ndarray) -> tuple[float, float]:
    """Return (uniform scale, rotation in degrees) of a 2x3 similarity matrix."""
    a, b = M[0, 0], M[0, 1]
    s = float(np.hypot(a, b))
    rot = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    return s, rot


def shift_matrix_for_center_crop(M_a: np.ndarray, width_a: int, width_m: int) -> np.ndarray:
    """Protocol rule 4 (P0): manipulated frame = horizontally centre-cropped original.

    x_a = x_m + dx with dx = (W_a - W_m)/2, so M_m = M_a with translation += dx * M_a[:, 0].
    """
    dx = (width_a - width_m) / 2.0
    M_m = M_a.copy()
    M_m[:, 2] += dx * M_a[:, 0]
    return M_m
