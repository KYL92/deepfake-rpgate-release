"""Sequential video decoding (no seeking) and DeepfakeBench-style frame selection."""
from __future__ import annotations

from typing import Iterator

import cv2
import numpy as np


def count_frames(path: str) -> tuple[int, int, int, int]:
    """Return (n_decoded, n_meta, width, height) by grabbing every frame sequentially."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return 0, 0, 0, 0
    n_meta = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    return n, n_meta, w, h


def select_indices(n: int, k: int = 32) -> np.ndarray:
    """linspace(0, n-1, k, endpoint=True, dtype=int); if n < k all frames once."""
    if n <= 0:
        return np.zeros((0,), dtype=int)
    if n < k:
        return np.arange(n, dtype=int)
    return np.linspace(0, n - 1, k, endpoint=True, dtype=int)


def iter_frames(path: str, wanted: np.ndarray) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (frame_idx, BGR frame) for the wanted indices, reading sequentially."""
    wanted_set = set(int(i) for i in wanted)
    if not wanted_set:
        return
    last = max(wanted_set)
    cap = cv2.VideoCapture(path)
    i = 0
    while i <= last:
        if i in wanted_set:
            ok, frame = cap.read()
            if not ok:
                break
            yield i, frame
        else:
            if not cap.grab():
                break
        i += 1
    cap.release()
