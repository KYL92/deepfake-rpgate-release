"""Face detection and landmark prediction wrappers (dlib HOG + 81/68-point predictors, MediaPipe as LM2)."""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass

import cv2
import dlib
import numpy as np

MODELS_DIR = os.environ.get("DF_MODELS_DIR", os.path.join(os.path.dirname(__file__), "..", "..", "models"))
P81 = os.path.join(MODELS_DIR, "shape_predictor_81_face_landmarks.dat")
P68 = os.path.join(MODELS_DIR, "shape_predictor_68_face_landmarks.dat")
MP_TASK = os.path.join(MODELS_DIR, "face_landmarker.task")


def sha256_8(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:8]


def shape_to_np(shape) -> np.ndarray:
    return np.array([[p.x, p.y] for p in shape.parts()], dtype=np.float32)


@dataclass
class Detection:
    box: dlib.rectangle
    lm81: np.ndarray  # (81,2)
    lm68: np.ndarray  # (68,2)


class DlibLandmarker:
    """One detector + two predictors per process. Pass RGB uint8 images."""

    def __init__(self, upsample: int = 1):
        self.det = dlib.get_frontal_face_detector()
        self.p81 = dlib.shape_predictor(P81)
        self.p68 = dlib.shape_predictor(P68)
        self.upsample = upsample
        self.tool_ver = f"dlib{dlib.__version__}-81_{sha256_8(P81)}-68_{sha256_8(P68)}"

    def detect(self, rgb: np.ndarray, largest: bool = True) -> dlib.rectangle | None:
        faces = self.det(rgb, self.upsample)
        if len(faces) == 0:
            return None
        if largest:
            return max(faces, key=lambda r: r.width() * r.height())
        return faces[0]

    def predict(self, rgb: np.ndarray, box: dlib.rectangle) -> Detection:
        return Detection(box, shape_to_np(self.p81(rgb, box)), shape_to_np(self.p68(rgb, box)))

    def detect_and_predict(self, rgb: np.ndarray, largest: bool = True) -> Detection | None:
        box = self.detect(rgb, largest)
        return None if box is None else self.predict(rgb, box)


class MediaPipeLandmarker:
    """LM2: MediaPipe Tasks FaceLandmarker (478 points). Lazily constructed; used only as a fallback."""

    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        opts = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MP_TASK),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
        )
        self.lm = vision.FaceLandmarker.create_from_options(opts)

    def predict(self, rgb: np.ndarray) -> np.ndarray | None:
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = self.lm.detect(img)
        if not res.face_landmarks:
            return None
        h, w = rgb.shape[:2]
        return np.array([[p.x * w, p.y * h] for p in res.face_landmarks[0]], dtype=np.float32)


def hull_fraction(pts: np.ndarray, size: int = 256) -> float:
    """Area of the convex hull of `pts` divided by the crop area."""
    pts = np.asarray(pts, dtype=np.float32)
    if pts.shape[0] < 3 or not np.all(np.isfinite(pts)):
        return float("nan")
    hull = cv2.convexHull(pts)
    return float(cv2.contourArea(hull)) / float(size * size)
