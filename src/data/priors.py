"""Boundary priors: signed distance to the landmark convex hull, band maps P_d, Face X-ray style 4M(1-M)."""
from __future__ import annotations

import cv2
import numpy as np


def hull_mask(pts: np.ndarray, size: int = 256) -> np.ndarray:
    m = np.zeros((size, size), dtype=np.uint8)
    pts = np.asarray(pts, dtype=np.float32)
    if pts.shape[0] >= 3 and np.all(np.isfinite(pts)):
        hull = cv2.convexHull(np.round(pts).astype(np.int32))
        cv2.fillConvexPoly(m, hull, 1)
    return m


def signed_distance(pts: np.ndarray, size: int = 256) -> np.ndarray:
    """Pixel-unit signed distance to the convex-hull contour: negative inside, positive outside (float32)."""
    m = hull_mask(pts, size)
    if m.sum() == 0:
        return np.full((size, size), float(size), dtype=np.float32)
    inside = cv2.distanceTransform(m, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    outside = cv2.distanceTransform(1 - m, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return (outside - inside).astype(np.float32)


def band_prior(sdf: np.ndarray, d: float = 8.0, sigma: float | None = None) -> np.ndarray:
    """P_d = exp(-s^2 / (2 sigma^2)), sigma = d/2 by default."""
    sigma = d / 2.0 if sigma is None else sigma
    return np.exp(-(sdf.astype(np.float32) ** 2) / (2.0 * sigma * sigma)).astype(np.float32)


def hard_band(sdf: np.ndarray, d: float = 8.0) -> np.ndarray:
    return (np.abs(sdf) <= d).astype(np.float32)


def xray_prior(sdf: np.ndarray, soft_width: float = 8.0) -> np.ndarray:
    """B2: 4M(1-M) with M a soft hull mask sigmoid(-s / (soft_width/4))."""
    M = 1.0 / (1.0 + np.exp(np.clip(sdf / (soft_width / 4.0), -30, 30)))
    return (4.0 * M * (1.0 - M)).astype(np.float32)


def regions(sdf: np.ndarray, d: float):
    """P0 regions: band B_d, interior I_d, outer ring O_d, far background F."""
    return {
        "B": np.abs(sdf) <= d,
        "I": sdf < -d,
        "O": (sdf > d) & (sdf <= 3 * d),
        "F": sdf >= 32,
    }


# ---------------------------------------------------------------------------------------------
# Multi-channel region priors (design amendment 06, 2026-10-18): boundary band + landmark-defined
# organ regions built from the 81-point shape (crop coordinates). 68-point index convention:
# jaw 0-16, brows 17-26, nose 27-35, eyes 36-47, mouth 48-67; 81-point model adds forehead 68-80.
# ---------------------------------------------------------------------------------------------
ORGAN_IDX = {
    "eye_l": list(range(42, 48)) + list(range(22, 27)),   # subject's left eye + brow (image right)
    "eye_r": list(range(36, 42)) + list(range(17, 22)),
    "eyes": None,                                           # union of eye_l and eye_r
    "nose": list(range(27, 36)),
    "mouth": list(range(48, 68)),
    "forehead": list(range(68, 81)) + list(range(17, 27)),
}


def _soft_from_binary(m: np.ndarray, sigma: float) -> np.ndarray:
    """1 inside the region, Gaussian fall-off exp(-d²/2σ²) with d = distance outside it (σ <= 0: hard mask)."""
    if sigma <= 0:
        return m.astype(np.float32)
    d = cv2.distanceTransform((1 - m).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return np.exp(-(d.astype(np.float32) ** 2) / (2.0 * sigma * sigma)).astype(np.float32)


def organ_mask(pts81: np.ndarray, name: str, size: int = 256, r: int = 10, inside_hull: bool = True) -> np.ndarray:
    """Binary uint8 mask of one organ region: convex hull of its landmarks dilated by an r-px ellipse."""
    if name == "eyes":
        m = organ_mask(pts81, "eye_l", size, r, inside_hull) | organ_mask(pts81, "eye_r", size, r, inside_hull)
        return m
    m = hull_mask(pts81[ORGAN_IDX[name]], size)
    if r > 0:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    if inside_hull:
        m = m & hull_mask(pts81, size)
    return m


KINDS = {"BO": ["band", "eyes", "nose", "mouth", "skin"], "B": ["band"], "O": ["eyes", "nose", "mouth", "skin"], "F": ["face"], "U": ["u1", "u2", "u3", "u4", "u5"]}
PRIORITY = ["nose", "mouth", "eyes", "band", "skin"]   # small regions win where dilated regions overlap (06 §2.1)
MIN_AREA_PX = 512                                       # channel valid for the region loss if its 256² area >= this


def region_partition(pts81: np.ndarray, size: int = 256, band: dict | None = None, r: int = 10, sdf: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Hard (0/1 uint8) non-overlapping regions of the face: band |s − o| <= d (o < 0 = inward), eyes (both eyes + brows),
    nose, mouth (organ hulls dilated by r px, inside the face hull), skin = rest of the hull. Overlaps resolved by PRIORITY."""
    band = band or {"o": -8.0, "d": 16.0}
    if sdf is None:
        sdf = signed_distance(pts81, size)
    hull = (sdf <= 0).astype(np.uint8)
    raw = {"band": (np.abs(sdf - float(band["o"])) <= float(band["d"])).astype(np.uint8),
           "eyes": organ_mask(pts81, "eyes", size, r), "nose": organ_mask(pts81, "nose", size, r), "mouth": organ_mask(pts81, "mouth", size, r), "skin": hull}
    taken = np.zeros((size, size), np.uint8)
    out = {}
    for name in PRIORITY:
        m = raw[name] & (1 - taken)
        out[name] = m
        taken |= m
    out["face"] = taken  # union of all regions (band may extend up to o + d outside the hull)
    return out


_TPL_CACHE: dict = {}


def _template_parts(tpl81: np.ndarray, size: int, band: dict | None, r: int) -> dict:
    key = (tpl81.tobytes()[:64], size, tuple(sorted((band or {}).items())), r)
    if key not in _TPL_CACHE:
        from .align import umeyama  # noqa: PLC0415
        sdf = signed_distance(tpl81, size)
        raw = {"band": (np.abs(sdf - float((band or {"o": -8.0})["o"])) <= float((band or {"d": 16.0})["d"])).astype(np.uint8), "face": (sdf <= 0).astype(np.uint8)}
        for o in ("eye_l", "eye_r", "nose", "mouth"):
            raw[o] = hull_mask(tpl81[ORGAN_IDX[o]], size)            # undilated template organ hulls
        _TPL_CACHE[key] = raw
    return _TPL_CACHE[key]


def region_partition_free(pts81: np.ndarray, tpl81: np.ndarray, size: int = 256, band: dict | None = None, r: int = 10, centres_only: bool = False) -> dict[str, np.ndarray]:
    """Shape-free variant (06 §4.1 AS4′ fallback): the template's band, face and organ shapes are moved onto the frame with the
    global similarity transform template -> frame (4 degrees of freedom), and each organ is additionally translated so that its
    centroid matches the frame's organ landmarks. Organ size, openness and hull shape therefore come from the template only;
    the frame contributes position, scale, rotation and the organ centres."""
    from .align import umeyama  # noqa: PLC0415
    raw = _template_parts(tpl81, size, band, r)
    T = np.eye(3) if centres_only else umeyama(tpl81.astype(np.float64), pts81.astype(np.float64), True)
    if not np.isfinite(T).all():
        T = np.eye(3)
    A = T[:2, :3]   # centres_only: template band/face/organ shapes at template scale and pose; only organ centres follow the frame
    warp = lambda m, M: cv2.warpAffine(m, M.astype(np.float64), (size, size), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    hull = warp(raw["face"], A)
    out_raw = {"band": warp(raw["band"], A), "skin": hull}
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    organs = {}
    for o in ("eye_l", "eye_r", "nose", "mouth"):
        ct = tpl81[ORGAN_IDX[o]].mean(0); cf = pts81[ORGAN_IDX[o]].mean(0)
        shift = cf - (A[:, :2] @ ct + A[:, 2])
        M = A.copy(); M[:, 2] += shift
        m = warp(raw[o], M)
        organs[o] = (cv2.dilate(m, ker) if r > 0 else m) & hull
    out_raw["eyes"] = organs["eye_l"] | organs["eye_r"]; out_raw["nose"] = organs["nose"]; out_raw["mouth"] = organs["mouth"]
    taken = np.zeros((size, size), np.uint8); out = {}
    for name in PRIORITY:
        m = out_raw[name] & (1 - taken); out[name] = m; taken |= m
    out["face"] = taken
    return out


def region_prior(pts81: np.ndarray | None, kind: str = "BO", size: int = 256, out_size: int = 64, band: dict | None = None, r: int = 10,
                 sigma: float = 4.0, sdf: np.ndarray | None = None, shape: str = "landmark", tpl81: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Soft region prior P̃ ∈ [0,1]^{K×out×out} (float32) and the valid-channel flags (K,) bool (design amendment 06 §2).
    kind: BO (band, eyes, nose, mouth, skin), B (band only, organs not removed), O (eyes, nose, mouth, skin′ = hull − organs),
    F (whole face, 1 channel), U (uniform 1/K, K = 5). The hard partition is drawn at `size`, area-averaged to `out_size`,
    then blurred with σ·out_size/size px; a blurred partition sums to <= 1. pts81 None -> template must be supplied by caller;
    here it yields the uniform prior."""
    names = KINDS[kind]
    K = len(names)
    if kind == "U" or pts81 is None or not np.all(np.isfinite(pts81)):
        return np.full((K, out_size, out_size), 1.0 / K, np.float32), np.ones(K, bool)
    if shape in ("free", "centres"):
        assert tpl81 is not None, "shape-free prior needs the template landmarks"
        part = region_partition_free(pts81, tpl81, size, band, r, centres_only=(shape == "centres"))
        if kind == "B":
            hard = {"band": _template_parts(tpl81, size, band, r)["band"]}
            from .align import umeyama  # noqa: PLC0415
            T = np.eye(3) if shape == "centres" else umeyama(tpl81.astype(np.float64), pts81.astype(np.float64), True); T = T if np.isfinite(T).all() else np.eye(3)
            hard = {"band": cv2.warpAffine(hard["band"], T[:2, :3], (size, size), flags=cv2.INTER_NEAREST)}
        elif kind == "BO":
            hard = {n: part[n] for n in names}
        elif kind == "O":
            hard = {n: part[n] for n in ("eyes", "nose", "mouth")}; hard["skin"] = part["skin"] | part["band"]
        else:
            hard = {"face": part["face"]}
    elif kind == "B":
        if sdf is None:
            sdf = signed_distance(pts81, size)
        b = band or {"o": -8.0, "d": 16.0}
        hard = {"band": (np.abs(sdf - float(b["o"])) <= float(b["d"])).astype(np.uint8)}
    else:
        part = region_partition(pts81, size, band, r, sdf)
        if kind == "BO":
            hard = {n: part[n] for n in names}
        elif kind == "O":
            hard = {n: part[n] for n in ("eyes", "nose", "mouth")}
            hard["skin"] = part["skin"] | (part["band"] & (part["face"] > 0) & ((sdf if sdf is not None else signed_distance(pts81, size)) <= 0).astype(np.uint8))
        else:  # F
            hard = {"face": part["face"]}
    valid = np.array([hard[n].sum() >= MIN_AREA_PX for n in names], bool)
    P = np.zeros((K, out_size, out_size), np.float32)
    s_out = sigma * out_size / size
    ks = int(2 * round(3 * s_out) + 1)
    for k, n in enumerate(names):
        m = cv2.resize(hard[n].astype(np.float32), (out_size, out_size), interpolation=cv2.INTER_AREA)
        P[k] = cv2.GaussianBlur(m, (ks, ks), s_out) if s_out > 0 else m
    return np.clip(P, 0.0, 1.0), valid
