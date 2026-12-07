"""P0 pair extraction (protocol "P0 common rules: paired-frame extraction and alignment check").

For one original test ID a: common indices I_a = linspace(0, N*_a - 1, 32); LM1 (dlib HOG + 81 points) on the
original frames gives M_a; the same M_a (shifted by dx for centre-cropped F2F/NT) crops the original and all five
manipulated videos, so |fake - real| reflects the manipulation only. Alignment is verified per frame with the
background MAD at offsets δ ∈ {-2..2}; frames with MAD_bg(0) > 3.0 are dropped and a pair is excluded when the
32-frame mean MAD has its argmin away from 0 or fewer than 24 valid frames remain.
Outputs: {PAIR_ROOT}/{a}/real.npz and {method}.npz.
"""
from __future__ import annotations
import os, time
import numpy as np, cv2

from ..data import catalog
from ..data.decode import iter_frames
from ..data.landmarks import DlibLandmarker, hull_fraction
from ..data.align import estimate_align_matrix, warp, transform_points, shift_matrix_for_center_crop
from ..data.priors import signed_distance
from .common import METHODS, FOLDER, CROP, PAIR_ROOT, luma_bgr

_LM = None
HULL_MIN, HULL_MAX = 0.2, 0.8


def _lm() -> DlibLandmarker:
    global _LM
    if _LM is None:
        _LM = DlibLandmarker(upsample=1)
    return _LM


def bg_mask(lm: np.ndarray, W: int, H: int, factor: float = 1.8) -> np.ndarray:
    """True outside the landmark-hull bounding box enlarged by `factor` about its centre."""
    x0, y0 = lm.min(0)
    x1, y1 = lm.max(0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hw, hh = (x1 - x0) / 2 * factor, (y1 - y0) / 2 * factor
    m = np.ones((H, W), bool)
    m[max(0, int(cy - hh)):min(H, int(cy + hh) + 1), max(0, int(cx - hw)):min(W, int(cx + hw) + 1)] = False
    return m


def extract_id(row: dict, K: int = 32, delta: int = 2, mad_max: float = 3.0, min_valid: int = 24, comp: str = "c23", tag: str | None = None) -> dict:
    a = str(row["target_id"])
    out_dir = os.path.join(PAIR_ROOT, tag or comp, a)
    os.makedirs(out_dir, exist_ok=True)
    ff = catalog.ff_root()
    now = time.strftime("%Y-%m-%dT%H:%M:%S")
    base = dict(target_id=a, comp=comp, time=now)
    metas, fails = [], []
    n_star = int(row["N_star"])
    idx = np.linspace(0, n_star - 1, K, endpoint=True, dtype=int) if n_star >= K else np.arange(n_star)
    K = len(idx)
    pos = {int(f): k for k, f in enumerate(idx)}
    W_a, H_a = int(row["W_a"]), int(row["H_a"])

    # --- original: landmarks, M_a, crops, SDF, full-frame luminance and background masks --------
    orig = os.path.join(ff, "original_sequences", "youtube", comp, "videos", f"{a}.mp4")
    Y_a: list = [None] * K
    bg: list = [None] * K
    M_a = np.full((K, 2, 3), np.nan, np.float64)
    crops_a = np.zeros((K, CROP, CROP, 3), np.uint8)
    sdf = np.full((K, CROP, CROP), np.nan, np.float16)
    lm81c = np.full((K, 81, 2), np.nan, np.float32)
    lm81o = np.full((K, 81, 2), np.nan, np.float32)
    src = np.array(["none"] * K, dtype="U8")
    det_ok = np.zeros(K, bool)
    for fi, bgr in iter_frames(orig, idx):
        k = pos[fi]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        det = _lm().detect_and_predict(rgb, largest=True)
        if det is None:
            fails.append({**base, "method": "real", "frame_idx": fi, "stage": "detect", "reason": "no_face", "value": ""})
            continue
        M = estimate_align_matrix(det.lm81, CROP, 1.3)
        if not np.all(np.isfinite(M)):
            fails.append({**base, "method": "real", "frame_idx": fi, "stage": "landmark", "reason": "degenerate_transform", "value": ""})
            continue
        crop = warp(rgb, M, CROP)
        det2 = _lm().detect_and_predict(crop, largest=False)
        pts, s = None, "LM1-T"
        if det2 is not None and HULL_MIN <= hull_fraction(det2.lm81, CROP) <= HULL_MAX:
            pts, s = det2.lm81, "LM1"
        else:
            pts = transform_points(det.lm81, M)
            if not (HULL_MIN <= hull_fraction(pts, CROP) <= HULL_MAX):
                s = "LM1-T-qc"
                fails.append({**base, "method": "real", "frame_idx": fi, "stage": "qc", "reason": "hull_frac_out", "value": round(hull_fraction(pts, CROP), 4)})
        M_a[k], crops_a[k], lm81c[k], lm81o[k], src[k] = M, crop, pts, det.lm81, s
        sdf[k] = signed_distance(pts, CROP).astype(np.float16)
        Y_a[k] = luma_bgr(bgr)
        bg[k] = bg_mask(det.lm81, W_a, H_a)
        det_ok[k] = True
    np.savez(os.path.join(out_dir, "real.npz"), crops=crops_a, sdf=sdf, lm81=lm81c, lm81_orig=lm81o, lm_source=src, M=M_a,
             frame_idx=idx.astype(np.int32), det_ok=det_ok, W=W_a, H=H_a, n_star=n_star)
    metas.append(dict(target_id=a, comp=comp, method="real", video_id=a, dx=0, n_frames=K, n_det_ok=int(det_ok.sum()),
                      n_valid=int(det_ok.sum()), mad0_median=np.nan, argmin_delta=0, pair_ok=bool(det_ok.sum() >= min_valid), reason=""))

    # --- manipulated videos: MAD alignment check + crops with the shifted M_a ---------------------
    for m in METHODS:
        vid = str(row.get(f"vid_{m}", "") or "")
        if not vid or vid == "nan":
            continue
        path = os.path.join(ff, "manipulated_sequences", FOLDER[m], comp, "videos", f"{vid}.mp4")
        W_m, H_m, n_m = int(row[f"W_{m}"]), int(row[f"H_{m}"]), int(row[f"n_{m}"])
        dx = (W_a - W_m) // 2
        if H_m != H_a or dx < 0:
            fails.append({**base, "method": m, "frame_idx": -1, "stage": "pair_align", "reason": "geometry_mismatch", "value": f"{W_m}x{H_m} vs {W_a}x{H_a}"})
            metas.append(dict(target_id=a, comp=comp, method=m, video_id=vid, dx=dx, n_frames=K, n_det_ok=int(det_ok.sum()), n_valid=0,
                              mad0_median=np.nan, argmin_delta=99, pair_ok=False, reason="geometry_mismatch"))
            continue
        need: dict[int, list] = {}
        for k, i in enumerate(idx):
            for d in range(-delta, delta + 1):
                j = int(i) + d
                if 0 <= j < n_m:
                    need.setdefault(j, []).append((k, d))
        mad = np.full((K, 2 * delta + 1), np.nan, np.float32)
        crops = np.zeros((K, CROP, CROP, 3), np.uint8)
        have = np.zeros(K, bool)
        for j, bgr in iter_frames(path, np.array(sorted(need))):
            Ym = None
            for k, d in need[j]:
                if not det_ok[k]:
                    continue
                if Ym is None:
                    Ym = luma_bgr(bgr)
                Ya = Y_a[k][:, dx:dx + W_m]
                bgm = bg[k][:, dx:dx + W_m]
                if Ya.shape == Ym.shape and bgm.any():
                    mad[k, d + delta] = np.abs(Ym - Ya)[bgm].mean()
                if d == 0:
                    Mm = shift_matrix_for_center_crop(M_a[k], W_a, W_m)
                    crops[k] = warp(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), Mm, CROP)
                    have[k] = True
        both = det_ok & have
        valid = both & (mad[:, delta] <= mad_max)
        for k in np.where(both & ~valid)[0]:
            fails.append({**base, "method": m, "frame_idx": int(idx[k]), "stage": "pair_align", "reason": "mad_bg_gt3", "value": round(float(mad[k, delta]), 3)})
        if both.any():
            mean_mad = np.nanmean(mad[both], 0)
            amin = int(np.nanargmin(mean_mad)) - delta if np.isfinite(mean_mad).any() else 99
        else:
            amin = 99
        reason = ""
        if amin != 0:
            reason = "offset_nonzero"
        elif valid.sum() < min_valid:
            reason = "too_few_valid"
        pair_ok = reason == ""
        if not pair_ok:
            fails.append({**base, "method": m, "frame_idx": -1, "stage": "pair_align", "reason": reason, "value": f"argmin={amin},valid={int(valid.sum())}"})
        np.savez(os.path.join(out_dir, f"{m}.npz"), crops=crops, mad=mad, valid=valid, have=have, dx=dx, W=W_m, H=H_m, n=n_m,
                 pair_ok=pair_ok, argmin_delta=amin, video_id=vid)
        metas.append(dict(target_id=a, comp=comp, method=m, video_id=vid, dx=dx, n_frames=K, n_det_ok=int(det_ok.sum()), n_valid=int(valid.sum()),
                          mad0_median=float(np.nanmedian(mad[both, delta])) if both.any() else np.nan, argmin_delta=amin, pair_ok=pair_ok, reason=reason))
    with open(os.path.join(out_dir, "done"), "w") as f:
        f.write(now)
    return {"meta": metas, "fails": fails}
