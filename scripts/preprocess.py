#!/usr/bin/env python
"""Step 1.4 preprocessing: sequential decode -> dlib HOG -> 81pt -> DeepfakeBench 5-point alignment (256^2)
-> re-detection on the crop -> PNG crops + per-video landmark/matrix/SDF caches -> manifest + fail log.

Usage:
  python scripts/preprocess.py --set FFc23 --workers 12                 # full set
  python scripts/preprocess.py --set FFc23 --subset smoke --workers 12  # smoke subset (64/16 videos per class)
  python scripts/preprocess.py --set CDFv2 --subset smoke
Per-video outputs are idempotent (meta.json marks completion), so re-running only processes missing videos.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src.data import catalog  # noqa: E402
from src.data.align import estimate_align_matrix, matrix_scale_rotation, transform_points, warp  # noqa: E402
from src.data.decode import count_frames, iter_frames, select_indices  # noqa: E402
from src.data.landmarks import DlibLandmarker, MediaPipeLandmarker, hull_fraction  # noqa: E402
from src.data.priors import signed_distance  # noqa: E402

CROP = 256
HULL_MIN, HULL_MAX = 0.20, 0.80
MANIFEST_COLS = [
    "dataset", "split", "method", "video_id", "target_id", "source_id", "label",
    "frame_idx", "n_decoded", "n_meta", "width", "height",
    "crop_path", "align_scale", "align_rot", "hull_frac",
    "lm_source", "fail_stage", "prior_path", "prior_row", "mask_path", "tool_ver",
]
FAIL_COLS = ["dataset", "video_id", "method", "label", "frame_idx", "stage", "reason", "value", "fallback", "tool_ver", "time"]

_LM: DlibLandmarker | None = None
_MP: MediaPipeLandmarker | None = None
_TOOL_VER = ""


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "nocommit"


def _init(commit: str):
    global _LM, _TOOL_VER
    cv2.setNumThreads(1)
    _LM = DlibLandmarker(upsample=1)
    _TOOL_VER = f"{_LM.tool_ver}-{commit}"


def _mediapipe() -> MediaPipeLandmarker | None:
    global _MP
    if _MP is None:
        try:
            _MP = MediaPipeLandmarker()
        except Exception:
            _MP = False  # type: ignore[assignment]
    return _MP or None


def process_video(item: catalog.VideoItem, frames_per_video: int = 32) -> dict:
    """Process one video. Returns {'rows': [...], 'fails': [...], 'skipped': bool}."""
    cdir, pdir = catalog.crop_dir(item), catalog.prior_dir(item)
    meta_path = os.path.join(pdir, "meta.json")
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        return {"rows": meta["rows"], "fails": meta["fails"], "skipped": True}
    os.makedirs(cdir, exist_ok=True)
    os.makedirs(pdir, exist_ok=True)
    t0 = time.time()
    now = time.strftime("%Y-%m-%dT%H:%M:%S")
    rows, fails = [], []
    n, n_meta, W, H = count_frames(item.path)
    base_fail = dict(dataset=item.dataset, video_id=item.video_id, method=item.method, label=item.label, tool_ver=_TOOL_VER, time=now)
    if n == 0:
        fails.append({**base_fail, "frame_idx": -1, "stage": "decode", "reason": "unreadable", "value": n_meta, "fallback": "drop"})
        _write_meta(meta_path, rows, fails, n, n_meta, W, H, t0)
        return {"rows": rows, "fails": fails, "skipped": False}
    if n != n_meta:
        fails.append({**base_fail, "frame_idx": -1, "stage": "decode", "reason": "n_decoded!=n_meta", "value": f"{n}!={n_meta}", "fallback": "use_n_decoded"})
    idx = select_indices(n, frames_per_video)
    K = len(idx)
    lm81 = np.full((K, 81, 2), np.nan, np.float32)
    lm81_t = np.full((K, 81, 2), np.nan, np.float32)
    lm68 = np.full((K, 68, 2), np.nan, np.float32)
    lm68_t = np.full((K, 68, 2), np.nan, np.float32)
    Ms = np.full((K, 2, 3), np.nan, np.float64)
    boxes = np.full((K, 4), -1, np.int32)  # original-frame detection box (l, t, r, b)
    sdf = np.full((K, CROP, CROP), np.nan, np.float16)
    pos = {int(f): k for k, f in enumerate(idx)}
    got = 0
    for fi, bgr in iter_frames(item.path, idx):
        k = pos[fi]
        got += 1
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        det = _LM.detect_and_predict(rgb, largest=True)
        if det is None:
            fails.append({**base_fail, "frame_idx": fi, "stage": "detect", "reason": "no_face", "value": "", "fallback": "drop"})
            continue
        M = estimate_align_matrix(det.lm81, CROP, 1.3)
        if not np.all(np.isfinite(M)):
            fails.append({**base_fail, "frame_idx": fi, "stage": "landmark", "reason": "degenerate_transform", "value": "", "fallback": "drop"})
            continue
        crop = warp(rgb, M, CROP)
        Ms[k] = M
        boxes[k] = (det.box.left(), det.box.top(), det.box.right(), det.box.bottom())
        lm81_t[k] = transform_points(det.lm81, M)
        lm68_t[k] = transform_points(det.lm68, M)
        det2 = _LM.detect_and_predict(crop, largest=False)  # DeepfakeBench takes the first face on the crop
        fail_stage = "none"
        if det2 is not None:
            lm81[k], lm68[k] = det2.lm81, det2.lm68
        else:
            fail_stage = "redetect"
            fails.append({**base_fail, "frame_idx": fi, "stage": "redetect", "reason": "no_face_in_crop", "value": "", "fallback": "LM1-T"})
        # fallback ladder LM1 -> LM1-T -> LM2 -> B-T with hull-area QC
        chosen, pts, hf = "B-T", None, float("nan")
        cands = []
        if det2 is not None:
            cands.append(("LM1", lm81[k]))
        cands.append(("LM1-T", lm81_t[k]))
        for name, p in cands:
            h = hull_fraction(p, CROP)
            if HULL_MIN <= h <= HULL_MAX:
                chosen, pts, hf = name, p, h
                break
            fails.append({**base_fail, "frame_idx": fi, "stage": "qc", "reason": f"hull_frac_out:{name}", "value": round(h, 4), "fallback": "next"})
            if fail_stage == "none":
                fail_stage = "qc"
        if pts is None:
            mp = _mediapipe()
            p2 = mp.predict(crop) if mp is not None else None
            if p2 is not None:
                h = hull_fraction(p2, CROP)
                if HULL_MIN <= h <= HULL_MAX:
                    chosen, pts, hf = "LM2", p2, h
                else:
                    fails.append({**base_fail, "frame_idx": fi, "stage": "qc", "reason": "hull_frac_out:LM2", "value": round(h, 4), "fallback": "B-T"})
            else:
                fails.append({**base_fail, "frame_idx": fi, "stage": "qc", "reason": "LM2_no_face", "value": "", "fallback": "B-T"})
        if pts is not None:
            sdf[k] = signed_distance(pts, CROP).astype(np.float16)
        crop_path = os.path.join(cdir, f"{fi:04d}.png")
        cv2.imwrite(crop_path, cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 3])
        s, rot = matrix_scale_rotation(M)
        rows.append(dict(
            dataset=item.dataset, split=item.split, method=item.method, video_id=item.video_id,
            target_id=item.target_id, source_id=item.source_id, label=item.label,
            frame_idx=fi, n_decoded=n, n_meta=n_meta, width=W, height=H,
            crop_path=crop_path, align_scale=round(s, 5), align_rot=round(rot, 3), hull_frac=round(hf, 4) if np.isfinite(hf) else "",
            lm_source=chosen, fail_stage=fail_stage, prior_path=os.path.join(pdir, "sdf.npy"), prior_row=k,
            mask_path="", tool_ver=_TOOL_VER,
        ))
    if got < K:
        fails.append({**base_fail, "frame_idx": -1, "stage": "decode", "reason": "eof", "value": f"{got}/{K}", "fallback": "partial"})
    np.save(os.path.join(pdir, "lm81.npy"), lm81)
    np.save(os.path.join(pdir, "lm81_t.npy"), lm81_t)
    np.save(os.path.join(pdir, "lm68.npy"), lm68)
    np.save(os.path.join(pdir, "lm68_t.npy"), lm68_t)
    np.save(os.path.join(pdir, "M.npy"), Ms)
    np.save(os.path.join(pdir, "bbox.npy"), boxes)
    np.save(os.path.join(pdir, "frame_idx.npy"), idx.astype(np.int32))
    np.save(os.path.join(pdir, "sdf.npy"), sdf)
    _write_meta(meta_path, rows, fails, n, n_meta, W, H, t0)
    return {"rows": rows, "fails": fails, "skipped": False}


def _write_meta(path, rows, fails, n, n_meta, W, H, t0):
    with open(path + ".tmp", "w") as f:
        json.dump({"rows": rows, "fails": fails, "n_decoded": n, "n_meta": n_meta, "width": W, "height": H,
                   "seconds": round(time.time() - t0, 2), "tool_ver": _TOOL_VER}, f)
    os.replace(path + ".tmp", path)


def smoke_subset(items: list[catalog.VideoItem], dataset: str, seed: int = 0) -> list[catalog.VideoItem]:
    """FF++: train 64 / val 16 videos per class (real + DF/F2F/FaceSwap/NT); CDF-v2 test: 64 videos, stratified."""
    rng = np.random.default_rng(seed)
    out: list[catalog.VideoItem] = []
    if dataset.startswith("FF"):
        quota = {"train": 64, "val": 16}
        for split, q in quota.items():
            for m in ("real",) + catalog.FF_TRAIN_METHODS:
                pool = sorted([i for i in items if i.split == split and i.method == m], key=lambda i: i.video_id)
                pick = rng.choice(len(pool), size=min(q, len(pool)), replace=False)
                out += [pool[j] for j in sorted(pick)]
    else:
        real = sorted([i for i in items if i.label == 0], key=lambda i: i.video_id)
        fake = sorted([i for i in items if i.label == 1], key=lambda i: i.video_id)
        n_real = round(64 * len(real) / len(items))
        out += [real[j] for j in sorted(rng.choice(len(real), n_real, replace=False))]
        out += [fake[j] for j in sorted(rng.choice(len(fake), 64 - n_real, replace=False))]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["FFc23", "FFc40", "FFraw", "CDFv2"])
    ap.add_argument("--subset", default="full", choices=["full", "smoke"])
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--methods", default="")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--frames", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--manifest-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "manifests"))
    args = ap.parse_args()

    kw = {}
    if args.set.startswith("FF"):
        kw = dict(splits=tuple(args.splits.split(",")), methods=args.methods.split(",") if args.methods else None)
    items = catalog.list_set(args.set, **kw)
    if args.subset == "smoke":
        items = smoke_subset(items, args.set)
    if args.limit:
        items = items[: args.limit]
    os.makedirs(args.manifest_dir, exist_ok=True)
    tag = args.set.lower() if args.subset == "full" else f"smoke_{args.set.lower()}"
    if args.set == "CDFv2" and args.subset == "full":
        tag = "cdfv2_test"
    man_path = os.path.join(args.manifest_dir, f"{tag}.csv")
    fail_path = os.path.join(args.manifest_dir, f"{tag}_fail_log.csv")
    commit = git_commit()
    print(f"[preprocess] set={args.set} subset={args.subset} videos={len(items)} workers={args.workers} commit={commit}", flush=True)
    t0 = time.time()
    n_rows = n_fail = n_skip = 0
    with open(man_path, "w", newline="") as fm, open(fail_path, "w", newline="") as ff:
        wm = csv.DictWriter(fm, fieldnames=MANIFEST_COLS)
        wf = csv.DictWriter(ff, fieldnames=FAIL_COLS)
        wm.writeheader()
        wf.writeheader()
        with Pool(args.workers, initializer=_init, initargs=(commit,)) as pool:
            for i, res in enumerate(pool.imap_unordered(process_video, items, chunksize=1), 1):
                for r in res["rows"]:
                    wm.writerow(r)
                for r in res["fails"]:
                    wf.writerow(r)
                n_rows += len(res["rows"])
                n_fail += len(res["fails"])
                n_skip += int(res["skipped"])
                if i % 20 == 0 or i == len(items):
                    el = time.time() - t0
                    print(f"  {i}/{len(items)} videos  frames={n_rows} fails={n_fail} skipped={n_skip}  {el/60:.1f} min  ({el/max(1,i-n_skip):.1f} s/video)", flush=True)
                    fm.flush(); ff.flush()
    print(f"[preprocess] done: {n_rows} frames -> {man_path}; {n_fail} fail entries -> {fail_path}; {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
