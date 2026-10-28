#!/usr/bin/env python
"""Data QA (protocol 1.2 / QC table): contact sheets per (set, method, label), MD5 + pHash cross-split duplicates,
geometry distributions, per-stage failure rates by class with Wilson 95% CI. Writes qa/<tag>/... and qa/<tag>/report.md.

Usage: python scripts/qa_data.py --manifests data/manifests/smoke_ffc23.csv data/manifests/smoke_cdfv2.csv --tag smoke
"""
import argparse, hashlib, os, sys
import cv2, numpy as np, pandas as pd
from multiprocessing import Pool


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def phash(gray: np.ndarray, hash_size=8, highfreq=4) -> int:
    s = hash_size * highfreq
    img = cv2.resize(gray, (s, s), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(img)[:hash_size, :hash_size]
    med = np.median(d[1:].flatten()) if False else np.median(d)
    bits = (d > med).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hashes(path: str):
    with open(path, "rb") as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return md5, phash(g)


def contact_sheet(paths, out, cols=8, rows=6, size=128):
    canvas = np.zeros((rows * size, cols * size, 3), np.uint8)
    for k, p in enumerate(paths[: cols * rows]):
        im = cv2.imread(p)
        if im is None:
            continue
        im = cv2.resize(im, (size, size))
        r, c = divmod(k, cols)
        canvas[r * size:(r + 1) * size, c * size:(c + 1) * size] = im
    cv2.imwrite(out, canvas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", nargs="+", required=True)
    ap.add_argument("--tag", default="smoke")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--ham", type=int, default=4)
    a = ap.parse_args()
    out = os.path.join("qa", a.tag)
    os.makedirs(os.path.join(out, "sheets"), exist_ok=True)
    df = pd.concat([pd.read_csv(m, dtype={"video_id": str, "target_id": str, "source_id": str}, keep_default_na=False) for m in a.manifests], ignore_index=True)
    fails = pd.concat([pd.read_csv(m.replace(".csv", "_fail_log.csv"), dtype={"video_id": str}, keep_default_na=False) for m in a.manifests if os.path.exists(m.replace(".csv", "_fail_log.csv"))], ignore_index=True)
    rep = [f"# Data QA report — {a.tag}", "", f"frames {len(df)}, videos {df.groupby(['dataset','method','video_id']).ngroups}", ""]

    # 1) contact sheets
    rng = np.random.default_rng(0)
    rep += ["## Contact sheets (48 random crops, seed 0)", ""]
    for (ds, sp, m, lab), g in df.groupby(["dataset", "split", "method", "label"]):
        pick = g.crop_path.values[rng.choice(len(g), min(48, len(g)), replace=False)]
        fn = f"{ds}_{sp}_{m}_label{lab}.jpg"
        contact_sheet(list(pick), os.path.join(out, "sheets", fn))
        rep.append(f"- `{fn}`: {len(g)} frames, {g.video_id.nunique()} videos")
    rep.append("")

    # 2) duplicates across train vs val/test/CDF
    rep += ["## Frame duplicates (MD5 exact, pHash Hamming <= %d)" % a.ham, ""]
    with Pool(a.workers) as pool:
        hs = pool.map(hashes, df.crop_path.tolist(), chunksize=64)
    df["md5"] = [h[0] for h in hs]
    df["phash"] = [h[1] for h in hs]
    train = df[(df.dataset.str.startswith("FF")) & (df.split == "train")]
    other = df[~df.index.isin(train.index)]
    md5_dup = len(set(train.md5) & set(other.md5))
    # pHash: exact bucket + hamming via brute force on uint64 (sizes are modest)
    t = np.array(train.phash.values, dtype=np.uint64); o = np.array(other.phash.values, dtype=np.uint64)
    near = 0
    for i in range(0, len(o), 512):
        x = np.bitwise_xor(o[i:i + 512, None], t[None, :])
        # popcount via byte table
        pc = np.zeros(x.shape, dtype=np.uint8)
        for s in range(0, 64, 8):
            pc += np.unpackbits(((x >> np.uint64(s)) & np.uint64(255)).astype(np.uint8)[..., None], axis=-1).sum(-1).astype(np.uint8)
        near += int((pc <= a.ham).any(1).sum())
    rep += [f"- train frames {len(train)} vs other {len(other)}: MD5 duplicates = **{md5_dup}**, pHash near-duplicates (other frames with a train match) = **{near}**", ""]
    within_train_md5 = int(train.md5.duplicated().sum())
    rep += [f"- within-train exact duplicates (informational): {within_train_md5}", ""]

    # 3) geometry
    rep += ["## Crop geometry", "", "| dataset | split | n | hull_frac med [q05,q95] | out of 20–80% | align_scale med [q05,q95] | rot deg q05,q95 |", "|---|---|---|---|---|---|---|"]
    for (ds, sp), g in df.groupby(["dataset", "split"]):
        hf = pd.to_numeric(g.hull_frac, errors="coerce")
        outp = float(((hf < 0.2) | (hf > 0.8)).mean())
        rep.append(f"| {ds} | {sp} | {len(g)} | {hf.median():.3f} [{hf.quantile(.05):.3f},{hf.quantile(.95):.3f}] | {outp:.2%} | {g.align_scale.median():.3f} [{g.align_scale.quantile(.05):.3f},{g.align_scale.quantile(.95):.3f}] | {g.align_rot.quantile(.05):.1f},{g.align_rot.quantile(.95):.1f} |")
    rep.append("")

    # 4) failure rates by class with Wilson CI (frames expected = 32/video)
    rep += ["## Landmark / detection failure by class (Wilson 95% CI)", "", "| dataset | label | expected frames | detect-fail | redetect-fail | qc-fail | non-LM1 rate [CI] |", "|---|---|---|---|---|---|---|"]
    diffs = []
    for ds, g in df.groupby("dataset"):
        rates = {}
        for lab, gg in g.groupby("label"):
            nvid = gg.groupby(["method", "video_id"]).ngroups
            exp = int(gg.groupby(["method", "video_id"]).n_decoded.first().clip(upper=32).sum())
            f = fails[(fails.dataset == ds) & (fails.label == lab)]
            det = int((f.stage == "detect").sum()); red = int((f.stage == "redetect").sum()); qc = int((f.stage == "qc").sum())
            k = int((gg.lm_source != "LM1").sum()) + det
            lo, hi = wilson(k, exp)
            rates[lab] = k / max(exp, 1)
            rep.append(f"| {ds} | {lab} | {exp} ({nvid} videos) | {det} | {red} | {qc} | {k/max(exp,1):.4f} [{lo:.4f},{hi:.4f}] |")
        if 0 in rates and 1 in rates:
            diffs.append((ds, abs(rates[0] - rates[1]) * 100))
    rep.append("")
    for ds, dpt in diffs:
        rep.append(f"- {ds}: real/fake failure-rate difference = {dpt:.2f} pt (AS4 threshold 2 pt) -> {'OK' if dpt <= 2 else 'VIOLATION'}")
    rep.append("")
    # 5) fail log summary
    if len(fails):
        rep += ["## Fail log summary", "", fails.groupby(["dataset", "stage", "reason"]).size().to_string(), ""]
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write("\n".join(rep))
    df[["dataset", "split", "method", "video_id", "frame_idx", "md5", "phash"]].to_csv(os.path.join(out, "hashes.csv"), index=False)
    print("\n".join(rep))


if __name__ == "__main__":
    main()
