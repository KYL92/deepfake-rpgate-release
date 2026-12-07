#!/usr/bin/env python
"""P0-7c (06 §6.1 / §2.2, AS3′): on the FF++ **train** split, how much of each landmark region does the manipulation
mask cover, and where is the mask boundary in hull-distance units? Fixes the band relocation (o, d) without looking at
the test split, and writes the per-frame region labels y_k (coverage >= 0.5) that C19 uses.
Per video (DF, F2F, FaceSwap, NT; `--frames-per-video` of the 32 preprocessed frames): mask frame at the same index
warped into the crop with the stored alignment matrix M, binarised > 127; regions from the stored 81-point landmarks.
Outputs: results/p0/p07c_video_{split}.csv, p07c_hists_{split}.npz, p07c_tables_{split}.md, data/mask_region_labels_{split}.csv,
         and per video derived/priors/FFc23/{method}/{vid}/mask_labels.npz (frame_idx, y (n,K), cov, mask16) for C19
"""
import argparse, json, os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src.data.dataset import load_manifest, filter_manifest  # noqa: E402
from src.data.priors import region_partition, signed_distance, KINDS  # noqa: E402
from src.data import catalog  # noqa: E402
from src.data.decode import iter_frames  # noqa: E402
from src.p0.common import FOLDER  # noqa: E402
from src.p0.stats import boot_ci  # noqa: E402

REG = KINDS["BO"]
EDGES = np.arange(-96, 68, 4); NB = len(EDGES) - 1
METHODS = ["DF", "F2F", "FaceSwap", "NT"]


def _hist(v):
    b = np.digitize(v, EDGES) - 1; ok = (b >= 0) & (b < NB)
    return np.bincount(b[ok], minlength=NB).astype(np.float64)


THR = 127   # mask binarisation w > THR (127 legacy; 0 = nonzero support, see p0_mask_boundary.py)


def _video(args):
    rows, band, r, fpv = args
    row0 = rows[0]; m = row0["method"]; vid = row0["video_id"]
    pdir = os.path.dirname(row0["prior_path"]) if isinstance(row0["prior_path"], str) and row0["prior_path"] else None
    out = dict(method=m, video_id=vid, split=row0["split"])
    if pdir is None or not os.path.exists(os.path.join(pdir, "M.npy")):
        return out | {"status": "no_prior_dir"}, None, []
    path = os.path.join(catalog.ff_root(), "manipulated_sequences", FOLDER[m], "masks", "videos", f"{vid}.mp4")
    if not os.path.exists(path):
        return out | {"status": "mask_missing"}, None, []
    M = np.load(os.path.join(pdir, "M.npy")); fidx = np.load(os.path.join(pdir, "frame_idx.npy")); lm = np.load(os.path.join(pdir, "lm81.npy")); lmt = np.load(os.path.join(pdir, "lm81_t.npy"))
    src = {int(rr["frame_idx"]): str(rr["lm_source"]) for rr in rows}
    ks = [k for k in range(len(fidx)) if int(fidx[k]) in src and src[int(fidx[k])] in ("LM1", "LM1-T") and np.isfinite(M[k]).all()]
    ks = ks[::max(1, len(ks) // fpv)][:fpv]
    if not ks:
        return out | {"status": "no_landmarks"}, None, []
    cap = cv2.VideoCapture(path); mw, mh = int(cap.get(3)), int(cap.get(4)); cap.release()
    if mw != int(row0["width"]) or mh != int(row0["height"]):
        return out | {"status": "mask_geometry_mismatch", "mask_w": mw, "mask_h": mh}, None, []
    want = {int(fidx[k]): k for k in ks}
    cov = {k: [] for k in REG}; hist = np.zeros(NB); nE = 0; area = []; labels = []; n_used = 0
    L_idx, L_y, L_cov, L_m16 = [], [], [], []
    for fi, bgr in iter_frames(path, np.array(sorted(want))):
        k = want[fi]
        pts = lmt[k] if src[int(fidx[k])] == "LM1-T" else lm[k]
        if not np.isfinite(pts).all():
            continue
        w = cv2.warpAffine(bgr[..., 0], M[k].astype(np.float64), (256, 256), flags=cv2.INTER_LINEAR)
        mask = (w > THR).astype(np.uint8)
        if mask.sum() == 0:
            continue
        n_used += 1
        sdf = signed_distance(pts, 256); part = region_partition(pts, 256, band, r, sdf)
        area.append(mask.mean()); lab = {"method": m, "video_id": vid, "frame_idx": int(fi)}
        for name in REG:
            h = part[name] > 0
            c = float((h & (mask > 0)).sum() / max(h.sum(), 1)) if h.sum() >= 512 else np.nan
            cov[name].append(c); lab[f"cov_{name}"] = round(c, 4) if np.isfinite(c) else np.nan; lab[f"y_{name}"] = int(c >= 0.5) if np.isfinite(c) else -1
        labels.append(lab)
        L_idx.append(int(fi)); L_y.append([lab[f"y_{n}"] for n in REG]); L_cov.append([lab[f"cov_{n}"] for n in REG])
        L_m16.append(cv2.resize(mask.astype(np.float32), (16, 16), interpolation=cv2.INTER_AREA))
        ker = np.ones((7, 7), np.uint8); E = (cv2.dilate(mask, ker) > 0) & ~(cv2.erode(mask, ker) > 0)
        hist += _hist(sdf[E]); nE += int(E.sum())
    if n_used == 0:
        return out | {"status": "no_mask_pixels"}, None, []
    out.update(status="ok", n_used=n_used, mask_area=float(np.mean(area)), nE=nE)
    np.savez(os.path.join(pdir, "mask_labels.npz"), frame_idx=np.array(L_idx, np.int32), y=np.array(L_y, np.int8), cov=np.array(L_cov, np.float16),
             mask16=np.stack(L_m16).astype(np.float16), regions=np.array(REG, dtype="U8"), band_o=float(band["o"]), band_d=float(band["d"]), r=int(r), thr=int(THR))
    for name in REG:
        out[f"cov_{name}"] = float(np.nanmean(cov[name])) if np.isfinite(cov[name]).any() else np.nan
    c = np.cumsum(hist); mid = (EDGES[:-1] + EDGES[1:]) / 2
    out["bnd_s_median"] = float(mid[np.searchsorted(c, c[-1] / 2)]) if c[-1] > 0 else np.nan
    return out, hist, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train"); ap.add_argument("--frames-per-video", type=int, default=32); ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--band-o", type=float, default=-8.0); ap.add_argument("--band-d", type=float, default=16.0); ap.add_argument("--r", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--out", default="results/p0"); ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--thr", type=int, default=0); ap.add_argument("--tag", default="")
    a = ap.parse_args(); band = {"o": a.band_o, "d": a.band_d}
    global THR
    THR = a.thr
    df = filter_manifest(load_manifest("data/manifests/ffc23.csv"), split=a.split, methods=METHODS)
    groups = [g.to_dict("records") for _, g in df.groupby(["method", "video_id"])]
    if a.limit:
        groups = groups[:a.limit]
    t0 = time.time(); rows, hists, labels, skipped = [], [], [], []
    with Pool(a.workers) as pool:
        for i, (o, h, lab) in enumerate(pool.imap_unordered(_video, [(g, band, a.r, a.frames_per_video) for g in groups], chunksize=2), 1):
            if o["status"] == "ok":
                rows.append(o); hists.append(h); labels += lab
            else:
                skipped.append(o)
            if i % 200 == 0 or i == len(groups):
                print(f"  {i}/{len(groups)} ok {len(rows)} skipped {len(skipped)} {(time.time() - t0) / 60:.1f} min", flush=True)
    os.makedirs(a.out, exist_ok=True); os.makedirs("data", exist_ok=True)
    v = pd.DataFrame(rows); v.to_csv(os.path.join(a.out, f"p07c_video_{a.split}{a.tag}.csv"), index=False)
    H = np.stack(hists) if hists else np.zeros((0, NB)); np.savez(os.path.join(a.out, f"p07c_hists_{a.split}{a.tag}.npz"), edges=EDGES, method=np.array(list(v.method), dtype="U10"), hist=H)
    pd.DataFrame(labels).to_csv(f"data/mask_region_labels_{a.split}.csv", index=False)
    pd.DataFrame(skipped).to_csv(os.path.join(a.out, f"p07c_skipped_{a.split}{a.tag}.csv"), index=False)
    md = [f"# P0-7c Masks vs. landmark regions ({a.split} split, {a.frames_per_video} frames per video, provisional band o={a.band_o:.0f} d={a.band_d:.0f}, mask binarized at > {a.thr})\n",
          f"Videos: {v.groupby('method').size().to_dict()}; skipped: {pd.Series([s['status'] for s in skipped]).value_counts().to_dict() if skipped else {}}\n",
          "## A. Mask coverage per region |H_k ∩ M| / |H_k| (median over videos [bootstrap 95% CI]); a region with ≥ 0.5 counts as 'manipulated'\n",
          "| Manipulation | " + " | ".join(REG) + " | Mask area | Median mask-boundary s |\n|---|" + "---|" * (len(REG) + 2)]
    for m in METHODS:
        g = v[v.method == m]
        if len(g) == 0:
            continue
        cells = [f"{np.nanmedian(g[f'cov_{k}']):.2f} [{boot_ci(g[f'cov_{k}'].values, np.median, a.n_boot)[0]:.2f}, {boot_ci(g[f'cov_{k}'].values, np.median, a.n_boot)[1]:.2f}]" for k in REG]
        md.append(f"| {m} | " + " | ".join(cells) + f" | {g.mask_area.mean():.3f} | {np.median(g.bnd_s_median):.0f} |")
    # band rule (06 §2.2): o = median over methods of per-method median boundary s; d = smallest with 4-method mean recall >= 0.70
    md.append("\n## B. Band relocation rule (06 §2.2)\n")
    per_m_med = {m: float(np.median(v[v.method == m].bnd_s_median)) for m in METHODS if (v.method == m).any()}
    o = float(np.median(list(per_m_med.values()))); o4 = 4 * round(o / 4)
    md.append(f"- Median mask-boundary s per manipulation: {per_m_med} → o = {o:.1f} (4-px grid: {o4:.0f})")
    mid = (EDGES[:-1] + EDGES[1:]) / 2; res = {}
    for d in (8, 12, 16, 24):
        recs = []
        for m in METHODS:
            sel = (v.method == m).values
            if sel.sum() == 0:
                continue
            Hm = H[sel]; inb = np.abs(mid - o4) <= d
            recs.append(float((Hm[:, inb].sum(1) / np.maximum(Hm.sum(1), 1)).mean()))
        res[d] = recs; md.append(f"- d = {d}: recall per manipulation {[round(x, 2) for x in recs]}, mean {np.mean(recs):.3f}")
    d_sel = next((d for d in (8, 12, 16, 24) if np.mean(res[d]) >= 0.70), 24)
    md.append(f"\n**Final values [rule applied]: o = {o4:.0f}, d = {d_sel}** (s ∈ [{o4 - d_sel:.0f}, {o4 + d_sel:.0f}])")
    md.append("\nSensitivity without DF: " + json.dumps({d: round(float(np.mean([x for m, x in zip([m for m in METHODS if (v.method == m).any()], res[d]) if m != 'DF'])), 3) for d in res}))
    json.dump({"o": o4, "d": d_sel, "per_method_median_s": per_m_med, "recall": res}, open(os.path.join(a.out, f"p07c_band_rule_{a.split}{a.tag}.json"), "w"), indent=1)
    open(os.path.join(a.out, f"p07c_tables_{a.split}{a.tag}.md"), "w").write("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
