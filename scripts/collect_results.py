#!/usr/bin/env python
"""Collect Tier 1 results into results/summary/ (CSV + tier1_summary.md with plain-language column notes):
  per-run table (A_val metrics from results/metrics.csv, 19-point test-AUC mean from oracle_test_log.csv, val trajectory,
  GPU-h, module weight norms), condition x eval-set means over seeds, LOMO table, budget, and — when present — the region
  analyses of scripts/eval_regions.py (knockout / occlusion / prior-swap ΔAUC from results/metrics_regions.csv, Grad-CAM
  concentration ratios from runs/*/cam/). C1 = the R0 runs R0_C01_FFc23_s{0,1,2}.
Usage: python scripts/collect_results.py [--out results/summary]
"""
import argparse, glob, json, os
import numpy as np, pandas as pd

SETS = ["FFc23-test", "FSh-test", "CDFv2-test"]
METHODS = ["DF", "F2F", "FaceSwap", "NT"]
REGIONS = ["band", "eyes", "nose", "mouth", "skin"]
PLANNED = 54
C1_RUNS = {f"R0_C01_FFc23_s{s}" for s in range(3)}


def finished(run_id: str) -> bool:
    d = f"runs/{run_id}"
    # perf.json is written at the end of training and ckpt_last.pth is removed then; ckpt_best.pth is not required, so the
    # summary can be rebuilt from a copy without checkpoints (the lab release)
    return os.path.exists(f"{d}/perf.json") and not os.path.exists(f"{d}/ckpt_last.pth")


def md(df: pd.DataFrame, nd: int = 3) -> str:
    if len(df) == 0:
        return "_(none)_\n"
    f = df.copy()
    for c in f.columns:
        if f[c].dtype.kind == "f":
            f[c] = f[c].map(lambda v: "" if pd.isna(v) else f"{v:.{nd}f}")
    lines = ["| " + " | ".join(map(str, f.columns)) + " |", "|" + "---|" * len(f.columns)]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in f.values]
    return "\n".join(lines) + "\n"


def tier_runs(m: pd.DataFrame) -> pd.DataFrame:
    keep = (m.stage.isin(["S1", "S5"]) | m.run_id.isin(C1_RUNS)) & ~m.run_id.str.endswith("_dup")
    m = m[keep & m.run_id.map(finished)].copy()
    m.loc[m.run_id.isin(C1_RUNS), "stage"] = "S1"
    m["holdout"] = m["holdout"].fillna("").astype(str)
    return m


def oracle_summary(run_id: str) -> pd.DataFrame:
    p = f"runs/{run_id}/oracle_test_log.csv"
    if not os.path.exists(p):
        return pd.DataFrame()
    o = pd.read_csv(p)
    if "method" in o.columns:
        o = o[o.method == "all"]
    g = o.groupby("eval_set")["frame_auc"]
    return pd.DataFrame({"run_id": run_id, "eval_set": g.size().index, "n_points": g.size().values, "mean19": g.mean().values, "max19": g.max().values,
                         "last5": o.sort_values("point").groupby("eval_set")["frame_auc"].apply(lambda s: s.tail(5).mean()).reindex(g.size().index).values})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results/summary"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    m = pd.read_csv("results/metrics.csv")
    m = m[(m.perturb == "none") & (m.prior_mode == "na") & (m.subset == "all") & (m.ckpt_select == "val")]
    m = tier_runs(m).drop_duplicates(["run_id", "eval_set", "level"], keep="last")
    runs = sorted(m.run_id.unique())
    # --- per-run table --------------------------------------------------------------------------------------------
    fr = m[m.level == "frame"].pivot_table(index=["run_id", "stage", "condition", "holdout", "seed"], columns="eval_set", values="auc").reset_index()
    vi = m[m.level == "video"].pivot_table(index="run_id", columns="eval_set", values="auc").add_prefix("video:").reset_index()
    per_run = fr.merge(vi, on="run_id", how="left")
    perf = {r: json.load(open(f"runs/{r}/perf.json")) for r in runs}
    per_run["gpu_h"] = per_run.run_id.map(lambda r: perf[r].get("gpu_h"))
    per_run["best_point"] = per_run.run_id.map(lambda r: perf[r].get("best_point"))
    per_run["w_phi_k"] = per_run.run_id.map(lambda r: (perf[r].get("module_norms") or {}).get("phi_k"))
    per_run["w_tail"] = per_run.run_id.map(lambda r: (perf[r].get("module_norms") or {}).get("tail"))
    per_run["gate_G"] = per_run.run_id.map(lambda r: perf[r].get("gate_mean_last"))
    orc = pd.concat([oracle_summary(r) for r in runs], ignore_index=True) if runs else pd.DataFrame()
    if len(orc):
        o19 = orc.pivot_table(index="run_id", columns="eval_set", values="mean19").add_prefix("mean19:").reset_index()
        per_run = per_run.merge(o19, on="run_id", how="left")
    vl = []
    for r in runs:
        p = f"runs/{r}/val_log.csv"
        if os.path.exists(p):
            v = pd.read_csv(p); vl.append({"run_id": r, "val_best": v.val_frame_auc.max(), "val_mean19": v.val_frame_auc.mean(), "n_points": len(v)})
    if vl:
        per_run = per_run.merge(pd.DataFrame(vl), on="run_id", how="left")
    per_run.to_csv(f"{a.out}/per_run.csv", index=False)
    # --- condition means (S1) and LOMO (S5) -----------------------------------------------------------------------
    s1 = per_run[per_run.stage == "S1"]
    cols = [c for c in SETS + [f"FFc23-test:{x}" for x in METHODS] + [f"mean19:{s}" for s in SETS] if c in s1.columns]
    cond = s1.groupby("condition")[cols].agg(["mean", "std", "count"])
    cond.columns = [f"{c}|{s}" for c, s in cond.columns]
    cond = cond.reset_index(); cond.to_csv(f"{a.out}/condition_means.csv", index=False)
    s5 = per_run[per_run.stage == "S5"].copy()
    if len(s5):
        s5["holdout_auc"] = [r.get(f"FFc23-test:{h}", np.nan) for h, (_, r) in zip(s5.holdout, s5.iterrows())]
        lomo = s5.groupby(["condition", "holdout"])[["holdout_auc", "CDFv2-test", "FSh-test"]].agg(["mean", "std", "count"])
        lomo.columns = [f"{c}|{s}" for c, s in lomo.columns]; lomo = lomo.reset_index(); lomo.to_csv(f"{a.out}/lomo.csv", index=False)
    else:
        lomo = pd.DataFrame()
    # --- region analyses ---------------------------------------------------------------------------------------------
    reg_tables = {}
    if os.path.exists("results/metrics_regions.csv"):
        r = pd.read_csv("results/metrics_regions.csv")
        r = r[(r.subset == "all") & (r.level == "frame")].drop_duplicates(["run_id", "eval_set", "perturb", "prior_mode"], keep="last")
        r = r[r.run_id.map(finished)].copy(); r["holdout"] = r["holdout"].fillna("").astype(str)
        base = r[(r.perturb == "none") & (r.prior_mode == "na")].set_index(["run_id", "eval_set"])["auc"]
        r["auc0"] = [base.get((i, e), np.nan) for i, e in zip(r.run_id, r.eval_set)]
        r["delta"] = r.auc - r.auc0
        r["kind"] = np.where(r.prior_mode != "na", "swap:" + r.prior_mode.astype(str), r.perturb)
        r = r[r.kind != "none"]
        r.to_csv(f"{a.out}/region_deltas_per_run.csv", index=False)
        agg = r.groupby(["condition", "holdout", "kind", "eval_set"])["delta"].agg(["mean", "std", "count"]).reset_index()
        agg.to_csv(f"{a.out}/region_deltas.csv", index=False)
        for kind_prefix, name in (("ko:", "knockout"), ("occ-blur:", "occlusion_blur"), ("occ-mean:", "occlusion_mean"), ("swap:", "swap")):
            sub = agg[agg.kind.str.startswith(kind_prefix) & (agg.holdout == "")]
            if len(sub):
                sub = sub.assign(col=sub.kind.str.replace(kind_prefix, "", regex=False))
                reg_tables[name] = sub.pivot_table(index=["condition", "eval_set"], columns="col", values="mean").reset_index()
    cam_rows = []
    for p in glob.glob("runs/*/cam/*__cam.csv.gz"):
        run_id = p.split("/")[1]
        if not finished(run_id):
            continue
        c = pd.read_csv(p); es = os.path.basename(p).split("__")[0]
        cfg_cond = run_id.split("_")[1]
        taps = [t for t in ("rgb8", "fused") if f"mass_{t}_face" in c.columns]
        fk = c[c.label == 1]
        for t in taps:
            for k in REGIONS + ["face"]:
                fk[f"conc_{t}_{k}"] = fk[f"mass_{t}_{k}"] / fk[f"area_{k}"].clip(lower=1e-6)
            fk[f"conc_{t}_mask"] = fk[f"mass_{t}_mask"] / fk["area_mask"].clip(lower=1e-6)
            v = fk.groupby(["method", "vkey"])[[f"conc_{t}_{k}" for k in REGIONS + ["face", "mask"]]].mean().groupby("method").mean()
            for meth, row in v.iterrows():
                cam_rows.append({"run_id": run_id, "condition": cfg_cond, "eval_set": es, "tap": t, "method": meth, **{k.replace(f"conc_{t}_", ""): float(x) for k, x in row.items()}})
    cam = pd.DataFrame(cam_rows)
    if len(cam):
        cam.to_csv(f"{a.out}/cam_per_run.csv", index=False)
        cam_mean = cam.groupby(["condition", "tap", "eval_set", "method"])[REGIONS + ["face", "mask"]].mean().reset_index()
        cam_mean.to_csv(f"{a.out}/cam_concentration.csv", index=False)
    # --- budget ------------------------------------------------------------------------------------------------------
    bud = pd.DataFrame([{"run_id": r, "stage": per_run.set_index("run_id").loc[r, "stage"], "condition": perf[r].get("condition"), "gpu_h": perf[r].get("gpu_h"),
                         "img_s": perf[r].get("v_train"), "mem_gib": perf[r].get("max_mem_reserved_gib"), "oom": perf[r].get("oom"), "resumes": perf[r].get("resumes")} for r in runs])
    bud.to_csv(f"{a.out}/budget_runs.csv", index=False)
    # --- markdown ----------------------------------------------------------------------------------------------------
    n_done = len(runs); gpu_total = bud.gpu_h.sum() if len(bud) else 0.0
    L = [f"# Tier 1 Results ({pd.Timestamp.now():%Y-%m-%d %H:%M})\n",
         f"Finished runs: {n_done} of {PLANNED} planned (the three C1 runs reuse R0); total {gpu_total:.1f} GPU-h.\n",
         "## Terms\n",
         "| Abbreviation | Meaning |\n|---|---|",
         "| A_val | Test AUC at the checkpoint with the highest validation frame AUC (pre-registered primary metric) |",
         "| mean19 | Mean test frame AUC over the 19 evaluation points (trajectory summary independent of checkpoint selection; secondary metric; 05 §6) |",
         "| frame / video AUC | Area under the ROC curve from frame scores / from per-video mean frame scores |",
         "| FFc23-test | FaceForensics++ c23 test set (real + DF, F2F, FaceSwap, NT); FFc23-test:X = real vs. manipulation X only |",
         "| FSh-test | FaceShifter test set (a manipulation not used for training) | ",
         "| CDFv2-test | Celeb-DF v2 test set (cross-dataset) |",
         "| LOMO | Leave-one-manipulation-out: one manipulation is held out of training and used for evaluation |",
         "| Region knockout | AUC change when the gate of region k is set to 0 at test time (ΔAUC = knockout − default) |",
         "| Region occlusion | AUC change when region k is erased from the RGB input by blurring (blur) or the mean color (mean) |",
         "| Prior swap | AUC change when the region prior is replaced by that of another frame (B-R) or by a uniform prior (B-U) |",
         "| CAM concentration | Fraction of Grad-CAM mass inside region k ÷ area fraction of region k (1 = no preference) |",
         "| w_phi_k, w_tail | Mean |weight| of the per-region HF projection φ_k and of the HF tail convolution (0 = dead HF path; 08 fault check) |\n",
         "## 1. A_val frame AUC by condition (mean ± standard deviation over seeds, n = number of seeds)\n"]
    show = cond[["condition"] + [c for c in cond.columns if c.endswith("|mean") or c.endswith("|std") or c.endswith("|count")]]
    L.append(md(show))
    L.append("\n## 2. Per run\n"); L.append(md(per_run.drop(columns=[c for c in per_run.columns if c.startswith("video:")], errors="ignore")))
    if len(lomo):
        L.append("\n## 3. LOMO (AUC on the held-out manipulation = FFc23-test:hold-out)\n"); L.append(md(lomo))
    for name, t in reg_tables.items():
        L.append(f"\n## Region analysis: {name} (ΔAUC = intervention − default, mean over seeds; negative = removing the region lowers performance)\n"); L.append(md(t))
    if len(cam):
        L.append("\n## CAM concentration (fake frames; mean over videos → manipulations → seeds)\n"); L.append(md(cam_mean, 2))
    L.append("\n## Budget\n"); L.append(md(bud, 2))
    open(f"{a.out}/tier1_summary.md", "w").write("\n".join(L))
    print(f"[collect] {n_done} runs -> {a.out}/tier1_summary.md"); print(md(show))


if __name__ == "__main__":
    main()
