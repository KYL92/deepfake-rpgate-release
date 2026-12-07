#!/usr/bin/env python
"""Journal analysis (14 §3): per-run AUCs for both backbones from the saved score files, condition means, the selection
protocol comparison (validation / oracle / trajectory mean, from oracle_test_log.csv), and the bootstrap families of the
journal paper via scripts/stats_tier1.py. Missing runs are skipped, so it can be re-run as E3/E7 finish.
Usage: python scripts/journal_analysis.py [--stats] [--n-boot 2000]
Outputs: results/summary/journal_{per_run,condition_means,protocol}.csv, stats_journal_*.csv (with --stats), journal_tables.md
"""
import argparse, glob, os, re, subprocess, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

SUM = "results/summary"
B4 = ["C01", "C01A", "C05", "C02", "C13", "C17", "C13L", "C14", "C16", "C23", "C13IB", "C19"]
XC = ["C01X", "C01AX", "C02X", "C13X", "C16X", "C23X"]
R50 = ["C01R50", "C01AR50", "C13R50", "C23R50"]          # E8 backbone panel: ResNet-50
CNX = ["C01CNX", "C01ACNX", "C13CNX", "C23CNX"]          # E8 backbone panel: ConvNeXt-T
PANEL = {"EfficientNet-B4": B4, "Xception": XC, "ResNet-50": R50, "ConvNeXt-T": CNX}
SFX = {"Xception": "X", "ResNet-50": "R50", "ConvNeXt-T": "CNX"}
ALL = B4 + XC + R50 + CNX


def backbone_of(cond: str) -> str:
    return next(bb for bb, cs in PANEL.items() if cond in cs)


def base_cond(cond: str) -> str:
    bb = backbone_of(cond)
    return cond.removesuffix(SFX[bb]) if bb in SFX else cond
SETS = ["FFc23-test", "FSh-test", "CDFv2-test", "FFc40-test", "FShc40-test"]
PERTURBS = ["none", "jpeg-q50", "jpeg-q30", "blur-s1", "blur-s2", "noise-s5", "noise-s10", "down-0.5"]


def run_glob(cond: str) -> str:
    if cond == "C01":
        return "R0_C01_FFc23_s[0-2]"
    if cond == "C01AX" or cond in R50 + CNX:
        return f"E8_{cond}_FFc23_s[0-2]"
    if cond in XC:
        return f"E3_{cond}_FFc23_s[0-2]"
    return f"S1_{cond}_FFc23_s[0-2]"


def finished(run_dir: str) -> bool:
    return os.path.exists(f"{run_dir}/perf.json") and not os.path.exists(f"{run_dir}/ckpt_last.pth")


def runs_of(cond: str) -> list[str]:
    return sorted(p for p in glob.glob(f"runs/{run_glob(cond)}") if finished(p))


def per_run() -> pd.DataFrame:
    rows = []
    for cond in ALL:
        for rd in runs_of(cond):
            rid = os.path.basename(rd); seed = int(rid[-1])
            for f in sorted(glob.glob(f"{rd}/scores/*__*__na.csv.gz")):
                es, pert, _ = os.path.basename(f)[:-7].split("__")
                if es not in SETS or pert not in PERTURBS:
                    continue
                s = pd.read_csv(f, usecols=["vkey", "label", "p_fake"])
                v = s.groupby("vkey").agg(label=("label", "first"), p_fake=("p_fake", "mean"))
                rows.append(dict(run_id=rid, backbone=backbone_of(cond), condition=base_cond(cond),
                                 cond_code=cond, seed=seed, eval_set=es, perturb=pert,
                                 frame_auc=roc_auc_score(s.label, s.p_fake), video_auc=roc_auc_score(v.label, v.p_fake)))
    df = pd.DataFrame(rows)
    # the public release ships clean-test scores only; per-run AUCs of evaluations without a score file (the degraded
    # test sets) are carried over from the previous summary instead of being dropped
    prev = f"{SUM}/journal_per_run.csv"
    if os.path.exists(prev):
        old = pd.read_csv(prev)
        key = ["run_id", "eval_set", "perturb"]
        have = set(map(tuple, df[key].values)) if len(df) else set()
        keep = old[[tuple(k) not in have for k in old[key].values]]
        if len(keep):
            print(f"per_run: {len(keep)} rows without score files carried over from {prev}")
            df = pd.concat([df, keep[df.columns if len(df) else old.columns]], ignore_index=True)
            order = {c: i for i, c in enumerate(ALL)}   # same row order as when every score file is present
            df = df.sort_values(["run_id", "eval_set", "perturb"]).sort_values("cond_code", key=lambda c: c.map(order), kind="stable")
            df = df.reset_index(drop=True)
    return df


def protocol() -> pd.DataFrame:
    """Validation-selected vs oracle (best of 19 test AUCs) vs trajectory mean (mean of the 19), frame AUC."""
    rows = []
    for cond in ALL:
        for rd in runs_of(cond):
            f = f"{rd}/oracle_test_log.csv"
            if not os.path.exists(f):
                continue
            d = pd.read_csv(f)
            if "method" in d:
                d = d[d.method == "all"]
            for es, g in d.groupby("eval_set"):
                rows.append(dict(run_id=os.path.basename(rd), cond_code=cond, eval_set=es, n_points=g.point.nunique(),
                                 oracle=g.frame_auc.max(), traj_mean=g.frame_auc.mean()))
    return pd.DataFrame(rows)


def stats(n_boot: int):
    py = sys.executable
    def call(tag, pairs, sets, levels=("frame", "video")):
        cmd = [py, "scripts/stats_tier1.py", "--tag", tag, "--n-boot", str(n_boot), "--sets", *sets, "--level", *levels]
        for name, a, b in pairs:
            cmd += ["--pair", f"{name}={run_glob(a)}:{run_glob(b)}"]
        print("[stats]", tag, flush=True)
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    prim = [("P1", "C13", "C01"), ("P2", "C13", "C14"), ("P3", "C13", "C16"), ("P4", "C13", "C23")]
    if len(runs_of("C13X")) == 3:
        xs = [(n + "X", a + "X", b + "X") for n, a, b in prim if b != "C14"]
        call("journal_xception", xs, ["CDFv2-test", "FSh-test", "FFc23-test", "FFc40-test", "FShc40-test"])
    if len(runs_of("C01AX")) == 3:
        call("journal_aux_xception", [("A1X", "C01AX", "C01X"), ("A2X", "C13X", "C01AX"), ("A3X", "C23X", "C01AX")],
             ["CDFv2-test", "FSh-test", "FFc23-test", "FFc40-test", "FShc40-test"])
    for bb, sfx in (("ResNet-50", "R50"), ("ConvNeXt-T", "CNX")):   # E8 panel family per backbone: P1, P4, A1, A2
        if all(len(runs_of(c + sfx)) == 3 for c in ("C01", "C01A", "C13", "C23")):
            call(f"journal_{sfx.lower()}", [(f"P1{sfx}", f"C13{sfx}", f"C01{sfx}"), (f"P4{sfx}", f"C13{sfx}", f"C23{sfx}"),
                                            (f"A1{sfx}", f"C01A{sfx}", f"C01{sfx}"), (f"A2{sfx}", f"C13{sfx}", f"C01A{sfx}")],
                 ["CDFv2-test", "FSh-test", "FFc23-test", "FFc40-test", "FShc40-test"])
    call("journal_c40", prim, ["FFc40-test", "FShc40-test"])
    if len(runs_of("C01A")) == 3:
        call("journal_aux", [("A1", "C01A", "C01"), ("A2", "C13", "C01A"), ("A3", "C23", "C01A"), ("A4", "C02", "C01")],
             ["CDFv2-test", "FSh-test", "FFc23-test", "FFc40-test", "FShc40-test"])
    rob = [f"CDFv2-test@{p}" for p in PERTURBS[1:]] + [f"FFc23-test@{p}" for p in PERTURBS[1:]]
    call("journal_robust", [("P1", "C13", "C01"), ("P3", "C13", "C16"), ("P4", "C13", "C23")], rob, levels=("frame",))


def fmt(m, s):
    return f"{m:.3f} ± {s:.3f}" if np.isfinite(s) else f"{m:.3f}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stats", action="store_true"); ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    pr = per_run(); pr.to_csv(f"{SUM}/journal_per_run.csv", index=False, float_format="%.6f")
    cm = pr.groupby(["backbone", "cond_code", "eval_set", "perturb"]).agg(
        n=("seed", "count"), frame_mean=("frame_auc", "mean"), frame_sd=("frame_auc", "std"),
        video_mean=("video_auc", "mean"), video_sd=("video_auc", "std")).reset_index()
    cm.to_csv(f"{SUM}/journal_condition_means.csv", index=False, float_format="%.6f")
    pt = protocol()
    val = pr[pr.perturb == "none"][["run_id", "eval_set", "frame_auc"]].rename(columns={"frame_auc": "val_selected"})
    pt = pt.merge(val, on=["run_id", "eval_set"], how="left"); pt.to_csv(f"{SUM}/journal_protocol.csv", index=False, float_format="%.6f")
    if a.stats:
        stats(a.n_boot)

    out = ["# Journal tables (generated by scripts/journal_analysis.py)", ""]
    base = cm[cm.perturb == "none"]
    for bb, conds in PANEL.items():
        out += [f"## Frame AUC, validation selection, {bb} (mean ± SD over seeds; n = seeds)", "",
                "| cond | n | " + " | ".join(SETS) + " | CDFv2 video |", "|" + "---|" * (len(SETS) + 3)]
        for c in conds:
            r = base[(base.backbone == bb) & (base.cond_code == c)].set_index("eval_set")
            if r.empty:
                continue
            cells = [fmt(r.loc[s, "frame_mean"], r.loc[s, "frame_sd"]) if s in r.index else "–" for s in SETS]
            vid = fmt(r.loc["CDFv2-test", "video_mean"], r.loc["CDFv2-test", "video_sd"]) if "CDFv2-test" in r.index else "–"
            out.append(f"| {c} | {int(r.n.max())} | " + " | ".join(cells) + f" | {vid} |")
        out.append("")
    out += ["## Selection protocol, CDF-v2 frame AUC (mean ± SD over seeds)", "", "| cond | validation | oracle | trajectory mean | n |", "|---|---|---|---|---|"]
    g = pt[pt.eval_set == "CDFv2-test"].groupby("cond_code")
    for c in ALL:
        if c in g.groups:
            d = g.get_group(c)
            out.append(f"| {c} | {fmt(d.val_selected.mean(), d.val_selected.std())} | {fmt(d.oracle.mean(), d.oracle.std())} | {fmt(d.traj_mean.mean(), d.traj_mean.std())} | {len(d)} |")
    out.append("")
    rb = cm[(cm.eval_set == "CDFv2-test") & (cm.backbone == "EfficientNet-B4")]
    out += ["## Robustness, CDF-v2 frame AUC (B4, mean over seeds)", "", "| cond | " + " | ".join(PERTURBS) + " |", "|" + "---|" * (len(PERTURBS) + 1)]
    for c in ["C01", "C01A", "C02", "C13", "C16", "C23"]:
        r = rb[rb.cond_code == c].set_index("perturb")
        if len(r) > 1:
            out.append(f"| {c} | " + " | ".join(f"{r.loc[p, 'frame_mean']:.3f}" if p in r.index else "–" for p in PERTURBS) + " |")
    out.append("")
    for f in sorted(glob.glob(f"{SUM}/stats_journal_*.csv")):
        s = pd.read_csv(f)
        out += [f"## {os.path.basename(f)}", "", "| pair | set | level | A | B | Δ [95% CI] | p | Holm p |", "|---|---|---|---|---|---|---|---|"]
        for _, r in s.iterrows():
            hp = f"{r.p_holm:.3f}" if "p_holm" in s and pd.notna(r.get("p_holm")) else ""
            out.append(f"| {r.pair} | {r.eval_set} | {r.level} | {r.mean_A:.3f} | {r.mean_B:.3f} | {r.delta:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] | {r.p_boot:.3f} | {hp} |")
        out.append("")
    open(f"{SUM}/journal_tables.md", "w").write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
