#!/usr/bin/env python
"""Pre-registered comparisons (06 §4.4 P1–P4′, H2a′ LOMO) by hierarchical bootstrap: seeds (runs) -> videos (clusters).
ΔAUC = mean over resampled seeds of AUC_A − AUC_B, with the same resampled videos for both conditions (paired clusters) and,
by default, the same seed indices (runs with equal seeds share data order and head initialisation). Percentile 95% CI,
two-sided bootstrap p (fraction of Δ* on the other side of 0, doubled), Holm over the pairs on the first set listed.
Usage: python scripts/stats_tier1.py --pair "P1=S1_C13_FFc23_s*:R0_C01_FFc23_s[0-2]" --pair "P2=S1_C13_FFc23_s*:S1_C14_FFc23_s*"
       [--sets CDFv2-test FFc23-test FSh-test FFc23-test:NT] [--level frame video] [--n-boot 2000] [--unpaired-seeds] [--tag primary]
Set names: <eval_set> or <eval_set>:<method> (real + that manipulation), optionally @<perturb> (scripts/eval_robust.py codes,
e.g. CDFv2-test@jpeg-q50). Scores come from runs/<id>/scores/<eval_set>__<perturb or none>__na.csv.gz.
"""
import argparse, glob, os
import numpy as np, pandas as pd


def load_scores(run_id: str, set_name: str, level: str):
    set_name, _, perturb = set_name.partition("@")
    base, _, meth = set_name.partition(":")
    p = f"runs/{run_id}/scores/{base}__{perturb or 'none'}__na.csv.gz"
    s = pd.read_csv(p)
    if meth:
        s = s[s.method.isin(["real", meth])]
    if level == "video":
        s = s.groupby("vkey", sort=False).agg(p_fake=("p_fake", "mean"), label=("label", "mean")).reset_index()
        s["label"] = s.label.round().astype(int)
    return s[["vkey", "label", "p_fake"]].reset_index(drop=True)


class AUCBoot:
    """Weighted AUC (ties get half credit, as sklearn's trapezoid ROC) for video-multiplicity weights, precomputed per run."""

    def __init__(self, s: pd.DataFrame, vid_index: dict):
        self.v = s.vkey.map(vid_index).values.astype(int)
        self.y = s.label.values.astype(int)
        _, self.inv = np.unique(s.p_fake.values, return_inverse=True)
        self.nu = self.inv.max() + 1

    def auc(self, mult: np.ndarray) -> float:
        w = mult[self.v].astype(float)
        Rv = np.bincount(self.inv, weights=w * (self.y == 0), minlength=self.nu)
        Fv = np.bincount(self.inv, weights=w * (self.y == 1), minlength=self.nu)
        R_lt = np.concatenate([[0.0], np.cumsum(Rv)[:-1]])
        den = Fv.sum() * Rv.sum()
        return float((Fv * (R_lt + 0.5 * Rv)).sum() / den) if den > 0 else float("nan")


def holm(p: np.ndarray) -> np.ndarray:
    m = len(p); order = np.argsort(p); adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i]); adj[i] = min(1.0, run)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", action="append", required=True, help="NAME=globA:globB")
    ap.add_argument("--sets", nargs="+", default=["CDFv2-test", "FFc23-test", "FSh-test"])
    ap.add_argument("--level", nargs="+", default=["frame", "video"])
    ap.add_argument("--n-boot", type=int, default=2000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--unpaired-seeds", action="store_true"); ap.add_argument("--tag", default="primary"); ap.add_argument("--out", default="results/summary")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    rows = []
    for spec in a.pair:
        name, _, globs = spec.partition("="); ga, _, gb = globs.partition(":")
        A = sorted(os.path.basename(p) for p in glob.glob(f"runs/{ga}") if os.path.exists(f"{p}/perf.json") and not os.path.exists(f"{p}/ckpt_last.pth"))
        B = sorted(os.path.basename(p) for p in glob.glob(f"runs/{gb}") if os.path.exists(f"{p}/perf.json") and not os.path.exists(f"{p}/ckpt_last.pth"))
        if not A or not B:
            print(f"[{name}] missing runs: A={A} B={B}"); continue
        for set_name in a.sets:
            for level in a.level:
                sa = [load_scores(r, set_name, level) for r in A]; sb = [load_scores(r, set_name, level) for r in B]
                vids = sorted(set().union(*[set(s.vkey) for s in sa + sb])); vidx = {v: i for i, v in enumerate(vids)}; n_vid = len(vids)
                ba = [AUCBoot(s, vidx) for s in sa]; bb = [AUCBoot(s, vidx) for s in sb]
                one = np.ones(n_vid)
                auc_a = np.array([b.auc(one) for b in ba]); auc_b = np.array([b.auc(one) for b in bb])
                paired = (len(A) == len(B)) and not a.unpaired_seeds
                deltas = np.empty(a.n_boot)
                for t in range(a.n_boot):
                    mult = np.bincount(rng.integers(0, n_vid, n_vid), minlength=n_vid)
                    ia = rng.integers(0, len(A), len(A)); ib = ia if paired else rng.integers(0, len(B), len(B))
                    deltas[t] = np.mean([ba[i].auc(mult) for i in ia]) - np.mean([bb[i].auc(mult) for i in ib])
                lo, hi = np.percentile(deltas, [2.5, 97.5])
                p = 2 * min((deltas <= 0).mean(), (deltas >= 0).mean()); p = min(1.0, max(p, 1.0 / a.n_boot))
                rows.append(dict(pair=name, A=ga, B=gb, n_A=len(A), n_B=len(B), eval_set=set_name, level=level, mean_A=auc_a.mean(), mean_B=auc_b.mean(),
                                 delta=auc_a.mean() - auc_b.mean(), ci_lo=lo, ci_hi=hi, p_boot=p, paired_seeds=paired, n_videos=n_vid))
                print(f"[{name}] {set_name} {level}: A {auc_a.mean():.4f} (n={len(A)}) B {auc_b.mean():.4f} (n={len(B)}) Δ {auc_a.mean()-auc_b.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] p {p:.4f}", flush=True)
    df = pd.DataFrame(rows)
    if len(df):
        prim = (df.eval_set == a.sets[0]) & (df.level == a.level[0])
        df.loc[prim, "p_holm"] = holm(df.loc[prim, "p_boot"].values)
        os.makedirs(a.out, exist_ok=True); df.to_csv(f"{a.out}/stats_{a.tag}.csv", index=False)
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
