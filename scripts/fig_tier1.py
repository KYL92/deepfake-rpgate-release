#!/usr/bin/env python
"""Figure 1 of the Tier 1 paper (09_analysis_report.md §6): cross-dataset (Celeb-DF v2) and unseen-manipulation
(FaceShifter) frame AUC per condition. Point = mean of 3 seeds (A_val, FF++ val-selected checkpoint), error bar = seed SD,
small dots = individual seeds. Dashed line = baseline C01 mean. Point-range (not bars) because the y axis does not start at 0.
Reads results/summary/per_run.csv; writes results/figures/fig1_data.csv, fig1_cross_dataset.{png,pdf}.
Usage: .venv/bin/python scripts/fig_tier1.py
"""
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

OUT = "results/figures"
# (code, short English description, group). Order: baselines -> HF two-stream variants -> proposed -> its ablations.
CONDS = [
    ("C01", "Baseline: EfficientNet-B4 (RGB only)", "base"),
    ("C05", "ADDNet-style organ-mask attention (RGB)", "base"),
    ("C02", "+ HF stream, no gate", "hf"),
    ("C23", "+ HF, uniform prior (no layout)", "hf"),
    ("C16", "+ HF, whole-face 1-ch prior", "hf"),
    ("C14", "+ HF, boundary-band 1-ch prior", "hf"),
    ("C13", "Proposed RP-Gate: 5-region prior", "prop"),
    ("C13L", "C13 w/ per-frame landmark regions", "hf"),
    ("C13IB", "C13 w/ confidence gate (1-c)P", "hf"),
    ("C17", "C13 w/o region MIL losses", "hf"),
    ("C19", "C13 + mask supervision", "hf"),
]
STYLE = {"base": dict(color="#8c8b86", marker="s"), "hf": dict(color="#2a78d6", marker="o"), "prop": dict(color="#eb6834", marker="D")}
SETS = [("CDFv2-test", "Celeb-DF v2 (cross-dataset)"), ("FSh-test", "FaceShifter (unseen manipulation)")]
INK, MUTED = "#0b0b0b", "#52514e"


def main():
    pr = pd.read_csv("results/summary/per_run.csv")
    s1 = pr[(pr.stage == "S1") & pr.condition.isin([c for c, _, _ in CONDS])]
    rows = []
    for code, desc, grp in CONDS:
        d = s1[s1.condition == code].sort_values("seed")
        for key, _ in SETS:
            v = d[key].values
            rows.append(dict(condition=code, description=desc, group=grp, eval_set=key, n_seeds=len(v), mean=v.mean(), sd=v.std(ddof=1),
                             seed0=v[0], seed1=v[1], seed2=v[2]))
    tab = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    tab.to_csv(f"{OUT}/fig1_data.csv", index=False, float_format="%.4f")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
    stack = "--stack" in sys.argv   # single-column variant for two-column papers: panels stacked, legend in 2 columns
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 4.3), sharex=True) if stack else plt.subplots(1, 2, figsize=(7.2, 3.6), sharex=True)
    x = np.arange(len(CONDS))
    for ax, (key, title) in zip(axes, SETS):
        t = tab[tab.eval_set == key].set_index("condition")
        base = t.loc["C01", "mean"]
        ax.axhline(base, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.text(len(CONDS) - 0.4, base, "C01 mean", color=MUTED, fontsize=7, va="bottom", ha="right")
        ax.grid(axis="y", color="#e6e5e0", lw=0.6, zorder=0)
        for i, (code, _, grp) in enumerate(CONDS):
            st = STYLE[grp]; r = t.loc[code]
            ax.errorbar(i, r["mean"], yerr=r["sd"], fmt=st["marker"], color=st["color"], ms=7 if grp == "prop" else 6,
                        mec="white", mew=1.2, elinewidth=2, capsize=0, zorder=3)
            ax.scatter(np.full(3, i + 0.22), r[["seed0", "seed1", "seed2"]].astype(float), s=8, color=st["color"], alpha=0.55, lw=0, zorder=2)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_ylabel("Frame AUC" if stack else "Frame AUC (A_val, mean ± seed SD)")
        ax.set_xticks(x); ax.set_xticklabels([c for c, _, _ in CONDS], rotation=45, ha="right")
        ax.set_xlim(-0.6, len(CONDS) - 0.3)
    # P1 annotation (pre-registered primary comparison, hierarchical bootstrap; values from stats_primary.csv)
    sp = pd.read_csv("results/summary/stats_primary.csv")
    for ax, (key, _) in zip(axes, SETS):
        r = sp[(sp.pair == "P1") & (sp.eval_set == key) & (sp.level == "frame")].iloc[0]
        i13 = [c for c, _, _ in CONDS].index("C13")
        top = tab[(tab.eval_set == key) & (tab.condition == "C13")][["mean", "sd"]].sum(axis=1).iloc[0]
        lab = f"C13−C01: {r.delta:+.3f}\np={r.p_boot:.3f}" + (f" (Holm {r.p_holm:.3f})" if pd.notna(r.p_holm) else "")
        ax.annotate(lab, xy=(i13, top + 0.004), xytext=(i13, top + 0.03), ha="center", fontsize=7, color=INK,
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    lo = min(tab["mean"] - tab["sd"]) - 0.02; hi = max(tab["mean"] + tab["sd"]) + 0.05
    for ax, (key, _) in zip(axes, SETS):
        t = tab[tab.eval_set == key]
        ax.set_ylim(min(t["mean"] - t["sd"]) - 0.02, max(t["mean"] + t["sd"]) + 0.045)
    if stack:   # compact key: groups only (condition codes are explained in the paper's Table 1)
        handles = [Line2D([], [], ls="", marker=STYLE[g]["marker"], color=STYLE[g]["color"], mec="white", ms=6, label=l)
                   for g, l in (("base", "RGB-only"), ("hf", "+ HF stream"), ("prop", "proposed C13"))]
        fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=7, frameon=False, handletextpad=0.3, columnspacing=1.2)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
    else:
        handles = [Line2D([], [], ls="", marker=STYLE[g]["marker"], color=STYLE[g]["color"], mec="white", ms=6, label=f"{c}  {d}") for c, d, g in CONDS]
        fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=6.5, frameon=False, handletextpad=0.3, columnspacing=1.0)
        fig.tight_layout(rect=(0, 0.2, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/fig1_cross_dataset{'_col' if stack else ''}.{ext}", dpi=300)
    print(tab.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
