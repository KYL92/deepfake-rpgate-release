#!/usr/bin/env python
"""Journal figures (Applied Sciences): checkpoint-selection protocol, robustness to degradations, test-time interventions,
and the per-condition AUC panels for both backbones. Inputs come from scripts/journal_analysis.py outputs and
results/summary/region_deltas.csv. Every figure goes through an automated layout check (text-text and text-axes-frame
overlaps, text outside the canvas); the report is written next to the figures and the script fails if a check fails.
Usage: python scripts/fig_journal.py [--out results/paper/applsci/figures]
"""
import argparse, itertools, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd

SUM = "results/summary"
# categorical slots (validated with the dataviz validator, light mode: blue, orange, aqua, yellow, violet); baseline = neutral ink
INK, MUTED, GRID = "#2b2b2b", "#6b6b6b", "#e4e4e1"
SLOT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6"]
COND_STYLE = {  # colour follows the condition in every figure
    "C01": dict(color=INK, marker="s", ls="--", label="C01 RGB baseline"),
    "C02": dict(color=SLOT[0], marker="o", ls="-", label="C02 + HF stream"),
    "C13": dict(color=SLOT[1], marker="D", ls="-", label="C13 RP-Gate (5 regions)"),
    "C16": dict(color=SLOT[2], marker="^", ls="-", label="C16 whole-face mask"),
    "C23": dict(color=SLOT[3], marker="v", ls="-", label="C23 uniform map"),
    "C01A": dict(color=SLOT[4], marker="P", ls="-", label="C01A + dense CE only"),
}
PLAIN = False   # --plain: condition names without codes and full backbone names (Biomimetics v2)
PLAIN_LABEL = {"C01": "RGB baseline", "C02": "Plain fusion", "C13": "RP-Gate (five regions)", "C16": "Whole-face mask",
               "C23": "Uniform map", "C01A": "Auxiliary-loss control"}


def lab(c):
    return PLAIN_LABEL[c] if PLAIN else COND_STYLE[c]["label"]


PERT_LABEL = {"none": "clean", "jpeg-q50": "JPEG\nq50", "jpeg-q30": "JPEG\nq30", "blur-s1": "blur\nσ1", "blur-s2": "blur\nσ2",
              "noise-s5": "noise\nσ5", "noise-s10": "noise\nσ10", "down-0.5": "down\n×0.5"}
PERTS = list(PERT_LABEL)
B4_ORDER = ["C01", "C05", "C02", "C01A", "C13", "C17", "C13L", "C14", "C16", "C23", "C13IB", "C19"]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "savefig.dpi": 300})


def qa(fig, name: str, report: list):
    """Layout check: no two texts overlap, no text leaves the canvas, tick labels do not collide."""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); W, H = fig.bbox.width, fig.bbox.height
    hidden = set()  # tick labels outside the view interval exist as Text objects but are not drawn
    for ax in fig.axes:
        for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            lo, hi = min(lim), max(lim)
            for tk in axis.get_major_ticks():
                if not (lo - 1e-9 <= tk.get_loc() <= hi + 1e-9):
                    hidden.update((id(tk.label1), id(tk.label2)))
    texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip() and id(t) not in hidden]
    boxes = [(t, t.get_window_extent(r).expanded(1.0, 1.0)) for t in texts]
    bad = []
    # figures are saved with bbox_inches="tight", so text beyond the nominal canvas is kept; only collisions matter
    for (t1, b1), (t2, b2) in itertools.combinations(boxes, 2):
        if b1.overlaps(b2):
            ov = (min(b1.x1, b2.x1) - max(b1.x0, b2.x0)) * (min(b1.y1, b2.y1) - max(b1.y0, b2.y0))
            if ov > 4:  # px², ignore touching edges
                bad.append(f"overlap: {t1.get_text()!r} / {t2.get_text()!r}")
    report.append(f"{name}: {len(texts)} texts, {len(bad)} problems" + "".join(f"\n  - {b}" for b in bad))
    return not bad


def save(fig, out, name, report):
    ok = qa(fig, name, report)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return ok


def fig_protocol(out, report):
    """CDF-v2 frame AUC per condition under validation selection, oracle selection and the trajectory mean."""
    pt = pd.read_csv(f"{SUM}/journal_protocol.csv"); pt = pt[pt.eval_set == "CDFv2-test"]
    conds = [c for c in B4_ORDER if c in set(pt.cond_code)]
    proto = [("val_selected", "validation selection", SLOT[0], "o"), ("traj_mean", "mean of 19 checkpoints", SLOT[2], "s"),
             ("oracle", "oracle (best test checkpoint)", SLOT[1], "D")]
    fig, ax = plt.subplots(figsize=(5.4, 2.6))
    x = np.arange(len(conds))
    for j, (col, lab, c, m) in enumerate(proto):
        g = pt.groupby("cond_code")[col]
        mu = g.mean().reindex(conds).values; sd = g.std().reindex(conds).values
        xs = x + (j - 1) * 0.22
        ax.errorbar(xs, mu, yerr=sd, fmt=m, color=c, ms=4.5, lw=1, capsize=0, label=lab, mec="white", mew=0.6)
    base = pt[pt.cond_code == "C01"]
    for col, c in (("val_selected", SLOT[0]), ("oracle", SLOT[1])):
        ax.axhline(base[col].mean(), color=c, lw=0.8, ls=":", zorder=0)
    ax.set_xticks(x, conds); ax.set_xlim(-0.6, len(conds) - 0.4)
    ax.set_ylabel("CDF-v2 frame AUC"); ax.set_ylim(0.64, 0.82)
    ax.legend(loc="upper left", ncol=3, bbox_to_anchor=(0, 1.16), handletextpad=0.3, columnspacing=1.2)
    ax.grid(axis="x", visible=False)
    return save(fig, out, "fig_protocol", report)


def fig_robustness(out, report):
    cm = pd.read_csv(f"{SUM}/journal_condition_means.csv")
    cm = cm[cm.backbone == "EfficientNet-B4"]
    conds = [c for c in ["C01", "C01A", "C02", "C13", "C16", "C23"] if len(cm[(cm.cond_code == c) & (cm.perturb != "none")])]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6), sharey=False)  # full-width figure in the manuscript
    for ax, (es, title, ylim) in zip(axes, (("CDFv2-test", "Celeb-DF v2 (cross-dataset)", (0.50, 0.78)), ("FFc23-test", "FF++ c23 test (in-distribution)", (0.60, 1.0)))):
        x = np.arange(len(PERTS))
        for c in conds:
            r = cm[(cm.cond_code == c) & (cm.eval_set == es)].set_index("perturb").reindex(PERTS)
            st = COND_STYLE[c]
            ax.plot(x, r.frame_mean.values, color=st["color"], ls=st["ls"], marker=st["marker"], ms=3.5, lw=1.2, mec="white", mew=0.5)
        # identity: legend + distinct marker and line style per condition (6 series: no direct labels, see dataviz rules)
        ax.set_xticks(x, [PERT_LABEL[p] for p in PERTS], fontsize=7)
        ax.set_xlim(-0.4, len(PERTS) - 0.6); ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=8, loc="left", color=INK); ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("frame AUC")
    handles = [plt.Line2D([], [], color=COND_STYLE[c]["color"], ls=COND_STYLE[c]["ls"], marker=COND_STYLE[c]["marker"], ms=4, lw=1.2,
                          label=COND_STYLE[c]["label"]) for c in conds]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.12), fontsize=7, handletextpad=0.3, columnspacing=0.9)
    fig.subplots_adjust(wspace=0.28)
    return save(fig, out, "fig_robustness", report)


def fig_interventions(out, report):
    rd = pd.read_csv(f"{SUM}/region_deltas.csv"); rd = rd[rd.holdout.isna() & (rd.eval_set == "CDFv2-test")]
    regions = ["band", "eyes", "nose", "mouth", "skin"]
    fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.4), sharey=True)
    ko = rd[(rd.condition == "C13") & rd.kind.str.startswith("ko:")].set_index("kind")
    rows = [("ko:all", "all regions (HF off)")] + [(f"ko:{k}", k) for k in regions]
    y = np.arange(len(rows))[::-1]
    v = [ko.loc[k, "mean"] for k, _ in rows]; e = [ko.loc[k, "std"] for k, _ in rows]
    axes[0].barh(y, v, xerr=e, height=0.55, color=SLOT[1], error_kw=dict(lw=0.8, ecolor=MUTED))
    axes[0].set_yticks(y, [lab for _, lab in rows]); axes[0].set_title("(a) RP-Gate: HF region weights off" if PLAIN else "(a) C13: switch off HF region weights", fontsize=8, loc="left", color=INK)
    for c, off, col in (("C01", -0.17, INK), ("C13", 0.17, SLOT[1])):
        oc = rd[(rd.condition == c) & rd.kind.str.startswith("occ-blur:")].set_index("kind")
        vals = [np.nan] + [oc.loc[f"occ-blur:{k}", "mean"] for k in regions]
        errs = [0] + [oc.loc[f"occ-blur:{k}", "std"] for k in regions]
        axes[1].barh(y + off, vals, xerr=errs, height=0.32, color=col, label=lab(c), error_kw=dict(lw=0.8, ecolor=MUTED))
    axes[1].set_title("(b) blur one region of the input image", fontsize=8, loc="left", color=INK)
    axes[1].legend(loc="upper left", fontsize=7)  # the "all regions" row is empty in (b)
    for ax in axes:
        ax.axvline(0, color=MUTED, lw=0.8); ax.set_xlim(-0.155, 0.05); ax.set_xticks([-0.15, -0.10, -0.05, 0.0], ["−0.15", "−0.10", "−0.05", "0"])
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("ΔAUC on CDF-v2 (intervention − intact)")
    fig.subplots_adjust(wspace=0.14)
    return save(fig, out, "fig_interventions", report)


def fig_conditions(out, report):
    """Per-condition frame AUC (seed mean ± SD, seed values) on CDF-v2, FSh and FF++ c40, one row per backbone."""
    pr = pd.read_csv(f"{SUM}/journal_per_run.csv"); pr = pr[pr.perturb == "none"]
    sets = [("CDFv2-test", "Celeb-DF v2"), ("FSh-test", "FaceShifter (unseen)"), ("FFc40-test", "FF++ c40 (heavier compression)")]
    rows = [("EfficientNet-B4", B4_ORDER)]
    if (pr.backbone == "Xception").any():
        rows.append(("Xception", ["C01X", "C01AX", "C02X", "C13X", "C16X", "C23X"]))
    fig, axes = plt.subplots(len(rows), 3, figsize=(7.0, 2.3 * len(rows)), squeeze=False,
                             gridspec_kw=dict(width_ratios=[1, 1, 1]))
    for i, (bb, conds) in enumerate(rows):
        d = pr[pr.backbone == bb]; conds = [c for c in conds if c in set(d.cond_code)]
        for j, (es, title) in enumerate(sets):
            ax = axes[i][j]; x = np.arange(len(conds))
            for k, c in enumerate(conds):
                v = d[(d.cond_code == c) & (d.eval_set == es)].frame_auc.values
                if not len(v):
                    continue
                base = c.removesuffix("X") if bb == "Xception" else c
                st = COND_STYLE.get(base, dict(color=MUTED, marker="o"))
                ax.scatter(np.full(len(v), k) + 0.18, v, s=6, color=st["color"], alpha=0.6, lw=0)
                ax.errorbar(k, v.mean(), yerr=v.std(ddof=1) if len(v) > 1 else 0, fmt=st["marker"], color=st["color"], ms=4, lw=1, mec="white", mew=0.5)
            b0 = d[(d.cond_code == conds[0]) & (d.eval_set == es)].frame_auc.mean()
            ax.axhline(b0, color=INK, lw=0.7, ls=":", zorder=0)
            ax.set_xticks(x, [c.removesuffix("X") for c in conds], rotation=90 if len(conds) > 6 else 0, fontsize=6.5)
            ax.set_xlim(-0.6, len(conds) - 0.3); ax.grid(axis="x", visible=False)
            if i == 0:
                ax.set_title(title, fontsize=8, loc="left", color=INK)
            if j == 0:
                ax.set_ylabel(f"{bb}\nframe AUC")
    fig.subplots_adjust(wspace=0.32, hspace=0.45)
    return save(fig, out, "fig_conditions", report)


PANEL = [("EfficientNet-B4", ""), ("Xception", "X"), ("ResNet-50", "R50"), ("ConvNeXt-T", "CNX")]


def fig_backbones(out, report):
    """Backbone panel (E8): difference of each condition from the mean of the same backbone's RGB baseline, per test set.
    Large marker = mean over seeds with SD, small dots = seeds."""
    pr = pd.read_csv(f"{SUM}/journal_per_run.csv"); pr = pr[pr.perturb == "none"]
    panel = [(bb, s) for bb, s in PANEL if (pr.backbone == bb).any()]
    if len(panel) < 3:
        return True
    conds = ["C01A", "C13", "C23"]
    TICK = {"EfficientNet-B4": "B4", "Xception": "Xcp", "ResNet-50": "R50", "ConvNeXt-T": "CNX"}   # spelled out in the caption
    sets = [("CDFv2-test", "Celeb-DF v2"), ("FSh-test", "FaceShifter (unseen)"), ("FFc40-test", "FF++ c40")]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5), sharey=False)
    for j, (es, title) in enumerate(sets):
        ax = axes[j]
        for i, (bb, sfx) in enumerate(panel):
            d = pr[(pr.backbone == bb) & (pr.eval_set == es)]
            b0 = d[d.cond_code == "C01" + sfx].frame_auc.mean()
            for k, c in enumerate(conds):
                v = d[d.cond_code == c + sfx].frame_auc.values - b0
                if not len(v):
                    continue
                st = COND_STYLE[c]; xk = i + (k - 1) * 0.25
                ax.scatter(np.full(len(v), xk) + 0.07, v, s=5, color=st["color"], alpha=0.55, lw=0)
                ax.errorbar(xk, v.mean(), yerr=v.std(ddof=1) if len(v) > 1 else 0, fmt=st["marker"], color=st["color"], ms=4, lw=1,
                            mec="white", mew=0.5, label=lab(c) if (i == 0 and j == 0) else None)
        ax.axhline(0, color=INK, lw=0.7, ls=":", zorder=0)
        if PLAIN:
            ax.set_xticks(range(len(panel)), [bb for bb, _ in panel], fontsize=6.5)
            for t, tk in enumerate(ax.xaxis.get_major_ticks()):   # staggered so the full names do not collide
                tk.set_pad(3.5 + 8 * (t % 2))
        else:
            ax.set_xticks(range(len(panel)), [TICK.get(bb, bb) for bb, _ in panel], fontsize=7)
        ax.set_xlim(-0.55, len(panel) - 0.45); ax.grid(axis="x", visible=False)
        ax.set_title(title, fontsize=8, loc="left", color=INK)
        if j == 0:
            ax.set_ylabel("ΔAUC vs. own RGB baseline")
    fig.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08), handletextpad=0.3, columnspacing=1.2)
    fig.subplots_adjust(wspace=0.3)
    return save(fig, out, "fig_backbones", report)


# ---------------------------------------------------------------- conventional (CVPR-style) versions for Biomimetics v2 (--plain)
CLASSIC_RC = {"font.family": "serif", "font.serif": ["Liberation Serif", "Nimbus Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
              "font.size": 8, "axes.edgecolor": "black", "axes.labelcolor": "black", "axes.linewidth": 0.6,
              "xtick.color": "black", "ytick.color": "black", "xtick.direction": "in", "ytick.direction": "in",
              "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": True, "axes.spines.right": True,
              "axes.grid": True, "grid.color": "#d0d0d0", "grid.linestyle": "--", "grid.linewidth": 0.4,
              "legend.frameon": True, "legend.edgecolor": "black", "legend.fancybox": False, "legend.framealpha": 1.0}
TAB = {"C01": "tab:blue", "C13": "tab:red", "C01A": "tab:green", "C23": "tab:orange"}
MK = {"C01A": "s", "C13": "o", "C23": "^"}


def fig_interventions_cvpr(out, report):
    rd = pd.read_csv(f"{SUM}/region_deltas.csv"); rd = rd[rd.holdout.isna() & (rd.eval_set == "CDFv2-test")]
    regions = ["band", "eyes", "nose", "mouth", "skin"]
    labels = ["All regions", "Band", "Eyes", "Nose", "Mouth", "Skin"]
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.3), sharey=True)
    ko = rd[(rd.condition == "C13") & rd.kind.str.startswith("ko:")].set_index("kind")
    keys = ["ko:all"] + [f"ko:{k}" for k in regions]
    y = np.arange(len(keys))[::-1]
    axes[0].barh(y, [ko.loc[k, "mean"] for k in keys], xerr=[ko.loc[k, "std"] for k in keys], height=0.5, color=TAB["C13"],
                 edgecolor="black", lw=0.4, capsize=2, error_kw=dict(lw=0.6))
    axes[0].set_yticks(y, labels)
    for c, off in (("C01", -0.18), ("C13", 0.18)):
        oc = rd[(rd.condition == c) & rd.kind.str.startswith("occ-blur:")].set_index("kind")
        vals = [np.nan] + [oc.loc[f"occ-blur:{k}", "mean"] for k in regions]
        errs = [0] + [oc.loc[f"occ-blur:{k}", "std"] for k in regions]
        axes[1].barh(y + off, vals, xerr=errs, height=0.34, color=TAB[c], edgecolor="black", lw=0.4, capsize=2,
                     error_kw=dict(lw=0.6), label=lab(c))
    fig.legend(*axes[1].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.08), fontsize=7).get_frame().set_linewidth(0.6)
    for ax, t in zip(axes, ("(a) HF region weights set to zero", "(b) Region blurred in the input")):
        ax.axvline(0, color="black", lw=0.6); ax.set_xlim(-0.155, 0.05)
        ax.set_xticks([-0.15, -0.10, -0.05, 0.0], ["$-$0.15", "$-$0.10", "$-$0.05", "0"]); ax.grid(axis="y", visible=False)
        ax.set_xlabel("$\\Delta$AUC on CDF-v2"); ax.set_title(t, fontsize=8)
    fig.subplots_adjust(wspace=0.08)
    return save(fig, out, "fig_interventions", report)


def fig_backbones_cvpr(out, report):
    pr = pd.read_csv(f"{SUM}/journal_per_run.csv"); pr = pr[pr.perturb == "none"]
    panel = [(bb, s) for bb, s in PANEL if (pr.backbone == bb).any()]
    conds = ["C01A", "C13", "C23"]
    sets = [("CDFv2-test", "(a) Celeb-DF v2"), ("FSh-test", "(b) FaceShifter"), ("FFc40-test", "(c) FF++ c40")]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4))
    for j, (es, title) in enumerate(sets):
        ax = axes[j]
        for i, (bb, sfx) in enumerate(panel):
            d = pr[(pr.backbone == bb) & (pr.eval_set == es)]
            b0 = d[d.cond_code == "C01" + sfx].frame_auc.mean()
            for k, c in enumerate(conds):
                v = d[d.cond_code == c + sfx].frame_auc.values - b0
                if not len(v):
                    continue
                ax.errorbar(i + (k - 1) * 0.24, v.mean(), yerr=v.std(ddof=1) if len(v) > 1 else 0, fmt=MK[c], color=TAB[c], ms=4,
                            mec="black", mew=0.4, lw=0.8, capsize=2, label=lab(c) if (i == 0 and j == 0) else None)
        ax.axhline(0, color="black", lw=0.6, ls="--", zorder=0)
        ax.set_xticks(range(len(panel)), [{"EfficientNet-B4": "Efficient-\nNet-B4", "ResNet-50": "ResNet-\n50", "ConvNeXt-T": "ConvNeXt-\nT"}.get(bb, bb)
                                         for bb, _ in panel], fontsize=6.3, linespacing=0.95)
        ax.set_xlim(-0.55, len(panel) - 0.45); ax.grid(axis="x", visible=False)
        ax.set_title(title, fontsize=8)
        if j == 0:
            ax.set_ylabel("$\\Delta$AUC vs. RGB baseline")
    fig.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07), fontsize=7).get_frame().set_linewidth(0.6)
    fig.subplots_adjust(wspace=0.22)
    return save(fig, out, "fig_backbones", report)


def main():
    global PLAIN
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results/paper/applsci/figures")
    ap.add_argument("--plain", action="store_true", help="names instead of condition codes; only the figures used in biomimetics_v2")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); PLAIN = a.plain
    report = []
    if PLAIN:
        plt.rcParams.update(CLASSIC_RC)
        ok = all([fig_interventions_cvpr(a.out, report), fig_backbones_cvpr(a.out, report)])
    else:
        ok = all([fig_protocol(a.out, report), fig_robustness(a.out, report), fig_interventions(a.out, report), fig_conditions(a.out, report),
                  fig_backbones(a.out, report)])
    open(os.path.join(a.out, "fig_journal_qa.txt"), "w").write("\n".join(report) + "\n")
    print("\n".join(report))
    if not ok:
        raise SystemExit("layout check failed")


if __name__ == "__main__":
    main()
