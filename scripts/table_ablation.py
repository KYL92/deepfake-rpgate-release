#!/usr/bin/env python
"""Table 1 of the KSIIS paper: ablation study in the ✓/✗ style (component columns | metric columns), three blocks
(a) components, (b) region prior map, (c) gate / supervision variants, all relative to RP-Gate (C13).
Values: results/summary/condition_means.csv (A_val frame AUC, mean of 3 seeds). Significance vs C13: hierarchical
bootstrap (results/summary/stats_primary.csv, stats_secondary.csv; CDF-v2 of the pre-registered pairs uses the Holm p).
Writes the markdown block (stdout or --write-md to replace Table 1 in the manuscript) and a booktabs-style preview
results/figures/table1_ablation.{png,pdf} that mirrors the Word table built by scripts/build_ksiis_docx.py.
Usage: .venv/bin/python scripts/table_ablation.py [--write-md <manuscript.md>]
"""
import argparse, re
import pandas as pd

METRICS = [("FFc23-test", "FF++"), ("FSh-test", "FSh"), ("CDFv2-test", "CDF-v2")]
BLOCKS = [
    ("(a)", ["HF stream", "Region gating", "Aux. CE", "Region MIL"],
     [("C13", [1, 1, 1, 1]), ("C17", [1, 1, 1, 0]), ("C02", [1, 0, 0, 0]), ("C01", [0, 0, 0, 0])]),
    ("(b)", ["Contour band", "Organ split", "Spatial info", "Fixed map"],
     [("C13", [1, 1, 1, 1]), ("C13L", [1, 1, 1, 0]), ("C14", [1, 0, 1, 1]), ("C16", [0, 0, 1, 1]), ("C23", [0, 0, 0, None])]),
    ("(c)", ["Confidence gate", "Mask supervision"],
     [("C13", [0, 0]), ("C13IB", [1, 0]), ("C19", [0, 1])]),
]
# comparison against C13 for each condition: (stats file, pair name, primary?)
PAIRS = {"C01": ("primary", "P1"), "C14": ("primary", "P2"), "C16": ("primary", "P3"), "C23": ("primary", "P4"),
         "C13L": ("secondary", "S1"), "C02": ("secondary", "S2"), "C17": ("secondary", "S3"), "C13IB": ("secondary", "S4"), "C19": ("secondary", "S6")}
MARK = {1: "✓", 0: "✗", None: "–"}


def load():
    cm = pd.read_csv("results/summary/condition_means.csv").set_index("condition")
    st = {k: pd.read_csv(f"results/summary/stats_{k}.csv") for k in ("primary", "secondary")}
    pv = {}
    for code, (fam, pair) in PAIRS.items():
        d = st[fam]; d = d[(d.pair == pair) & (d.level == "frame")]
        for es, _ in METRICS:
            r = d[d.eval_set == es].iloc[0]
            use_holm = fam == "primary" and es == "CDFv2-test" and pd.notna(r.get("p_holm"))
            pv[(code, es)] = float(r.p_holm if use_holm else r.p_boot)
    return cm, pv


def cell(cm, pv, code, es):
    v = f"{cm.loc[code, es + '|mean']:.3f}"
    return v + ("*" if code != "C13" and pv[(code, es)] < 0.05 else "")


def markdown(cm, pv):
    codes = [c for _, _, rows in BLOCKS for c, _ in rows]
    sds = {es: [cm.loc[c, es + "|std"] for c in set(codes)] for es, _ in METRICS}
    ns = [p for (c, es), p in pv.items() if p >= 0.05]
    out = ["**Table 1.** Ablation study: frame-level AUC by component (trained on FF++ c23; mean of three seeds). (a) Components, (b) region prior map, (c) gate and supervision variants", ""]
    for lab, cols, rows in BLOCKS:
        out.append("| " + " | ".join([lab] + cols + [m for _, m in METRICS]) + " |")
        out.append("|" + "|".join([":-:"] * (1 + len(cols) + len(METRICS))) + "|")
        for code, flags in rows:
            out.append("| " + " | ".join([code] + [MARK[f] for f in flags] + [cell(cm, pv, code, es) for es, _ in METRICS]) + " |")
        out.append("")
    out.append("Notes: ✓ used, ✗ not used, – not applicable. HF stream: high-frequency branch processing the SRM residual. Region gating: step that "
               "multiplies the high-frequency features by each region prior map and sums them (Eq. (1)). "
               "Aux. CE: dense auxiliary cross-entropy that predicts real or fake at each position of the 16×16 RGB feature map. Region MIL: "
               "multiple-instance learning loss requiring at least one region score to carry the manipulation cue. "
               "Contour band, organ split: the face-contour (boundary) band and the eyes, nose, mouth and skin each have a separate map. Spatial info: the "
               "map points to specific face locations (✗ = uniform map). "
               "Fixed map: the same map built from the mean face is used for every frame (✗ = per-frame landmarks). Confidence gate: the "
               "gate is multiplied by (1 − c), where c is the confidence of the RGB auxiliary head. "
               "Mask supervision: trained with region labels derived from the manipulation masks. "
               f"* Difference from C13 with p < 0.05 (hierarchical bootstrap; for CDF-v2, the Holm-adjusted p of the pre-registered comparisons). "
               f"All other differences have p ≥ {min(ns):.3f}. "
               f"Standard deviations across seeds are ≤ {max(sds['FFc23-test']):.3f} on FF++, {min(sds['FSh-test']):.3f}–{max(sds['FSh-test']):.3f} on FSh "
               f"and {min(sds['CDFv2-test']):.3f}–{max(sds['CDFv2-test']):.3f} on CDF-v2; per-seed values are shown in Figure 2.")
    return "\n".join(out)


def preview(cm, pv, path_png, path_pdf):
    """Booktabs-style rendering that mirrors the Word table: same column widths, rules and two-line headers."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    CM = 1 / 2.54
    WC, WK, WM = 0.95 * CM, 0.92 * CM, 0.98 * CM; TOTAL = WC + 4 * WK + 3 * WM
    fp = FontProperties(family=["Liberation Serif", "Noto Serif CJK KR", "DejaVu Sans"], size=7.5)
    fpb = FontProperties(family=["Liberation Serif", "Noto Serif CJK KR", "DejaVu Sans"], size=7.5, weight="bold")
    fpm = FontProperties(family="DejaVu Sans", size=7.0)
    ROW, HEAD, GAP = 0.155, 0.30, 0.10
    heights = [HEAD + len(rows) * ROW + GAP for _, _, rows in BLOCKS]
    H = sum(heights) + 0.05
    fig = plt.figure(figsize=(TOTAL + 0.1, H), dpi=100); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.set_xlim(-0.05, TOTAL + 0.05); ax.set_ylim(H, 0)
    y = 0.03
    for lab, cols, rows in BLOCKS:
        wk = (TOTAL - WC - 3 * WM) / len(cols)
        xs = [0, WC] + [WC + (k + 1) * wk for k in range(len(cols))]
        xs += [xs[-1] + (k + 1) * WM for k in range(3)]
        centers = [(xs[k] + xs[k + 1]) / 2 for k in range(len(xs) - 1)]
        ax.plot([0, TOTAL], [y, y], color="k", lw=1.0)
        heads = [lab] + [c.replace(" ", "\n", 1) for c in cols] + [m for _, m in METRICS]
        for k, h in enumerate(heads):
            ax.text(centers[k], y + HEAD / 2, h, ha="center", va="center", fontproperties=fpb if k == 0 else fp, linespacing=1.05)
        yh = y + HEAD
        ax.plot([0, TOTAL], [yh - 0.012, yh - 0.012], color="k", lw=0.5); ax.plot([0, TOTAL], [yh + 0.012, yh + 0.012], color="k", lw=0.5)
        xv = xs[1 + len(cols)]
        ax.plot([xv, xv], [y, yh + len(rows) * ROW + 0.01], color="k", lw=0.5)
        for i, (code, flags) in enumerate(rows):
            yr = yh + 0.02 + (i + 0.5) * ROW
            vals = [code] + [MARK[f] for f in flags] + [cell(cm, pv, code, es) for es, _ in METRICS]
            for k, v in enumerate(vals):
                ax.text(centers[k], yr, v, ha="center", va="center", fontproperties=fpm if v in ("✓", "✗", "–") else fp)
        yb = yh + 0.02 + len(rows) * ROW + 0.01
        ax.plot([0, TOTAL], [yb, yb], color="k", lw=1.0)
        y = yb + GAP
    fig.savefig(path_png, dpi=400, bbox_inches="tight", pad_inches=0.03); fig.savefig(path_pdf, bbox_inches="tight", pad_inches=0.03); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--write-md", default=None); a = ap.parse_args()
    cm, pv = load()
    block = markdown(cm, pv)
    preview(cm, pv, "results/figures/table1_ablation.png", "results/figures/table1_ablation.pdf")
    if a.write_md:
        t = open(a.write_md, encoding="utf-8").read()
        mark = lambda n: next(m for m in (f"**Table {n}.**", f"**\ud45c {n}.**") if m in t)   # English or Korean manuscript
        s = t.index(mark(1)); e = t.index(mark(2))
        t = t[:s] + block + "\n\n" + t[e:]
        open(a.write_md, "w", encoding="utf-8").write(t)
        print("Table 1 replaced in", a.write_md)
    print(block)


if __name__ == "__main__":
    main()
