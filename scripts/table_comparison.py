#!/usr/bin/env python
"""Performance comparison of models and applied methods, built only from results/figures/fig1_data.csv (the data behind
the paper's results figure: frame AUC on Celeb-DF v2 and FaceShifter, mean ± SD over 3 seeds per condition, FF++ c23
training, FF++-val-selected checkpoints). Δ = condition mean − baseline C01 mean (descriptive, not a test).
Outputs
  docs/13_model_method_comparison.md     caption + markdown table + note
  results/summary/table_comparison.csv         the table as data
  results/paper/table_comparison.docx          Word table (two-level header, merged model cells) for pasting into HWP
  results/figures/table_comparison.{png,pdf}   booktabs-style preview of the same table
Usage: .venv/bin/python scripts/table_comparison.py
"""
import os, sys
import pandas as pd

SRC = "results/figures/fig1_data.csv"
MODEL = {"base": "EfficientNet-B4\n(RGB stream only)", "two": "EfficientNet-B4\n+ HF stream\n(two streams)"}
METHOD = {
    "C01": "RGB baseline (no added components)",
    "C05": "Organ masks on RGB features (prior method)",
    "C02": "HF stream only (no gating, no auxiliary losses)",
    "C23": "Gating by a uniform map (no spatial information)",
    "C16": "Gating by a whole-face mask (one channel)",
    "C14": "Gating by the boundary band (one channel)",
    "C13": "Gating by five region maps (RP-Gate)",
    "C13L": "Five regions from per-frame landmarks",
    "C13IB": "Five regions + confidence gate (1 − c)",
    "C17": "Five regions, region MIL losses removed",
    "C19": "Five regions + mask-label supervision",
}
SETS = [("CDFv2-test", "Celeb-DF v2", "cross-dataset"), ("FSh-test", "FaceShifter", "unseen manipulation")]
CAPTION = "Comparison of models and configurations (trained on FF++ c23; frame-level AUC; mean ± standard deviation over three seeds)"
NOTE = ("Notes: AUC = area under the ROC curve (0.5 chance, 1.0 perfect separation). Celeb-DF v2 = a dataset not used for training; "
        "FaceShifter = a manipulation not used for training. All models share the training recipe and are evaluated at the checkpoint with "
        "the highest FF++ validation AUC. Δ = mean difference from the RGB baseline C01 (descriptive, not tested). "
        "Bold = highest value in the column. HF stream = high-frequency stream processing the SRM high-pass residual. "
        "Region map = fixed map of face regions predefined on the mean face. "
        "C23, C16, C14, C13, C13L, C13IB and C19 use both the dense auxiliary loss and the region MIL losses; C17 removes only the MIL losses. "
        "In the pre-registered tests, C13 vs. C01 was significant on Celeb-DF v2 (+0.037, Holm-adjusted p = 0.028) and on FaceShifter "
        "(+0.043, unadjusted p = 0.012), whereas the differences between C13 and the layout controls (C14, C16, C23) were not significant "
        "(Holm-adjusted p ≥ 0.603). Data: results/figures/fig1_data.csv.")


def load():
    d = pd.read_csv(SRC)
    order = list(dict.fromkeys(d.condition))
    rows = []
    base = {es: float(d[(d.condition == "C01") & (d.eval_set == es)][["seed0", "seed1", "seed2"]].astype(float).mean(axis=1).iloc[0]) for es, _, _ in SETS}
    for c in order:
        g = d[d.condition == c]; grp = "base" if g.group.iloc[0] == "base" else "two"
        r = dict(code=c, model=MODEL[grp], group=grp, method=METHOD[c])
        for es, _, _ in SETS:
            x = g[g.eval_set == es].iloc[0]; s = x[["seed0", "seed1", "seed2"]].astype(float)
            r[f"{es}|mean"], r[f"{es}|sd"] = float(s.mean()), float(s.std(ddof=1))   # from the seed values: the stored
            r[f"{es}|delta"] = None if c == "C01" else float(s.mean()) - base[es]    # 4-decimal means would round twice
        rows.append(r)
    best = {es: max(r[f"{es}|mean"] for r in rows) for es, _, _ in SETS}
    return rows, best


def fmt_auc(r, es, best, md=True):
    s = f"{r[es + '|mean']:.3f} ± {r[es + '|sd']:.3f}"
    return (f"**{s}**" if md else s) if abs(r[es + "|mean"] - best[es]) < 1e-12 else s
def fmt_delta(r, es):
    v = r[es + "|delta"]
    return "–" if v is None else ("−" if v < 0 else "+") + f"{abs(v):.3f}"


def markdown(rows, best):
    L = [f"**Table.** {CAPTION}", "", "| Code | Model | Configuration | Celeb-DF v2 AUC | Δ | FaceShifter AUC | Δ |", "|:-:|:-:|:--|:-:|:-:|:-:|:-:|"]
    prev = None
    for r in rows:
        model = r["model"].replace("\n", " ") if r["group"] != prev else r["model"].replace("\n", " ")
        model = model if r["group"] != prev else "〃"
        code = f"**{r['code']}**" if r["code"] == "C13" else r["code"]
        L.append(f"| {code} | {model} | {r['method']} | {fmt_auc(r, 'CDFv2-test', best)} | {fmt_delta(r, 'CDFv2-test')} | {fmt_auc(r, 'FSh-test', best)} | {fmt_delta(r, 'FSh-test')} |")
        prev = r["group"]
    L += ["", NOTE]
    return "\n".join(L)


# ---------------------------------------------------------------- Word table
WIDTHS = [1.0, 2.9, 6.4, 2.1, 1.15, 2.1, 1.15]         # cm, total 16.8 (A4, 20 mm margins)


def docx(rows, best, out):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import build_ksiis_docx as B
    from docx import Document
    from docx.shared import Pt, Mm, Cm
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    doc = Document()
    st = doc.styles["Normal"]; st.font.name = B.LATIN_FONT; st.font.size = Pt(9); st.element.rPr.rFonts.set(qn("w:eastAsia"), B.BODY_FONT)
    sec = doc.sections[0]; sec.page_height, sec.page_width = Mm(297), Mm(210)
    sec.top_margin = sec.bottom_margin = Mm(25); sec.left_margin = sec.right_margin = Mm(20)
    B.para(doc, f"**Table.** {CAPTION}", 8.5, WD_ALIGN_PARAGRAPH.LEFT, space_after=3)
    n = 2 + len(rows); t = doc.add_table(rows=n, cols=7); t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
    for j, w in enumerate(WIDTHS): t.columns[j].width = Cm(w)
    # merges: three header cells span two rows; dataset headers span two columns; model cells span their group
    for j in range(3): t.cell(0, j).merge(t.cell(1, j))
    t.cell(0, 3).merge(t.cell(0, 4)); t.cell(0, 5).merge(t.cell(0, 6))
    groups = []
    for i, r in enumerate(rows):
        if not groups or groups[-1][0] != r["group"]: groups.append([r["group"], i, i])
        else: groups[-1][2] = i
    for g, a, b in groups:
        if b > a: t.cell(2 + a, 1).merge(t.cell(2 + b, 1))
    def put(cell, text, align=WD_ALIGN_PARAGRAPH.CENTER, bold=False, size=8):
        cell.text = ""; p = cell.paragraphs[0]; p.alignment = align
        pf = p.paragraph_format; pf.space_after = Pt(0); pf.space_before = Pt(0); pf.line_spacing = 1.0
        for k, part in enumerate(text.split("\n")):
            if k: p.add_run().add_break()
            B.add_inline(p, part, size, base_bold=bold)
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    for j, h in enumerate(["Code", "Model", "Configuration"]): put(t.cell(0, j), h, bold=True)
    for j, (_, name, sub) in zip((3, 5), SETS): put(t.cell(0, j), f"{name}\n({sub})", bold=True)
    for j, h in zip((3, 4, 5, 6), ("AUC", "Δ", "AUC", "Δ")): put(t.cell(1, j), h, bold=True)
    for i, r in enumerate(rows):
        R = 2 + i
        put(t.cell(R, 0), f"**{r['code']}**" if r["code"] == "C13" else r["code"])
        if i == 0 or rows[i - 1]["group"] != r["group"]: put(t.cell(R, 1), r["model"])
        put(t.cell(R, 2), f"**{r['method']}**" if r["code"] == "C13" else r["method"], align=WD_ALIGN_PARAGRAPH.LEFT)
        for j, es in ((3, "CDFv2-test"), (5, "FSh-test")):
            put(t.cell(R, j), fmt_auc(r, es, best)); put(t.cell(R, j + 1), fmt_delta(r, es))
    # borders on the raw <w:tc> elements (merged cells keep their own continuation elements)
    edges = {}
    def add(tc, edge, val, sz): edges.setdefault(id(tc), [tc, {}])[1][edge] = (val, sz)
    last_base = max(i for i, r in enumerate(rows) if r["group"] == "base")
    for R, tr in enumerate(t._tbl.tr_lst):
        col = 0
        for tc in tr.tc_lst:
            span = int(tc.tcPr.find(qn("w:gridSpan")).get(qn("w:val"))) if tc.tcPr is not None and tc.tcPr.find(qn("w:gridSpan")) is not None else 1
            if col == 3: add(tc, "left", "single", 4)                       # vertical rule before the metric columns
            if R == 0 and col in (3, 5): add(tc, "bottom", "single", 4)      # cmidrule under each dataset header
            if R == 1: add(tc, "bottom", "double", 4)                       # double rule under the header
            if R == 2 + last_base: add(tc, "bottom", "single", 4)           # rule between the two model groups
            w = sum(WIDTHS[col:col + span]); tcPr = tc.get_or_add_tcPr()
            tcW = tcPr.find(qn("w:tcW"))
            if tcW is None: tcW = OxmlElement("w:tcW"); tcPr.insert(0, tcW)
            tcW.set(qn("w:w"), str(int(w * 567))); tcW.set(qn("w:type"), "dxa")
            col += span
    for tc, e in edges.values():
        tcPr = tc.get_or_add_tcPr(); b = OxmlElement("w:tcBorders")
        for edge in ("top", "left", "bottom", "right"):
            if edge in e: B._border(b, edge, *e[edge])
        after = [c for c in tcPr if c.tag in (qn("w:tcW"), qn("w:gridSpan"), qn("w:vMerge"))]
        (after[-1].addnext(b) if after else tcPr.insert(0, b))
    tblPr = t._tbl.tblPr; borders = OxmlElement("w:tblBorders")
    for edge, val, sz in (("top", "single", 12), ("left", "nil", 0), ("bottom", "single", 12), ("right", "nil", 0), ("insideH", "nil", 0), ("insideV", "nil", 0)):
        B._border(borders, edge, val, sz)
    anchors = [c for c in tblPr if c.tag in (qn("w:tblStyle"), qn("w:tblW"), qn("w:jc"))]
    (anchors[-1].addnext(borders) if anchors else tblPr.insert(0, borders))
    mar = OxmlElement("w:tblCellMar")
    for edge, w in (("top", 17), ("left", 57), ("bottom", 17), ("right", 57)):
        e_ = OxmlElement(f"w:{edge}"); e_.set(qn("w:w"), str(w)); e_.set(qn("w:type"), "dxa"); mar.append(e_)
    look = tblPr.find(qn("w:tblLook")); (look.addprevious(mar) if look is not None else tblPr.append(mar))
    B.para(doc, NOTE, 7.5, WD_ALIGN_PARAGRAPH.JUSTIFY, space_after=0).paragraph_format.space_before = Pt(3)
    zoom = doc.settings.element.find(qn("w:zoom"))
    if zoom is not None and zoom.get(qn("w:percent")) is None: zoom.set(qn("w:percent"), "100")
    os.makedirs(os.path.dirname(out), exist_ok=True); doc.save(out)


# ---------------------------------------------------------------- booktabs preview (mirrors the Word table)
def preview(rows, best, png, pdf):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    CM = 1 / 2.54; W = [w * CM for w in WIDTHS]; X = [sum(W[:k]) for k in range(len(W) + 1)]; TOT = X[-1]
    fam = ["Liberation Serif", "Noto Serif CJK KR", "DejaVu Sans"]
    fp = FontProperties(family=fam, size=8); fpb = FontProperties(family=fam, size=8, weight="bold")
    H0, H1, ROW = 0.30, 0.17, 0.165
    Ht = 0.04 + H0 + H1 + 0.03 + ROW * len(rows) + 0.06
    fig = plt.figure(figsize=(TOT + 0.12, Ht), dpi=100); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.set_xlim(-0.06, TOT + 0.06); ax.set_ylim(Ht, 0)
    y0 = 0.04; cx = lambda a, b: (X[a] + X[b]) / 2
    line = lambda x0, x1, y, lw=0.6: ax.plot([x0, x1], [y, y], color="k", lw=lw, solid_capstyle="butt")
    line(0, TOT, y0, 1.1)
    for j, h in enumerate(["Code", "Model", "Configuration"]): ax.text(cx(j, j + 1), y0 + (H0 + H1) / 2, h, ha="center", va="center", fontproperties=fpb)
    for (a, b), (_, name, sub) in zip(((3, 5), (5, 7)), SETS):
        ax.text(cx(a, b), y0 + H0 / 2, f"{name}\n({sub})", ha="center", va="center", fontproperties=fpb, linespacing=1.1)
        line(X[a] + 0.04, X[b] - 0.04, y0 + H0, 0.5)
    for j, h in zip(range(3, 7), ("AUC", "Δ", "AUC", "Δ")): ax.text(cx(j, j + 1), y0 + H0 + H1 / 2, h, ha="center", va="center", fontproperties=fpb)
    yh = y0 + H0 + H1 + 0.01
    line(0, TOT, yh - 0.012, 0.5); line(0, TOT, yh + 0.012, 0.5)
    yb = yh + 0.02
    groups = {}
    for i, r in enumerate(rows): groups.setdefault(r["group"], []).append(i)
    for i, r in enumerate(rows):
        yr = yb + (i + 0.5) * ROW
        bold = r["code"] == "C13"
        ax.text(cx(0, 1), yr, r["code"], ha="center", va="center", fontproperties=fpb if bold else fp)
        ax.text(X[2] + 0.05, yr, r["method"], ha="left", va="center", fontproperties=fpb if bold else fp)
        for j, es in ((3, "CDFv2-test"), (5, "FSh-test")):
            isbest = abs(r[es + "|mean"] - best[es]) < 1e-12
            ax.text(cx(j, j + 1), yr, fmt_auc(r, es, best, md=False), ha="center", va="center", fontproperties=fpb if isbest else fp)
            ax.text(cx(j + 1, j + 2), yr, fmt_delta(r, es), ha="center", va="center", fontproperties=fp)
    for g, idx in groups.items():
        ym = yb + (idx[0] + idx[-1] + 1) / 2 * ROW
        ax.text(cx(1, 2), ym, rows[idx[0]]["model"], ha="center", va="center", fontproperties=fp, linespacing=1.15)
    lb = max(groups["base"]); line(0, TOT, yb + (lb + 1) * ROW, 0.5)
    yend = yb + len(rows) * ROW + 0.01
    ax.plot([X[3], X[3]], [y0, yend], color="k", lw=0.5)
    line(0, TOT, yend, 1.1)
    fig.savefig(png, dpi=400, bbox_inches="tight", pad_inches=0.03); fig.savefig(pdf, bbox_inches="tight", pad_inches=0.03); plt.close(fig)


def fit_check(rows, best):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    fig = plt.figure(figsize=(1, 1), dpi=720); r_ = fig.canvas.get_renderer()
    fam = ["Liberation Serif", "Noto Serif CJK KR", "DejaVu Sans"]
    def w_cm(s, bold=False):
        return r_.get_text_width_height_descent(s, FontProperties(family=fam, size=8, weight="bold" if bold else "normal"), ismath=False)[0] / 720 * 2.54
    issues = []
    for r in rows:
        cells = [(0, r["code"], r["code"] == "C13"), (2, r["method"], r["code"] == "C13")] + [(1, ln, False) for ln in r["model"].split("\n")]
        cells += [(j, fmt_auc(r, es, best, md=False), True) for j, es in ((3, "CDFv2-test"), (5, "FSh-test"))] + [(j + 1, fmt_delta(r, es), False) for j, es in ((3, "CDFv2-test"), (5, "FSh-test"))]
        for j, s, b in cells:
            if w_cm(s, b) > WIDTHS[j] - 0.2: issues.append(f"{r['code']} col {j}: '{s}' {w_cm(s, b):.2f} cm > {WIDTHS[j] - 0.2:.2f} cm")
    plt.close(fig)
    return issues


def main():
    rows, best = load()
    issues = fit_check(rows, best)
    print(f"[fit] {len(issues)} cell(s) wider than their column" + "".join(f"\n  ! {s}" for s in issues))
    md = markdown(rows, best)
    os.makedirs("results/summary", exist_ok=True)
    pd.DataFrame([{"code": r["code"], "model": r["model"].replace("\n", " "), "method": r["method"],
                   **{f"{lab}_{k}": r[f"{es}|{k}"] for es, lab, _ in SETS for k in ("mean", "sd", "delta")}} for r in rows]
                 ).rename(columns=lambda c: c.replace("Celeb-DF v2", "cdfv2").replace("FaceShifter", "fsh")).to_csv("results/summary/table_comparison.csv", index=False, float_format="%.6f")
    open("docs/13_model_method_comparison.md", "w", encoding="utf-8").write(
        "# 13. Comparison of Models and Configurations\n\n> Generated by `scripts/table_comparison.py` from `results/figures/fig1_data.csv` alone. Word table: `results/paper/table_comparison.docx`, "
        "preview: `results/figures/table_comparison.png`, data: `results/summary/table_comparison.csv`.\n\n" + md + "\n")
    try:
        docx(rows, best, "results/paper/table_comparison.docx")
    except ImportError as e:                                   # the Word helpers (build_ksiis_docx, python-docx) are optional
        print(f"[skip] Word table not written ({e})")
    preview(rows, best, "results/figures/table_comparison.png", "results/figures/table_comparison.pdf")
    print(md)


if __name__ == "__main__":
    main()
