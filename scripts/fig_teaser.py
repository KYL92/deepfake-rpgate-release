#!/usr/bin/env python
"""Figure 1 (representative figure) of the KSIIS paper.
(a) two-stream pipeline drawn with real sample images and 3-D feature tensors, (b) test-time interventions, (c) frame AUC.

Every coordinate comes from one layout spec (row centre lines, uniform gaps computed to fill the row, common caption
baselines, shared left/right edges), built as a list of primitives that are rendered twice:
  matplotlib  -> results/figures/fig_teaser.{png,pdf}  (paper)          fig_teaser_numbered.png (guide, numbered markers)
                 results/figures/fig_teaser_panel_{b,c}.png (crops used on guide slide 3)
  python-pptx -> results/paper/fig_teaser.pptx: slide 1 = editable figure (x1.7 on a 16:9 slide), slides 2-3 = guide
A layout QA (overlaps between groups, arrows crossing elements, margins, alignment table, tightest gaps) is written to
results/figures/fig_teaser_qa.txt. The element/flow guide (slides 2-3 and docs/figure1_guide.md) is produced by
scripts/fig_teaser_guide.py, called from main().
Notation follows eq. (1) of the manuscript: F (RGB feature map), H (HF feature map), φ_k, P̃_k, T, GAP.
Assets: scripts/fig_teaser_assets.py (C13 seed-0 inference); with --plain also scripts/fig_prior_assets.py (outlines, greyscale masks). Numbers: teaser_assets/numbers.json, results/summary/stats_primary.csv.
Usage: .venv/bin/python scripts/fig_teaser.py
"""
import json, os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
A = "results/figures/teaser_assets"; FIGDIR = "results/figures"; OUT_PPTX = "results/paper/fig_teaser.pptx"
JOURNAL = "--journal" in sys.argv   # Applied Sciences analysis-paper wording; writes only results/paper/applsci/figures/fig1_overview.*
PLAIN = "--plain" in sys.argv       # with --journal: no condition codes, written to results/paper/biomimetics_v2/figures
N = json.load(open(f"{A}/numbers.json"))
_ST = pd.read_csv("results/summary/stats_primary.csv")
def _p1(es):
    return _ST[(_ST.pair == "P1") & (_ST.eval_set == es) & (_ST.level == "frame")].iloc[0]
_C, _F = _p1("CDFv2-test"), _p1("FSh-test")
NUM = dict(cdf_c01=float(_C.mean_B), cdf_c13=float(_C.mean_A), cdf_d=float(_C.delta), cdf_holm=float(_C.p_holm),
           fsh_c01=float(_F.mean_B), fsh_c13=float(_F.mean_A), fsh_d=float(_F.delta), fsh_p=float(_F.p_boot),
           ko_all=float(N["delta_auc_cdf"]["ko:all"]), occ_mouth=float(N["delta_auc_cdf"]["occ-blur:mouth"]), p_fake=float(N["ff_sample"]["p_fake"]))
def sgn(v): return ("−" if v < 0 else "+") + f"{abs(v):.3f}"

# ---------------------------------------------------------------- style
SERIF_MPL, SERIF_PPT = "Liberation Serif", "Times New Roman"       # metric-compatible: preview fit == PowerPoint fit
INK, MUTED, DARK, EDGE, ACC, BLUE, LIGHT = "000000", "4A4A4A", "555555", "000000", "C0392B", "2F6DB5", "888888"
RGB_F, HF_F, GREY, WHITE = "EAF1FA", "FDEEE0", "F2F2F2", "FFFFFF"
CUBE_C = {"front": "F6F6F6", "top": "E4E4E4", "side": "CFCFCF"}
C_CONV, C_BN, C_RELU, MARK = "F5CBA7", "F9E79F", "AED6F1", "23395B"
SUBS, SUB_DY, SUP_DY = 0.66, 0.25, -0.30     # PowerPoint renders sub/superscript at ~2/3 size, baseline -25 % / +30 %
def hx(c): return "#" + c
def pitch(size): return 1.15 * size / 72     # single line spacing of Times New Roman / Liberation Serif (inches)

# ---------------------------------------------------------------- layout constants (inches, y grows downward)
W, H = 7.2, 3.6
X0, R = 1.12, 5.22            # stream rows: shared left edge; right edge of panel (a) (classifier, GAP, inset)
XB, RB = 5.47, 7.10           # panels (b), (c): shared left edge, right limit
DIV_X = (R + XB) / 2
RGB_Y, HF_Y = 0.84, 2.02      # row centre lines (front faces of all row elements are centred on them)
Y_CAP = 3.425                 # caption centre line of the bottom row; also the tick labels of panel (c)
CAP_GAP = 0.02                # image bottom -> top of its caption line box
S_IN = 0.80                                           # input crop
TR_RGB, CU_F = (0.92, 0.80, 0.46), (0.28, 0.28, 0.28)   # trapezoid (w, h_left, h_right); cube (w, h, depth)
GAP_W, GAP_H, CLS_W, CLS_H = 0.30, 0.26, 0.86, 0.46
ST_S, ST_OFF, ST_N = 0.46, 0.04, 3                    # SRM residual stack (size, offset, copies)
TR_HF, CU_H, NODE_R, GATED = (0.52, 0.56, 0.34), (0.26, 0.26, 0.16), 0.11, 0.50
TR_T, CU_T = (0.42, 0.44, 0.28), (0.20, 0.20, 0.12)
OV, SP, SG = 0.60, 0.32, 0.05                         # overlay size, prior-map size, prior-map gap
INSET_W, TS = 1.12, 0.62                              # conv-block inset width, panel (b) thumbnail size
BAR_H, BAR_GAP, BAR_LEN, BMIN, BMAX = 0.12, 0.03, 0.95, 0.5, 0.8
YT = 0.0                      # top of the rendered area (raised when the panel titles are dropped)
PRIOR_FILES = [("band", "prior_band.png"), ("eyes", "prior_eyes.png"), ("nose", "prior_nose.png"), ("mouth", "prior_mouth.png"), ("skin", "prior_skin.png")]

# ---------------------------------------------------------------- text measurement (rich text: [(text, style, colour)])
_MFIG = plt.figure(figsize=(1, 1), dpi=720); _MR = _MFIG.canvas.get_renderer()
def fprop(size, bold=False, italic=False):
    return FontProperties(family=[SERIF_MPL, "DejaVu Serif"], size=size, weight="bold" if bold else "normal", style="italic" if italic else "normal")
def segs_of(t):
    if isinstance(t, str): return [(t, "", None)]
    return [(s[0], s[1] if len(s) > 1 else "", s[2] if len(s) > 2 else None) for s in t]
def tok(st): return set(st.replace("+", " ").split())          # style tokens: b, i, sub, sup (e.g. "b+sub")
def seg_size(size, st): return size * (SUBS if tok(st) & {"sub", "sup"} else 1.0)
def seg_width(t, size, st, bold):
    w, _, _ = _MR.get_text_width_height_descent(t, fprop(seg_size(size, st), bold or "b" in tok(st), "i" in tok(st)), ismath=False)
    return w / 720
def measure(segs, size, bold=False):
    """(width, ascent, descent) in inches; ascent/descent from 'lp' at the main size (matplotlib va='center' convention)."""
    segs = segs_of(segs)
    w = sum(seg_width(t, size, st, bold) for t, st, _ in segs)
    _, h, d = _MR.get_text_width_height_descent("lp", fprop(size, bold), ismath=False)
    return w, (h - d) / 720, d / 720
def plain(segs): return "".join(t for t, _, _ in segs_of(segs))


# ---------------------------------------------------------------- primitives
def build(numbered=False):
    """Return (primitives, anchors, meta). Primitive kinds: img, poly, rbox, ellipse, text, path, rect, marker."""
    pr, anch = [], {}
    def P(kind, grp, **kw):
        d = dict(kind=kind, grp=grp, **kw); pr.append(d); return d
    def text(grp, x, y, segs, size, bold=False, ha="center", color=INK, inside=None):
        return P("text", grp, x=x, y=y, segs=segs_of(segs), size=size, bold=bold, ha=ha, color=color, inside=inside)
    def img(grp, x, y, s, f, border=True):
        return P("img", grp, x=x, y=y, w=s, h=s, f=f, border=border)
    def captions(grp, cx, y_first, lines, size, color=INK):
        for i, ln in enumerate(lines): text(grp, cx, y_first + i * pitch(size), ln, size, color=color)
    def path(grp, pts, head=True, dash=False, color=INK, lw=0.8, ends=()):
        return P("path", grp, pts=[tuple(p) for p in pts], head=head, dash=dash, color=color, lw=lw, ends=set(ends) | {grp})
    def rect(grp, x, y, w, h, fill):
        return P("rect", grp, x=x, y=y, w=w, h=h, fill=fill)
    def rbox(grp, x, y, w, h, fill, label=None, size=7.0, bold=False, tcolor=INK, edge=EDGE, lw=0.8, dash=False, rad=0.05):
        return P("rbox", grp, x=x, y=y, w=w, h=h, fill=fill, edge=edge, lw=lw, dash=dash, rad=rad, lines=[segs_of(label)] if label else None, size=size, bold=bold, tcolor=tcolor)
    def ellipse(grp, cx, cy, w, h, fill=None, edge=EDGE, lw=0.8, dash=False):
        return P("ellipse", grp, cx=cx, cy=cy, w=w, h=h, fill=fill, edge=edge, lw=lw, dash=dash)
    def trap(grp, x, cy, w, hl, hr, fill, label, size):
        c = (hl + 2 * hr) / (3 * (hl + hr))          # horizontal centroid -> visual centre of a tapered block
        pts = [(x, cy - hl / 2), (x + w, cy - hr / 2), (x + w, cy + hr / 2), (x, cy + hl / 2)]
        anch[grp] = dict(x0=x, x1=x + w, y0=cy - hl / 2, y1=cy + hl / 2, cy=cy)
        return P("poly", grp, pts=pts, fill=fill, edge=EDGE, lw=0.8, lines=[segs_of(label)], size=size, tcx=x + c * w, tcy=cy, cfrac=c)
    def cube(grp, x, cy, w, h, d, label, size, label_y):
        y = cy - h / 2; dx, dy = 0.55 * d, 0.45 * d
        front = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
        top = [(x, y), (x + dx, y - dy), (x + w + dx, y - dy), (x + w, y)]
        side = [(x + w, y), (x + w + dx, y - dy), (x + w + dx, y + h - dy), (x + w, y + h)]
        for pts, key in ((side, "side"), (top, "top"), (front, "front")):
            P("poly", grp, pts=pts, fill=CUBE_C[key], edge=EDGE, lw=0.5, lines=None)
        text(grp, x + (w + dx) / 2, label_y, label, size)
        anch[grp] = dict(x0=x, x1=x + w + dx, y0=y - dy, y1=y + h, cy=cy)
        return x + w + dx
    def node(grp, cx, cy, r):          # ⊙ drawn geometrically (circle + centre dot): no font dependency in PowerPoint
        ellipse(grp, cx, cy, 2 * r, 2 * r, fill=WHITE, lw=0.8)
        ellipse(grp, cx, cy, 0.045, 0.045, fill=INK, edge=None, lw=0)
        anch[grp] = dict(x0=cx - r, x1=cx + r, y0=cy - r, y1=cy + r, cy=cy)

    # ---------------- (a) titles and input
    text("title_a", 0.10, 0.15, ("(a) RP-Gate: two-stream detector with region-weighted HF features" if JOURNAL else "(a) Two-stream detector with region-prior gating"), 7.5, bold=True, ha="left")
    in_cy = (RGB_Y + HF_Y) / 2; in_x, in_y = 0.10, in_cy - S_IN / 2
    img("input", in_x, in_y, S_IN, "input.png"); anch["input"] = dict(x0=in_x, x1=in_x + S_IN, y0=in_y, y1=in_y + S_IN, cy=in_cy)
    captions("input", in_x + S_IN / 2, in_y + S_IN + CAP_GAP + pitch(6.5) / 2, ["Input face crop", "256×256×3"], 6.5)

    # ---------------- HF row: element widths -> one uniform gap that makes the row end exactly at R
    ext = lambda c: c[0] + 0.55 * c[2]
    widths = [ST_S + (ST_N - 1) * ST_OFF, TR_HF[0], ext(CU_H), 2 * NODE_R, GATED, TR_T[0], ext(CU_T), GAP_W]
    g = (R - X0 - sum(widths)) / (len(widths) - 1)
    xs = [X0]
    for w_ in widths[:-1]: xs.append(xs[-1] + w_ + g)
    x_st, x_trh, x_cuh, x_node, x_gat, x_trt, x_cut, x_gap2 = xs
    node_cx = x_node + NODE_R
    label_y_hf = min(HF_Y - CU_H[1] / 2 - 0.45 * CU_H[2], HF_Y - CU_T[1] / 2 - 0.45 * CU_T[2]) - 0.075   # common baseline
    # RGB row (same gap)
    x_cuf = X0 + TR_RGB[0] + g; x_gap1 = x_cuf + ext(CU_F) + g; x_cls = R - CLS_W
    label_y_rgb = RGB_Y - CU_F[1] / 2 - 0.45 * CU_F[2] - 0.075

    # row labels sit 0.10 above the top of their row
    text("lbl_rgb", X0, RGB_Y - TR_RGB[1] / 2 - 0.10, "RGB stream", 6.5, bold=True, ha="left", color=DARK)
    hf_top = min(HF_Y - ST_S / 2 - (ST_N - 1) * ST_OFF, label_y_hf - 0.045, HF_Y - TR_HF[1] / 2)
    text("lbl_hf", X0, hf_top - 0.10, "HF stream", 6.5, bold=True, ha="left", color=DARK)

    # ---------------- RGB row
    trap("enc_rgb", X0, RGB_Y, *TR_RGB, fill=RGB_F, label="EfficientNet-B4", size=7.0)
    xr_cuf = cube("cube_f", x_cuf, RGB_Y, *CU_F, label=[("F", "i"), ("  8×8×1792", "")], size=6.0, label_y=label_y_rgb)
    rbox("gap1", x_gap1, RGB_Y - GAP_H / 2, GAP_W, GAP_H, GREY, "GAP", 6.3); anch["gap1"] = dict(x0=x_gap1, x1=x_gap1 + GAP_W, y0=RGB_Y - GAP_H / 2, y1=RGB_Y + GAP_H / 2, cy=RGB_Y)
    rbox("cls", x_cls, RGB_Y - CLS_H / 2, CLS_W, CLS_H, GREY, "Concat · Linear", 7.0); anch["cls"] = dict(x0=x_cls, x1=R, y0=RGB_Y - CLS_H / 2, y1=RGB_Y + CLS_H / 2, cy=RGB_Y)
    out_y = RGB_Y - CLS_H / 2 - 0.21
    text("out", x_cls + CLS_W / 2, out_y, f"Fake (score {NUM['p_fake']:.2f})", 7.0, bold=True, color=ACC)   # "p" is kept for p-values in (c)
    text("vec_rgb", (x_gap1 + GAP_W + x_cls) / 2, RGB_Y - 0.085, "1792-d", 6.5)
    fx = 1.00
    path("fork", [(in_x + S_IN, in_cy), (fx, in_cy), (fx, RGB_Y), (X0, RGB_Y)], ends=("input", "enc_rgb"))
    path("fork", [(in_x + S_IN, in_cy), (fx, in_cy), (fx, HF_Y), (X0, HF_Y)], ends=("input", "srm"))
    path("a_r1", [(X0 + TR_RGB[0], RGB_Y), (x_cuf, RGB_Y)], ends=("enc_rgb", "cube_f"))
    path("a_r2", [(xr_cuf, RGB_Y), (x_gap1, RGB_Y)], ends=("cube_f", "gap1"))
    path("a_r3", [(x_gap1 + GAP_W, RGB_Y), (x_cls, RGB_Y)], ends=("gap1", "cls"))
    path("a_out", [(x_cls + CLS_W / 2, RGB_Y - CLS_H / 2), (x_cls + CLS_W / 2, out_y + 0.07)], ends=("cls", "out"))

    # ---------------- HF row
    st_y = HF_Y - ST_S / 2
    for j in range(ST_N - 1, -1, -1): img("srm", x_st + j * ST_OFF, st_y - j * ST_OFF, ST_S, "srm.png")
    anch["srm"] = dict(x0=x_st, x1=x_st + ST_S + (ST_N - 1) * ST_OFF, y0=st_y - (ST_N - 1) * ST_OFF, y1=st_y + ST_S, cy=st_y + ST_S / 2)
    trap("enc_hf", x_trh, HF_Y, *TR_HF, fill=HF_F, label="HF CNN", size=6.8)
    xr_cuh = cube("cube_h", x_cuh, HF_Y, *CU_H, label=[("H", "i"), ("  32×32×56", "")], size=6.0, label_y=label_y_hf)
    node("gate", node_cx, HF_Y, NODE_R)
    img("gated", x_gat, HF_Y - GATED / 2, GATED, "hfterm.png"); anch["gated"] = dict(x0=x_gat, x1=x_gat + GATED, y0=HF_Y - GATED / 2, y1=HF_Y + GATED / 2, cy=HF_Y)
    trap("fusion", x_trt, HF_Y, *TR_T, fill=HF_F, label="Fusion T", size=6.3)
    xr_cut = cube("cube_t", x_cut, HF_Y, *CU_T, label="8×8×128", size=6.0, label_y=label_y_hf)
    rbox("gap2", x_gap2, HF_Y - GAP_H / 2, GAP_W, GAP_H, GREY, "GAP", 6.3); anch["gap2"] = dict(x0=x_gap2, x1=x_gap2 + GAP_W, y0=HF_Y - GAP_H / 2, y1=HF_Y + GAP_H / 2, cy=HF_Y)
    y_cap_hf = max(st_y + ST_S, HF_Y + GATED / 2) + CAP_GAP + pitch(6.5) / 2       # common caption baseline of the HF row
    captions("srm", (anch["srm"]["x0"] + anch["srm"]["x1"]) / 2, y_cap_hf, ["SRM residual", "(9 channels)"], 6.5)
    formula = [("Σ", ""), ("k", "sub"), (" ", ""), ("M", "i"), ("k", "sub"), (" ⊙ φ", ""), ("k", "sub"), ("(", ""), ("H", "i"), (")", "")] if PLAIN else \
              [("Σ", ""), ("k", "sub"), (" P̃", ""), ("k", "sub"), (" ⊙ φ", ""), ("k", "sub"), ("(", ""), ("H", "i"), (")", "")]
    captions("gated", x_gat + GATED / 2, y_cap_hf, ["Gated HF map", formula], 6.5)
    path("a_h1", [(anch["srm"]["x1"], HF_Y), (x_trh, HF_Y)], ends=("srm", "enc_hf"))
    path("a_h2", [(x_trh + TR_HF[0], HF_Y), (x_cuh, HF_Y)], ends=("enc_hf", "cube_h"))
    path("a_h3", [(xr_cuh, HF_Y), (node_cx - NODE_R, HF_Y)], ends=("cube_h", "gate"))
    path("a_h4", [(node_cx + NODE_R, HF_Y), (x_gat, HF_Y)], ends=("gate", "gated"))
    path("a_h5", [(x_gat + GATED, HF_Y), (x_trt, HF_Y)], ends=("gated", "fusion"))
    path("a_h6", [(x_trt + TR_T[0], HF_Y), (x_cut, HF_Y)], ends=("fusion", "cube_t"))
    path("a_h7", [(xr_cut, HF_Y), (x_gap2, HF_Y)], ends=("cube_t", "gap2"))
    gx = x_gap2 + GAP_W / 2
    path("a_t", [(gx, HF_Y - GAP_H / 2), (gx, RGB_Y + CLS_H / 2)], ends=("gap2", "cls"))
    text("vec_t", gx - 0.05, (HF_Y - GAP_H / 2 + RGB_Y + CLS_H / 2) / 2, "128-d", 6.5, ha="right")

    # ---------------- bottom row: region prior (overlay + 5 maps centred under the gate) and the conv-block inset
    ov_bottom = Y_CAP - CAP_GAP - pitch(6.3) / 2; ov_y = ov_bottom - OV
    lbl_pr_y = ov_y - 0.10
    text("lbl_pr", X0, lbl_pr_y, ([("Region masks M", "b"), ("k", "b+sub"), ("   (template, k = 1…5)", "", MUTED)] if PLAIN else [("Region prior P̃", "b"), ("k", "b+sub"), ("   (template, k = 1…5)", "", MUTED)]), 6.5, ha="left", color=DARK)
    img("overlay", X0, ov_y, OV, "prior_outline.png" if PLAIN else "prior_overlay.png"); anch["overlay"] = dict(x0=X0, x1=X0 + OV, y0=ov_y, y1=ov_bottom, cy=ov_y + OV / 2)
    text("overlay", X0 + OV / 2, Y_CAP, ([("Region outlines", "")] if PLAIN else [("P̃", ""), ("k", "sub"), (" on the face", "")]), 6.3)
    strip_w = 5 * SP + 4 * SG; sx0 = node_cx - strip_w / 2; sp_y = ov_bottom - SP
    for i, (k, f) in enumerate([(k, f"mask_{k}.png") for k, _ in PRIOR_FILES] if PLAIN else PRIOR_FILES):
        xx = sx0 + i * (SP + SG); img("strip", xx, sp_y, SP, f); text("strip", xx + SP / 2, Y_CAP, k, 6.3)
    anch["strip"] = dict(x0=sx0, x1=sx0 + strip_w, y0=sp_y, y1=ov_bottom, cy=sp_y + SP / 2)
    yb = sp_y - 0.075
    path("strip", [(sx0, yb + 0.04), (sx0, yb), (sx0 + strip_w, yb), (sx0 + strip_w, yb + 0.04)], head=False, lw=0.7)
    path("a_pr", [(node_cx, yb), (node_cx, HF_Y + NODE_R)], ends=("strip", "gate"))
    path("a_ov", [(X0 + OV, sp_y + SP / 2), (sx0, sp_y + SP / 2)], ends=("overlay", "strip"))
    # inset: top aligned with the row-label line box, bottom with the caption line box, right edge = R
    _, asc, desc = measure("Region prior", 6.5, True)
    iy0, iy1 = lbl_pr_y - (asc + desc) / 2, Y_CAP + (asc + desc) / 2
    ix0 = R - INSET_W
    rbox("inset", ix0, iy0, INSET_W, iy1 - iy0, WHITE, edge=LIGHT, lw=0.6, dash=True, rad=0.04)
    anch["inset"] = dict(x0=ix0, x1=R, y0=iy0, y1=iy1, cy=(iy0 + iy1) / 2)
    pad, bw_gap = 0.07, 0.07; bw = (INSET_W - 2 * pad - 2 * bw_gap) / 3
    block = 0.09 + 0.06 + 0.18 + 0.08 + 2 * pitch(5.8) + 0.09          # title, strip, 3 text lines
    t0 = iy0 + ((iy1 - iy0) - block) / 2
    inside = (ix0, iy0, R, iy1)
    text("inset", ix0 + pad, t0 + 0.045, "Conv block (3×3)", 6.3, bold=True, ha="left", inside=inside)
    by = t0 + 0.15
    for j, (lab, col) in enumerate([("Conv", C_CONV), ("BN", C_BN), ("ReLU", C_RELU)]):
        xx = ix0 + pad + j * (bw + bw_gap)
        rbox("inset", xx, by, bw, 0.18, col, lab, 5.8, lw=0.5, rad=0.03)
        if j < 2: path("inset", [(xx + bw, by + 0.09), (xx + bw + bw_gap, by + 0.09)], lw=0.6)
    for j, ln in enumerate(["HF CNN: ×4, stride 1·2·2·2", "16 → 32 → 48 → 56 ch", "Fusion T: ×2, stride 2, 128 ch"]):
        text("inset", ix0 + pad, by + 0.18 + 0.08 + 0.045 + j * pitch(5.8), ln, 5.8, ha="left", inside=inside)
    lx = x_trt + TR_T[0] / 2
    path("leader", [(lx, HF_Y + TR_T[1] / 2), (lx, iy0)], head=False, dash=True, color=LIGHT, lw=0.6, ends=("fusion", "inset"))

    # ---------------- (b) interventions
    path("divider", [(DIV_X, 0.08), (DIV_X, H - 0.08)], head=False, color="BBBBBB", lw=0.6)
    text("title_b", XB, 0.15, ("(b) Test-time interventions" if PLAIN else "(b) Test-time intervention on C13"), 7.5, bold=True, ha="left")
    text("title_b", XB, 0.29, "Celeb-DF v2, mean of 3 seeds", 6.3, ha="left", color=MUTED)
    rows_b = (("cdf0", 0.42, "cdf_input.png", ["HF stream", "knocked out"], NUM["ko_all"], INK),
              ("cdf1", 1.16, "cdf_mouth_blur.png", ["Mouth region", "occluded (blur)"], NUM["occ_mouth"], ACC))
    for grp, y0, f, lines, v, col in rows_b:
        img(grp, XB, y0, TS, f); anch[grp] = dict(x0=XB, x1=XB + TS, y0=y0, y1=y0 + TS, cy=y0 + TS / 2)
        cy, tx = y0 + TS / 2, XB + TS + 0.08
        text(grp + "_t", tx, cy - 0.135, lines[0], 6.8, ha="left"); text(grp + "_t", tx, cy - 0.135 + pitch(6.8), lines[1], 6.8, ha="left")
        text(grp + "_t", tx, cy + 0.135, "ΔAUC " + sgn(v), 7.3, bold=True, ha="left", color=col)
    rbox("cdf0", XB + 0.03, 0.42 + 0.03, 0.34, 0.14, WHITE, "HF off", 6.0, bold=True, tcolor=ACC, edge=ACC, lw=0.7, rad=0.03)
    mb = N["cdf_sample"].get("mouth_bbox")
    if mb:
        fx0, fy0, fx1, fy1 = mb; ty = 1.16
        ellipse("cdf1", XB + (fx0 + fx1) / 2 * TS, ty + (fy0 + fy1) / 2 * TS, (fx1 - fx0) * TS * 1.35, (fy1 - fy0) * TS * 1.7, fill=None, edge=ACC, lw=0.8, dash=True)

    # ---------------- (c) frame AUC, built bottom-up from the shared caption line
    ax_y = Y_CAP - 0.085
    bxv = lambda v: XB + BAR_LEN * (v - BMIN) / (BMAX - BMIN)
    def group(grp, y_bottom, label, dline, v01, v13):
        yl = y_bottom - (0.105 + 0.07 + 2 * BAR_H + BAR_GAP)
        text(grp, XB, yl, label, 6.3, ha="left", color=MUTED); text(grp, XB, yl + 0.105, dline, 5.8, ha="left", color=MUTED)
        for k, (v, col, lab) in enumerate(((v01, DARK, "RGB baseline" if PLAIN else "C01 (RGB only)"), (v13, "eb6834" if JOURNAL else BLUE, "RP-Gate" if PLAIN else "C13 (RP-Gate)" if JOURNAL else "C13 (proposed)"))):
            y = yl + 0.175 + k * (BAR_H + BAR_GAP)
            rect(f"{grp}_bar{k}", XB, y, bxv(v) - XB, BAR_H, col)
            text(f"{grp}_val{k}", bxv(v) + 0.04, y + BAR_H / 2, f"{v:.3f}  {lab}", 6.0, ha="left")
        return yl
    yl2 = group("fsh", ax_y - 0.045, "FaceShifter (unseen manipulation)", f"ΔAUC {sgn(NUM['fsh_d'])}, p = {NUM['fsh_p']:.3f}", NUM["fsh_c01"], NUM["fsh_c13"])
    yl1 = group("cdf", yl2 - 0.045 - 0.10, "Celeb-DF v2 (cross-dataset)", f"ΔAUC {sgn(NUM['cdf_d'])}, Holm-corrected p = {NUM['cdf_holm']:.3f}", NUM["cdf_c01"], NUM["cdf_c13"])
    text("title_c", XB, yl1 - 0.17, "(c) Frame AUC (FF++ c23 training)", 7.5, bold=True, ha="left")
    path("axis", [(XB, ax_y), (bxv(BMAX), ax_y)], head=False, color=MUTED, lw=0.6)
    for v in (0.5, 0.6, 0.7, 0.8):
        path("axis", [(bxv(v), ax_y), (bxv(v), ax_y + 0.03)], head=False, color=MUTED, lw=0.6)
        text("axis", bxv(v), Y_CAP, f"{v:.1f}", 5.8, color=MUTED)

    # ---------------- numbered markers (guide version only)
    marks = [(1, "input", in_x + 0.085, in_y + 0.085), (2, "enc_rgb", X0 + 0.10, RGB_Y - TR_RGB[1] / 2 + 0.12),
             (3, "gap1", x_gap1 + GAP_W / 2, RGB_Y - GAP_H / 2 - 0.095), (4, "srm", x_st + 0.085, st_y + 0.085),
             (5, "enc_hf", x_trh + 0.09, HF_Y - TR_HF[1] / 2 + 0.11), (6, "overlay", X0 + 0.085, ov_y + 0.085),
             (7, "gated", x_gat + 0.085, HF_Y - GATED / 2 + 0.085), (8, "fusion", x_trt + 0.07, label_y_hf),
             (9, "cls", x_cls + 0.09, RGB_Y - CLS_H / 2 + 0.085), (10, "inset", R, iy0)]
    if numbered:
        for num, grp, cx, cy in marks: P("marker", grp, cx=cx, cy=cy, r=0.085, num=num)
    meta = dict(gap=g, node_cx=node_cx, y_cap_hf=y_cap_hf, label_y_hf=label_y_hf, label_y_rgb=label_y_rgb, ov_y=ov_y, sp_y=sp_y,
                inset=(ix0, iy0, R, iy1), panel_b=(DIV_X + 0.04, 0.37, W - 0.02, 1.16 + TS + 0.05), panel_c=(DIV_X + 0.04, yl1 - 0.07, W - 0.02, Y_CAP + 0.07))   # crops below the panel titles
    if PLAIN:   # architecture only: panels (b), (c) and the in-figure titles are left to Figure 2 / Table 2 and the caption
        pr = [p for p in pr if p["grp"] not in ("divider", "title_a", "title_b", "title_c", "axis") and not p["grp"].startswith(("cdf", "fsh"))]
    return pr, anch, meta


# ---------------------------------------------------------------- geometry helpers for QA
def text_box(p):
    w, asc, desc = measure(p["segs"], p["size"], p["bold"])
    x0 = p["x"] if p["ha"] == "left" else (p["x"] - w / 2 if p["ha"] == "center" else p["x"] - w)
    base = p["y"] + (asc - desc) / 2
    return (x0, base - asc, x0 + w, base + desc)
def boxes_of(p):
    k = p["kind"]
    if k in ("img", "rbox", "rect"): yield ("shape", (p["x"], p["y"], p["x"] + p["w"], p["y"] + p["h"]))
    elif k == "poly":
        xs, ys = zip(*p["pts"]); yield ("shape", (min(xs), min(ys), max(xs), max(ys)))
    elif k == "ellipse": yield ("shape", (p["cx"] - p["w"] / 2, p["cy"] - p["h"] / 2, p["cx"] + p["w"] / 2, p["cy"] + p["h"] / 2))
    elif k == "marker": yield ("shape", (p["cx"] - p["r"], p["cy"] - p["r"], p["cx"] + p["r"], p["cy"] + p["r"]))
    elif k == "text": yield ("text", text_box(p))
    if k in ("poly", "rbox") and p.get("lines"):
        for ln in p["lines"]:
            w, asc, desc = measure(ln, p["size"], p.get("bold", False))
            cx = p.get("tcx", p.get("x", 0) + p.get("w", 0) / 2); cy = p.get("tcy", p.get("y", 0) + p.get("h", 0) / 2)
            yield ("text", (cx - w / 2, cy - (asc + desc) / 2, cx + w / 2, cy + (asc + desc) / 2))
def overlap(a, b, tol=0.0):
    return a[0] < b[2] - tol and b[0] < a[2] - tol and a[1] < b[3] - tol and b[1] < a[3] - tol
def gapdist(a, b):
    dx = max(b[0] - a[2], a[0] - b[2], 0.0); dy = max(b[1] - a[3], a[1] - b[3], 0.0); return (dx * dx + dy * dy) ** 0.5
def seg_hits_box(p0, p1, b):
    (x0, y0), (x1, y1) = p0, p1; t0, t1 = 0.0, 1.0; dx, dy = x1 - x0, y1 - y0
    for pp, qq in ((-dx, x0 - b[0]), (dx, b[2] - x0), (-dy, y0 - b[1]), (dy, b[3] - y0)):
        if abs(pp) < 1e-12:
            if qq < 0: return False
        else:
            t = qq / pp
            if pp < 0: t0 = max(t0, t)
            else: t1 = min(t1, t)
            if t0 > t1: return False
    return True
def seg_cross(a0, a1, b0, b1):
    def orient(p, q, r): return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    o1, o2, o3, o4 = orient(a0, a1, b0), orient(a0, a1, b1), orient(b0, b1, a0), orient(b0, b1, a1)
    return (o1 * o2 < -1e-12) and (o3 * o4 < -1e-12)


def qa(prims, anch, meta, label):
    solids = [(p, kind, bb) for p in prims for kind, bb in boxes_of(p)]
    issues, gaps = [], []
    for i in range(len(solids)):
        for j in range(i + 1, len(solids)):
            (p, ka, a), (q, kb, b) = solids[i], solids[j]
            if p["grp"] == q["grp"]: continue
            if overlap(a, b, 0.002): issues.append(f"overlap: {p['grp']}({ka}) x {q['grp']}({kb})  {tuple(round(v, 3) for v in a)} / {tuple(round(v, 3) for v in b)}")
            else: gaps.append((gapdist(a, b), p["grp"], q["grp"]))
    paths = [p for p in prims if p["kind"] == "path"]
    for p in paths:
        pts = p["pts"]
        L = [np.hypot(pts[k + 1][0] - pts[k][0], pts[k + 1][1] - pts[k][1]) for k in range(len(pts) - 1)]
        if p["head"] and L[-1] < 0.06: issues.append(f"arrow too short for its head: {p['grp']} last segment {L[-1]:.3f}")
        for q, kq, b in solids:
            if q["grp"] in p["ends"]: continue
            bb = (b[0] + 0.004, b[1] + 0.004, b[2] - 0.004, b[3] - 0.004)
            for k in range(len(pts) - 1):
                if seg_hits_box(pts[k], pts[k + 1], bb): issues.append(f"arrow {p['grp']} crosses {q['grp']}({kq})"); break
    for i in range(len(paths)):
        for j in range(i + 1, len(paths)):
            p, q = paths[i], paths[j]
            if p["grp"] == q["grp"]: continue
            for k in range(len(p["pts"]) - 1):
                for m in range(len(q["pts"]) - 1):
                    if seg_cross(p["pts"][k], p["pts"][k + 1], q["pts"][m], q["pts"][m + 1]): issues.append(f"paths cross: {p['grp']} x {q['grp']}")
    for p, k, b in solids:
        if b[0] < 0.04 or b[1] < 0.04 or b[2] > W - 0.04 or b[3] > H - 0.04: issues.append(f"margin: {p['grp']}({k}) {tuple(round(v, 3) for v in b)}")
        if p["kind"] == "text" and p.get("inside"):
            c = p["inside"]
            if b[0] < c[0] + 0.03 or b[2] > c[2] - 0.03 or b[1] < c[1] + 0.02 or b[3] > c[3] - 0.02: issues.append(f"text outside its container: {plain(p['segs'])}")
    gaps.sort()
    seen, tight = set(), []
    for d, a, b in gaps:
        key = tuple(sorted((a, b)))
        if key in seen: continue
        seen.add(key); tight.append((d, a, b))
        if len(tight) == 8: break
    rows = {"RGB row centre": ["enc_rgb", "cube_f", "gap1", "cls"], "HF row centre": ["srm", "enc_hf", "cube_h", "gate", "gated", "fusion", "cube_t", "gap2"]}
    lines = [f"== {label}: {len(issues)} issue(s)"] + [f"  ! {s}" for s in issues]
    for name, ids in rows.items():
        cys = [anch[i]["cy"] for i in ids]
        lines.append(f"  {name}: max |Δy| = {max(cys) - min(cys):.4f} in  ({', '.join(ids)})")
    hf = ["srm", "enc_hf", "cube_h", "gate", "gated", "fusion", "cube_t", "gap2"]
    gl = [anch[hf[k + 1]]["x0"] - anch[hf[k]]["x1"] for k in range(len(hf) - 1)]
    lines.append(f"  HF row gaps: {min(gl):.4f}–{max(gl):.4f} in (uniform = {meta['gap']:.4f})")
    lines.append(f"  right edges (cls, gap2, inset): {anch['cls']['x1']:.4f}, {anch['gap2']['x1']:.4f}, {anch['inset']['x1']:.4f}  (R = {R})")
    lines.append(f"  left edges (enc_rgb, srm, overlay): {anch['enc_rgb']['x0']:.4f}, {anch['srm']['x0']:.4f}, {anch['overlay']['x0']:.4f}  (X0 = {X0})")
    lines.append(f"  gate centre {meta['node_cx']:.4f} = prior strip centre {(anch['strip']['x0'] + anch['strip']['x1']) / 2:.4f}")
    lines.append(f"  bottom edges (overlay, strip): {anch['overlay']['y1']:.4f}, {anch['strip']['y1']:.4f}; caption line y = {Y_CAP} (bottom row, axis labels)")
    lines.append("  tightest gaps between different groups (in): " + "; ".join(f"{a}–{b} {d:.3f}" for d, a, b in tight))
    return issues, lines


# ---------------------------------------------------------------- matplotlib renderer
def render_mpl(prims, out_png, out_pdf=None, dpi=400):
    import matplotlib.image as mpimg
    from matplotlib.patches import Polygon, FancyBboxPatch, Ellipse, Rectangle
    fig = plt.figure(figsize=(W, H - YT), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    def rich(x, y, segs, size, bold, ha, color, z):
        w, asc, desc = measure(segs, size, bold)
        x0 = x if ha == "left" else (x - w / 2 if ha == "center" else x - w)
        base = y + (asc - desc) / 2
        for t, st, col in segs_of(segs):
            ts = tok(st); dy = SUB_DY * size / 72 if "sub" in ts else (SUP_DY * size / 72 if "sup" in ts else 0.0)
            ax.text(x0, base + dy, t, fontproperties=fprop(seg_size(size, st), bold or "b" in ts, "i" in ts), ha="left", va="baseline", color=hx(col or color), zorder=z)
            x0 += seg_width(t, size, st, bold)
    ls = lambda d: (0, (2, 1.5)) if d else "-"
    for z, p in enumerate(prims, start=1):
        k = p["kind"]
        if k == "img":
            ax.imshow(mpimg.imread(f"{A}/{p['f']}"), extent=(p["x"], p["x"] + p["w"], p["y"] + p["h"], p["y"]), aspect="auto", zorder=z)
            if p["border"]: ax.add_patch(Rectangle((p["x"], p["y"]), p["w"], p["h"], fill=False, edgecolor=hx(EDGE), lw=0.5, zorder=z))
        elif k == "poly":
            ax.add_patch(Polygon(p["pts"], closed=True, facecolor=hx(p["fill"]), edgecolor=hx(p["edge"]), lw=p["lw"], joinstyle="miter", zorder=z))
            for ln in p.get("lines") or []: rich(p["tcx"], p["tcy"], ln, p["size"], False, "center", INK, z + 0.5)
        elif k == "rbox":
            ax.add_patch(FancyBboxPatch((p["x"], p["y"]), p["w"], p["h"], boxstyle=f"round,pad=0,rounding_size={p['rad']}", facecolor=hx(p["fill"]) if p["fill"] else "none",
                                        edgecolor=hx(p["edge"]), lw=p["lw"], ls=ls(p["dash"]), zorder=z))
            for ln in p.get("lines") or []: rich(p["x"] + p["w"] / 2, p["y"] + p["h"] / 2, ln, p["size"], p["bold"], "center", p["tcolor"], z + 0.5)
        elif k == "ellipse":
            ax.add_patch(Ellipse((p["cx"], p["cy"]), p["w"], p["h"], facecolor=hx(p["fill"]) if p["fill"] else "none", edgecolor=hx(p["edge"]) if p["edge"] else "none",
                                 lw=p["lw"], ls=ls(p["dash"]), zorder=z))
        elif k == "rect":
            ax.add_patch(Rectangle((p["x"], p["y"]), p["w"], p["h"], facecolor=hx(p["fill"]), edgecolor="none", zorder=z))
        elif k == "text":
            rich(p["x"], p["y"], p["segs"], p["size"], p["bold"], p["ha"], p["color"], z)
        elif k == "path":
            xs, ys = zip(*p["pts"])
            if p["head"]:
                if len(xs) > 2: ax.plot(xs[:-1], ys[:-1], color=hx(p["color"]), lw=p["lw"], ls=ls(p["dash"]), solid_capstyle="projecting", solid_joinstyle="miter", zorder=z)
                ax.annotate("", xy=p["pts"][-1], xytext=p["pts"][-2], zorder=z,
                            arrowprops=dict(arrowstyle="-|>", color=hx(p["color"]), lw=p["lw"], shrinkA=0, shrinkB=0, mutation_scale=6))
            else:
                ax.plot(xs, ys, color=hx(p["color"]), lw=p["lw"], ls=ls(p["dash"]), solid_capstyle="butt", solid_joinstyle="miter", zorder=z)
        elif k == "marker":          # always on top of every primitive (images included)
            ztop = len(prims) + 10
            ax.add_patch(Ellipse((p["cx"], p["cy"]), 2 * p["r"], 2 * p["r"], facecolor=hx(MARK), edgecolor="white", lw=0.7, zorder=ztop))
            rich(p["cx"], p["cy"], str(p["num"]), 6.5 if p["num"] < 10 else 5.4, True, "center", WHITE, ztop + 1)
    ax.set_xlim(0, W); ax.set_ylim(H, YT)
    fig.savefig(out_png, dpi=dpi)
    if out_pdf: fig.savefig(out_pdf)
    plt.close(fig)


# ---------------------------------------------------------------- python-pptx renderer (slide 1)
SLIDE_W, SLIDE_H, PS = 13.333, 7.5, 1.70     # 16:9 slide; the figure is drawn at x1.70 (fonts too), centred


def render_pptx_figure(prs, prims):
    from pptx.util import Pt, Emu
    from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
    from pptx.enum.text import PP_ALIGN, MSO_ANCHOR, MSO_AUTO_SIZE
    from pptx.enum.dml import MSO_LINE_DASH_STYLE
    from pptx.dml.color import RGBColor
    from pptx.oxml.ns import qn
    OX, OY = (SLIDE_W - W * PS) / 2, (SLIDE_H - H * PS) / 2
    E = lambda v: Emu(int(round(v * 914400)))
    X = lambda x: E(OX + PS * x); Y = lambda y: E(OY + PS * y); L = lambda v: E(PS * v)
    slide = prs.slides.add_slide(prs.slide_layouts[6]); shp = slide.shapes; out = []
    rgb = RGBColor.from_string
    def runs(par, segs, size, bold, color):
        for t, st, col in segs_of(segs):
            r = par.add_run(); r.text = t; f = r.font
            ts = tok(st); f.size = Pt(round(size * PS * 2) / 2); f.bold = bool(bold or "b" in ts); f.italic = "i" in ts; f.name = SERIF_PPT; f.color.rgb = rgb(col or color)
            rPr = r._r.get_or_add_rPr()
            if "sub" in ts: rPr.set("baseline", "-25000")
            if "sup" in ts: rPr.set("baseline", "30000")
            for tag in ("a:ea", "a:cs"):
                el = rPr.find(qn(tag))
                if el is None: el = rPr.makeelement(qn(tag), {}); rPr.append(el)
                el.set("typeface", SERIF_PPT)
    def frame(tf, ml=0.0, mr=0.0):
        tf.word_wrap = False; tf.auto_size = MSO_AUTO_SIZE.NONE; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.margin_left, tf.margin_right, tf.margin_top, tf.margin_bottom = L(ml), L(mr), 0, 0
    def style(sh, fill, edge, lw, dash=False):
        sh.shadow.inherit = False
        if fill: sh.fill.solid(); sh.fill.fore_color.rgb = rgb(fill)
        else: sh.fill.background()
        if edge:
            sh.line.color.rgb = rgb(edge); sh.line.width = Pt(lw * PS)
            if dash: sh.line.dash_style = MSO_LINE_DASH_STYLE.DASH
        else: sh.line.fill.background()
    def head(line):
        ln = line._get_or_add_ln(); ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))
    for i, p in enumerate(prims):
        k = p["kind"]
        if k == "img":
            s = shp.add_picture(f"{A}/{p['f']}", X(p["x"]), Y(p["y"]), L(p["w"]), L(p["h"])); s.name = f"img_{p['grp']}_{i}"
            if p["border"]: s.line.color.rgb = rgb(EDGE); s.line.width = Pt(0.5 * PS)
        elif k == "poly":
            fb = shp.build_freeform(int(X(p["pts"][0][0])), int(Y(p["pts"][0][1])), scale=1.0)
            fb.add_line_segments([(int(X(x)), int(Y(y))) for x, y in p["pts"][1:]], close=True)
            s = fb.convert_to_shape(); s.name = f"{p['grp']}_{i}"; style(s, p["fill"], p["edge"], p["lw"])
            if p.get("lines"):
                w = p["pts"][1][0] - p["pts"][0][0]; frame(s.text_frame, 0.0, w * (1 - 2 * p["cfrac"]))   # centre the label on the centroid
                runs(s.text_frame.paragraphs[0], p["lines"][0], p["size"], False, INK); s.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
        elif k == "rbox":
            s = shp.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, X(p["x"]), Y(p["y"]), L(p["w"]), L(p["h"])); s.name = f"{p['grp']}_{i}"
            s.adjustments[0] = min(0.5, p["rad"] / min(p["w"], p["h"])); style(s, p["fill"], p["edge"], p["lw"], p["dash"])
            frame(s.text_frame)
            if p.get("lines"):
                runs(s.text_frame.paragraphs[0], p["lines"][0], p["size"], p["bold"], p["tcolor"]); s.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
        elif k == "ellipse":
            s = shp.add_shape(MSO_SHAPE.OVAL, X(p["cx"] - p["w"] / 2), Y(p["cy"] - p["h"] / 2), L(p["w"]), L(p["h"])); s.name = f"{p['grp']}_{i}"
            style(s, p["fill"], p["edge"], p["lw"], p["dash"])
        elif k == "rect":
            s = shp.add_shape(MSO_SHAPE.RECTANGLE, X(p["x"]), Y(p["y"]), L(p["w"]), L(p["h"])); s.name = f"{p['grp']}_{i}"; style(s, p["fill"], None, 0)
        elif k == "text":
            w, asc, desc = measure(p["segs"], p["size"], p["bold"]); bw = w + 0.30; bh = 1.6 * p["size"] / 72
            x0 = p["x"] if p["ha"] == "left" else (p["x"] - bw / 2 if p["ha"] == "center" else p["x"] - bw)
            s = shp.add_textbox(X(x0), Y(p["y"] - bh / 2), L(bw), L(bh)); s.name = f"text_{p['grp']}_{i}"; frame(s.text_frame)
            par = s.text_frame.paragraphs[0]; par.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[p["ha"]]
            runs(par, p["segs"], p["size"], p["bold"], p["color"])
        elif k == "path":
            pts = p["pts"]
            if len(pts) == 2:
                s = shp.add_connector(MSO_CONNECTOR.STRAIGHT, X(pts[0][0]), Y(pts[0][1]), X(pts[1][0]), Y(pts[1][1]))
                s.line.color.rgb = rgb(p["color"]); s.line.width = Pt(p["lw"] * PS)
                if p["dash"]: s.line.dash_style = MSO_LINE_DASH_STYLE.DASH
            else:
                fb = shp.build_freeform(int(X(pts[0][0])), int(Y(pts[0][1])), scale=1.0)
                fb.add_line_segments([(int(X(x)), int(Y(y))) for x, y in pts[1:]], close=False)
                s = fb.convert_to_shape(); style(s, None, p["color"], p["lw"], p["dash"])
            s.name = f"path_{p['grp']}_{i}"
            if p["head"]: head(s.line)
        else:
            continue
        out.append(s)
    grp = shp.add_group_shape(out); grp.name = "Figure 1"
    return slide


def crop(src, box_in, dst, dpi=400):
    from PIL import Image
    im = Image.open(src); x0, y0, x1, y1 = (int(round(v * dpi)) for v in box_in)
    im.crop((x0, y0, x1, y1)).save(dst)


def main():
    global W, YT
    if PLAIN:
        W, YT = R + 0.08, 0.24
    from pptx import Presentation
    from pptx.util import Inches
    import fig_teaser_guide as guide
    os.makedirs(FIGDIR, exist_ok=True)
    clean, anch, meta = build(False)
    numbered, anch_n, _ = build(True)
    iss, rep = qa(clean, anch, meta, "clean figure")
    iss_n, rep_n = qa(numbered, anch_n, meta, "numbered figure")
    report = rep + rep_n[:1] + [f"  ! {s}" for s in iss_n]
    open(f"{FIGDIR}/fig_teaser_qa.txt", "w").write("\n".join(report) + "\n"); print("\n".join(report))
    if JOURNAL:
        out = "results/paper/biomimetics_v2/figures" if PLAIN else "results/paper/applsci/figures"; os.makedirs(out, exist_ok=True)
        render_mpl(clean, f"{out}/fig1_overview.png", f"{out}/fig1_overview.pdf"); print("wrote", out + "/fig1_overview.*")
        if iss: sys.exit(f"layout QA found {len(iss)} issue(s)")
        return
    render_mpl(clean, f"{FIGDIR}/fig_teaser.png", f"{FIGDIR}/fig_teaser.pdf")
    render_mpl(numbered, f"{FIGDIR}/fig_teaser_numbered.png")
    crop(f"{FIGDIR}/fig_teaser.png", meta["panel_b"], f"{FIGDIR}/fig_teaser_panel_b.png")
    crop(f"{FIGDIR}/fig_teaser.png", meta["panel_c"], f"{FIGDIR}/fig_teaser_panel_c.png")
    prs = Presentation(); prs.slide_width, prs.slide_height = Inches(SLIDE_W), Inches(SLIDE_H)
    s1 = render_pptx_figure(prs, clean)
    ctx = dict(NUM=NUM, N=N, sgn=sgn, figdir=FIGDIR, qa_issues=len(iss) + len(iss_n), qa_report=report, meta=meta, scale=PS, W=W, H=H)
    guide.notes_figure(s1, ctx)
    guide.build_slides(prs, ctx)
    os.makedirs(os.path.dirname(OUT_PPTX), exist_ok=True); prs.save(OUT_PPTX); print("wrote", OUT_PPTX)
    guide.write_md(ctx, "docs/figure1_guide.md"); print("wrote docs/figure1_guide.md")
    if iss or iss_n: sys.exit(f"layout QA found {len(iss) + len(iss_n)} issue(s); see {FIGDIR}/fig_teaser_qa.txt")


if __name__ == "__main__":
    main()
