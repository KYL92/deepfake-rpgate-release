#!/usr/bin/env python
"""Editable architecture figure of the proposed two-stream RP-Gate detector (C13, final form after 08 fix A) as a PowerPoint
file, plus a matplotlib preview drawn from the same layout spec (the pptx cannot be rendered on this machine).
Slide 1: English labels, slide 2: Korean labels. Every box/arrow is a native shape, grouped per slide, so the user can edit it
in PowerPoint and export the group as a picture for the paper.
Usage: .venv/bin/python scripts/fig_architecture_pptx.py
Outputs: results/paper/fig_architecture.pptx, results/figures/fig2_architecture_{en,ko}.png
Source of the numbers: src/models/detector.py, src/models/hf_branch.py, src/data/priors.py, configs/conditions/C13.yaml.
"""
import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.dml.color import RGBColor
from pptx.oxml.ns import qn

W, H = 13.33, 7.5                     # 16:9 wide canvas (inches); at two-column width (17 cm) 10-pt text scales to ~5 pt
OUT_PPTX = "results/paper/fig_architecture.pptx"
OUT_PNG = "results/figures/fig2_architecture_{lang}.png"
LATIN, KO = "Arial", "맑은 고딕"

C = dict(rgb_fill="E6EFFA", rgb_line="2F6DB5", hf_fill="FCEBDD", hf_line="D2691E", pr_fill="E4F2E4", pr_line="2E8B57",
         loss_fill="F3F3F3", loss_line="7A7A7A", op_fill="FFFFFF", op_line="333333", ink="1A1A1A", muted="5A5A5A",
         panel_rgb="F4F8FD", panel_hf="FEF6F0", panel_pr="F2F9F2", band="D2691E", eyes="2F6DB5", nose="8E44AD", mouth="C0392B", skin="F1D7B5")

# ---------------------------------------------------------------- layout spec: id -> (x, y, w, h, style)   [inches]
PX0, PX1 = 1.95, 10.25                # panel x-extent
BOX = {
    "p_rgb": (PX0, 0.30, PX1 - PX0, 2.45, "panel_rgb"), "p_hf": (PX0, 3.00, PX1 - PX0, 2.10, "panel_hf"), "p_pr": (PX0, 5.35, PX1 - PX0, 1.70, "panel_pr"),
    "input": (0.30, 2.40, 1.50, 1.00, "rgb"),
    # RGB stream
    "bb": (2.05, 1.30, 4.35, 1.30, "rgb_outer"), "stA": (2.15, 1.80, 1.95, 0.70, "rgb"), "stB": (4.30, 1.80, 2.00, 0.70, "rgb"),
    "aux": (2.15, 0.60, 1.95, 0.60, "rgb"), "l_aux": (4.30, 0.60, 3.05, 0.60, "loss"),
    "gap1": (6.60, 1.94, 0.42, 0.42, "op"), "g": (7.25, 1.80, 1.20, 0.70, "rgb"),
    # HF stream
    "srm": (2.05, 3.35, 1.95, 0.80, "hf"), "cb": (4.15, 3.35, 2.05, 0.80, "hf"), "phi": (6.35, 3.35, 1.10, 0.80, "hf"),
    "hfh": (6.35, 4.35, 1.10, 0.55, "hf"), "l_hf": (7.65, 4.35, 1.30, 0.55, "loss"),
    "phik": (7.65, 3.35, 1.30, 0.80, "hf"), "gate": (9.10, 3.525, 0.45, 0.45, "op"), "sum": (9.67, 3.525, 0.45, 0.45, "op"),
    "tail": (10.40, 3.35, 1.60, 0.80, "hf"), "gap2": (12.10, 3.54, 0.42, 0.42, "op"), "t": (12.60, 3.35, 0.65, 0.80, "hf"),
    # prior
    "prior": (4.40, 5.45, 5.75, 1.50, "pr"),
    # classifier / losses
    "cls": (10.40, 1.35, 1.95, 0.85, "rgb"), "l_ce": (12.45, 1.35, 0.80, 0.85, "loss"),
    "total": (10.40, 5.35, 2.85, 1.70, "loss"),
}
STYLE = {
    "rgb": ("rgb_fill", "rgb_line", False), "rgb_outer": (None, "rgb_line", True), "hf": ("hf_fill", "hf_line", False),
    "pr": ("pr_fill", "pr_line", False), "loss": ("loss_fill", "loss_line", True), "op": ("op_fill", "op_line", False),
    "panel_rgb": ("panel_rgb", None, False), "panel_hf": ("panel_hf", None, False), "panel_pr": ("panel_pr", None, False),
}
# text per box: list of (text, size_pt, bold)
TXT = {
 "en": {
    "input": [("Aligned face crop", 10, True), ("256×256×3 (RGB)", 9.5, False)],
    "bb": [("EfficientNet-B4 backbone (ImageNet pre-trained)", 10, True)],
    "stA": [("blocks 0–4", 9.5, False), ("f16: 16×16×160", 10, True)],
    "stB": [("blocks 5–6 + conv head", 9.5, False), ("8×8×1792", 10, True)],
    "aux": [("Dense auxiliary head", 10, True), ("1×1 conv → 2×16×16", 9, False)],
    "l_aux": [("CE_dense (video label, every position)", 9, False), ("+ MIL_RGB (z_k pooled with P̃_k)", 9, False)],
    "gap1": [("GAP", 8.5, True)], "g": [("g_rgb", 10.5, True), ("1792-d", 9.5, False)],
    "srm": [("SRM high-pass filters", 9.5, True), ("3 fixed 5×5 kernels × 3 ch", 9, False), ("→ 9 channels (fp32)", 9, False)],
    "cb": [("4 × conv 3×3 (BN, ReLU)", 9.5, True), ("stride 1·2·2·2", 9, False), ("16 → 32 → 48 → 56 ch", 9, False)],
    "phi": [("φ: 1×1 conv", 10, True), ("h: 32×32×56", 9, False)],
    "hfh": [("HF head 1×1", 9, True), ("→ 2×32×32", 8.5, False)], "l_hf": [("MIL_HF", 9.5, False), ("(z_k with P̃_k)", 8.5, False)],
    "phik": [("φ_k: 1×1 conv", 10, True), ("k = 1…5", 9, False), ("56 → 56 each", 9, False)],
    "gate": [("⊙", 13, True)], "sum": [("Σ_k", 10.5, True)],
    "tail": [("Fusion block T", 10, True), ("2 × conv 3×3 (stride 2)", 9, False), ("56 → 128 → 8×8×128", 9, False)],
    "gap2": [("GAP", 8.5, True)], "t": [("t", 10.5, True), ("128-d", 9.5, False)],
    "prior": [("Face-region prior P̃_k (template, shared by all frames)", 10, True),
              ("mean-face landmarks → 5 regions {boundary band, eyes, nose, mouth, skin}", 9, False),
              ("→ Gaussian blur σ = 4 → 64×64 maps, resized to the feature resolution", 9, False),
              ("Gate G_k = P̃_k;   HF term = Σ_k P̃_k ⊙ φ_k(h)", 9.5, True)],
    "cls": [("Concat [g_rgb ; t]", 10, True), ("1920-d → Linear → 2 logits", 9, False)],
    "l_ce": [("CE", 10, False), ("real / fake", 8.5, False)],
    "total": [("Total loss (λ = 1, τ = 1)", 10, True), ("L = CE + CE_dense + MIL_RGB + MIL_HF", 9.5, False),
              ("MIL pooling per region k:", 8.5, False), ("z_k = Σ_x P̃_k(x)·[a_fake(x) − a_real(x)]", 8.5, False),
              ("        / Σ_x P̃_k(x)", 8.5, False), ("s = τ·log-mean-exp_k(z_k / τ),  BCE(s, y)", 8.5, False)],
    "lab_rgb": "RGB stream", "lab_hf": "High-frequency (HF) stream", "lab_pr": "Region prior",
    "a_gate": "G_k = P̃_k (→ 32×32)", "a_pool": "pooling weights", "a_h": "h",
    "legend": ["boundary band", "eyes", "nose", "mouth", "skin"],
 },
 "ko": {
    "input": [("정렬된 얼굴 크롭", 10, True), ("256×256×3 (RGB)", 9.5, False)],
    "bb": [("EfficientNet-B4 백본 (ImageNet 사전학습)", 10, True)],
    "stA": [("블록 0–4", 9.5, False), ("f16: 16×16×160", 10, True)],
    "stB": [("블록 5–6 + conv 헤드", 9.5, False), ("8×8×1792", 10, True)],
    "aux": [("밀집 보조 헤드", 10, True), ("1×1 conv → 2×16×16", 9, False)],
    "l_aux": [("CE_dense (모든 위치에 영상 라벨)", 9, False), ("+ MIL_RGB (P̃_k로 풀링한 z_k)", 9, False)],
    "gap1": [("GAP", 8.5, True)], "g": [("g_rgb", 10.5, True), ("1792차원", 9.5, False)],
    "srm": [("SRM 고역통과 필터", 9.5, True), ("고정 5×5 커널 3개 × 3채널", 9, False), ("→ 9채널 (fp32)", 9, False)],
    "cb": [("conv 3×3 (BN, ReLU) × 4", 9.5, True), ("stride 1·2·2·2", 9, False), ("16 → 32 → 48 → 56채널", 9, False)],
    "phi": [("φ: 1×1 conv", 10, True), ("h: 32×32×56", 9, False)],
    "hfh": [("HF 헤드 1×1", 9, True), ("→ 2×32×32", 8.5, False)], "l_hf": [("MIL_HF", 9.5, False), ("(P̃_k 풀링 z_k)", 8.5, False)],
    "phik": [("영역별 투영 φ_k", 10, True), ("1×1 conv, k = 1…5", 9, False), ("56 → 56 (영역마다)", 9, False)],
    "gate": [("⊙", 13, True)], "sum": [("Σ_k", 10.5, True)],
    "tail": [("융합 블록 T", 10, True), ("conv 3×3 (stride 2) × 2", 9, False), ("56 → 128 → 8×8×128", 9, False)],
    "gap2": [("GAP", 8.5, True)], "t": [("t", 10.5, True), ("128차원", 9.5, False)],
    "prior": [("얼굴 영역 사전 맵 P̃_k (템플릿, 모든 프레임 공유)", 10, True),
              ("평균 얼굴 랜드마크 → 5개 영역 {경계 밴드, 눈, 코, 입, 피부}", 9, False),
              ("→ 가우시안 블러 σ = 4 → 64×64 맵, 특징 해상도로 축소", 9, False),
              ("게이트 G_k = P̃_k;   HF 항 = Σ_k P̃_k ⊙ φ_k(h)", 9.5, True)],
    "cls": [("결합 [g_rgb ; t]", 10, True), ("1920차원, 선형 분류기", 9, False), ("→ 로짓 2개", 9, False)],
    "l_ce": [("CE", 10, False), ("진짜 / 가짜", 8.5, False)],
    "total": [("총 손실 (λ = 1, τ = 1)", 10, True), ("L = CE + CE_dense + MIL_RGB + MIL_HF", 9.5, False),
              ("영역 k별 MIL 풀링:", 8.5, False), ("z_k = Σ_x P̃_k(x)·[a_fake(x) − a_real(x)]", 8.5, False),
              ("        / Σ_x P̃_k(x)", 8.5, False), ("s = τ·log-mean-exp_k(z_k / τ),  BCE(s, y)", 8.5, False)],
    "lab_rgb": "RGB 스트림", "lab_hf": "고주파(HF) 스트림", "lab_pr": "영역 사전 정보",
    "a_gate": "G_k = P̃_k (→ 32×32)", "a_pool": "풀링 가중치", "a_h": "h",
    "legend": ["경계 밴드", "눈", "코", "입", "피부"],
 },
}
# arrows: (src, side[@frac], dst, side[@frac], label_key or None, dashed, label_dx, label_dy)
GATE_X = BOX["gate"][0] + BOX["gate"][2] / 2
POOL_X = BOX["l_hf"][0] + BOX["l_hf"][2] / 2
ARROWS = [
    ("input", "r", "bb", "l", None, False, 0, 0), ("input", "r", "srm", "l", None, False, 0, 0),
    ("stA", "r", "stB", "l", None, False, 0, 0), ("stA", "t", "aux", "b", None, False, 0, 0), ("aux", "r", "l_aux", "l", None, True, 0, 0),
    ("stB", "r", "gap1", "l", None, False, 0, 0), ("gap1", "r", "g", "l", None, False, 0, 0),
    ("srm", "r", "cb", "l", None, False, 0, 0), ("cb", "r", "phi", "l", None, False, 0, 0), ("phi", "r", "phik", "l", "a_h", False, 0, -0.14),
    ("phi", "b", "hfh", "t", None, False, 0, 0), ("hfh", "r", "l_hf", "l", None, True, 0, 0),
    ("phik", "r", "gate", "l", None, False, 0, 0), ("gate", "r", "sum", "l", None, False, 0, 0), ("sum", "r", "tail", "l", None, False, 0, 0),
    ("tail", "r", "gap2", "l", None, False, 0, 0), ("gap2", "r", "t", "l", None, False, 0, 0),
    ("prior", f"t@{(GATE_X - BOX['prior'][0]) / BOX['prior'][2]:.4f}", "gate", "b", "a_gate", False, 0.80, 0.0),
    ("prior", f"t@{(POOL_X - BOX['prior'][0]) / BOX['prior'][2]:.4f}", "l_hf", "b", "a_pool", True, -0.85, 0.0),
    ("g", "r", "cls", "l", None, False, 0, 0), ("t", "t", "cls", "b@0.8", None, False, 0, 0), ("cls", "r", "l_ce", "l", None, True, 0, 0),
]
LABELS = [("lab_rgb", 2.02, 0.33), ("lab_hf", 2.02, 3.03), ("lab_pr", 2.02, 5.38)]
FACE = (2.10, 5.62, 1.00, 1.10)           # mini face drawing (x, y, w, h)
LEGEND = (3.25, 5.62, 0.21)               # x, first y, row pitch of the vertical legend


def anchor(bid, side):
    x, y, w, h, _ = BOX[bid]
    frac = 0.5
    if "@" in side:
        side, f = side.split("@"); frac = float(f)
    return {"l": (x, y + h * frac), "r": (x + w, y + h * frac), "t": (x + w * frac, y), "b": (x + w * frac, y + h)}[side]


# ---------------------------------------------------------------- pptx
def rgb(hexs): return RGBColor.from_string(hexs)


def set_run_font(run, size, bold, color="ink", lang="en"):
    run.font.size = Pt(size); run.font.bold = bold; run.font.name = LATIN; run.font.color.rgb = rgb(C[color])
    rpr = run._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        el = rpr.find(qn(tag))
        if el is None:
            el = rpr.makeelement(qn(tag), {}); rpr.append(el)
        el.set("typeface", KO if lang == "ko" else LATIN)


def add_box(slide, bid, lang):
    x, y, w, h, st = BOX[bid]
    fill, line, dashed = STYLE[st]
    shape_type = MSO_SHAPE.OVAL if st == "op" else MSO_SHAPE.ROUNDED_RECTANGLE
    s = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    s.name = bid
    if shape_type == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = 0.06 if st.startswith("panel") else 0.14
    s.shadow.inherit = False
    if fill: s.fill.solid(); s.fill.fore_color.rgb = rgb(C[fill])
    else: s.fill.background()
    if line:
        s.line.color.rgb = rgb(C[line]); s.line.width = Pt(1.5 if st == "op" else 1.25)
        if dashed: s.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    else:
        s.line.fill.background()
    tf = s.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.05); tf.margin_top = tf.margin_bottom = Inches(0.03)
    tf.vertical_anchor = MSO_ANCHOR.TOP if st in ("rgb_outer", "pr") else MSO_ANCHOR.MIDDLE
    lines = TXT[lang].get(bid, [])
    for i, (text, size, bold) in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT if st == "pr" else PP_ALIGN.CENTER
        if st == "pr": p.space_after = Pt(2)
        r = p.add_run(); r.text = text; set_run_font(r, size, bold, "ink" if st != "loss" else "muted", lang)
    return s


def add_arrow(slide, a, lang):
    src, ss, dst, ds, lab, dashed, dx, dy = a
    (x1, y1), (x2, y2) = anchor(src, ss), anchor(dst, ds)
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.name = f"arrow_{src}_{dst}"
    c.line.color.rgb = rgb(C["muted" if dashed else "ink"]); c.line.width = Pt(1.25)
    if dashed: c.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    ln = c.line._get_or_add_ln()
    ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))
    shapes = [c]
    if lab:
        mx, my = (x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy
        tb = slide.shapes.add_textbox(Inches(mx - 0.75), Inches(my - 0.13), Inches(1.5), Inches(0.26)); tb.name = f"label_{src}_{dst}"
        tf = tb.text_frame; tf.word_wrap = False; tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = TXT[lang][lab]; set_run_font(r, 8.5, False, "muted", lang)
        shapes.append(tb)
    return shapes


def add_label(slide, key, x, y, lang):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(3.0), Inches(0.26)); tb.name = key
    tf = tb.text_frame; tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    r = tf.paragraphs[0].add_run(); r.text = TXT[lang][key]; set_run_font(r, 10, True, "muted", lang)
    return tb


def add_face(slide, lang):
    """Mini face with the five prior regions (skin hull, boundary-band ring, eyes, nose, mouth) and a vertical legend."""
    x, y, w, h = FACE; out = []
    def oval(cx, cy, rw, rh, fill, line, lw=1.0, name="part"):
        s = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(cx - rw), Inches(cy - rh), Inches(2 * rw), Inches(2 * rh)); s.name = name
        s.shadow.inherit = False
        if fill: s.fill.solid(); s.fill.fore_color.rgb = rgb(C[fill])
        else: s.fill.background()
        if line: s.line.color.rgb = rgb(C[line]); s.line.width = Pt(lw)
        else: s.line.fill.background()
        out.append(s); return s
    cx, cy = x + w / 2, y + h / 2
    oval(cx, cy, w * 0.42, h * 0.5, "skin", None, name="face_skin")
    oval(cx, cy, w * 0.42, h * 0.5, None, "band", 3.0, name="face_band")
    oval(cx - w * 0.16, cy - h * 0.14, w * 0.09, h * 0.06, "eyes", None, name="face_eye_l")
    oval(cx + w * 0.16, cy - h * 0.14, w * 0.09, h * 0.06, "eyes", None, name="face_eye_r")
    tri = slide.shapes.add_shape(MSO_SHAPE.ISOSCELES_TRIANGLE, Inches(cx - w * 0.07), Inches(cy - h * 0.06), Inches(w * 0.14), Inches(h * 0.2))
    tri.name = "face_nose"; tri.shadow.inherit = False; tri.fill.solid(); tri.fill.fore_color.rgb = rgb(C["nose"]); tri.line.fill.background(); out.append(tri)
    oval(cx, cy + h * 0.26, w * 0.15, h * 0.06, "mouth", None, name="face_mouth")
    lx, ly, pitch = LEGEND
    for i, (name, key) in enumerate(zip(TXT[lang]["legend"], ("band", "eyes", "nose", "mouth", "skin"))):
        yy = ly + i * pitch
        chip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(lx), Inches(yy + 0.03), Inches(0.13), Inches(0.13)); chip.name = f"legend_{key}"
        chip.shadow.inherit = False; chip.fill.solid(); chip.fill.fore_color.rgb = rgb(C[key]); chip.line.fill.background(); out.append(chip)
        tb = slide.shapes.add_textbox(Inches(lx + 0.17), Inches(yy), Inches(0.95), Inches(0.2)); tb.name = f"legend_{key}_t"
        tf = tb.text_frame; tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0; tf.word_wrap = False
        r = tf.paragraphs[0].add_run(); r.text = name; set_run_font(r, 8.5, False, "muted", lang); out.append(tb)
    return out


def build_slide(prs, lang):
    slide = prs.slides.add_slide(prs.slide_layouts[6]); shapes = []
    for bid in ("p_rgb", "p_hf", "p_pr"): shapes.append(add_box(slide, bid, lang))
    for key, x, y in LABELS: shapes.append(add_label(slide, key, x, y, lang))
    for bid in BOX:
        if not bid.startswith("p_"): shapes.append(add_box(slide, bid, lang))
    for a in ARROWS: shapes += add_arrow(slide, a, lang)
    shapes += add_face(slide, lang)
    try:
        grp = slide.shapes.add_group_shape(shapes); grp.name = f"architecture_{lang}"
    except Exception as e:
        print("group skipped:", e)
    slide.notes_slide.notes_text_frame.text = ("Proposed RP-Gate detector (condition C13). RGB stream: EfficientNet-B4; HF stream: SRM residual -> 4 conv "
                                              "blocks -> phi -> per-region phi_k gated by the template region prior P~_k, fusion block T, GAP; classifier on "
                                              "[g_rgb; t]. Losses: CE + dense CE + MIL_RGB + MIL_HF (lambda = 1, tau = 1).")
    return slide


# ---------------------------------------------------------------- matplotlib preview (same spec; no wrapping, so overflow shows)
def preview(lang, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Ellipse, Polygon, Rectangle
    plt.rcParams.update({"font.family": ["DejaVu Sans", "Noto Sans CJK HK"]})
    fig = plt.figure(figsize=(W, H), dpi=100); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    hx = lambda k: "#" + C[k]
    def draw_box(bid):
        x, y, w, h, st = BOX[bid]; fill, line, dashed = STYLE[st]
        if st == "op":
            ax.add_patch(Ellipse((x + w / 2, y + h / 2), w, h, facecolor=hx(fill), edgecolor=hx(line), lw=1.5))
        else:
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={0.06 if st.startswith('panel') else 0.1}",
                                        facecolor=hx(fill) if fill else "none", edgecolor=hx(line) if line else "none", lw=1.25, ls="--" if dashed else "-"))
        lines = TXT[lang].get(bid, [])
        if not lines: return
        lh = [sz * 1.45 / 72 + (0.03 if st == "pr" else 0) for _, sz, _ in lines]
        top_anchor = st in ("rgb_outer", "pr")
        cy = y + 0.05 if top_anchor else y + h / 2 - sum(lh) / 2
        for (text, sz, bold), l in zip(lines, lh):
            ax.text(x + 0.08 if st == "pr" else x + w / 2, cy + l / 2, text, fontsize=sz, fontweight="bold" if bold else "normal",
                    ha="left" if st == "pr" else "center", va="center", color=hx("ink" if st != "loss" else "muted"))
            cy += l
    for bid in ("p_rgb", "p_hf", "p_pr"): draw_box(bid)
    for key, x, y in LABELS:
        ax.text(x, y + 0.13, TXT[lang][key], fontsize=10, fontweight="bold", ha="left", va="center", color=hx("muted"))
    for bid in BOX:
        if not bid.startswith("p_"): draw_box(bid)
    for src, ss, dst, ds, lab, dashed, dx, dy in ARROWS:
        (x1, y1), (x2, y2) = anchor(src, ss), anchor(dst, ds)
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=hx("muted" if dashed else "ink"), lw=1.25,
                                                                     ls="--" if dashed else "-", shrinkA=0, shrinkB=0, mutation_scale=12))
        if lab:
            ax.text((x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy, TXT[lang][lab], fontsize=8.5, ha="center", va="center", color=hx("muted"),
                    bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
    x, y, w, h = FACE; cx, cy = x + w / 2, y + h / 2
    ax.add_patch(Ellipse((cx, cy), w * 0.84, h, facecolor=hx("skin"), edgecolor=hx("band"), lw=3.0))
    for sx in (-1, 1): ax.add_patch(Ellipse((cx + sx * w * 0.16, cy - h * 0.14), w * 0.18, h * 0.12, facecolor=hx("eyes"), edgecolor="none"))
    ax.add_patch(Polygon([(cx, cy - h * 0.06), (cx - w * 0.07, cy + h * 0.14), (cx + w * 0.07, cy + h * 0.14)], facecolor=hx("nose"), edgecolor="none"))
    ax.add_patch(Ellipse((cx, cy + h * 0.26), w * 0.3, h * 0.12, facecolor=hx("mouth"), edgecolor="none"))
    lx, ly, pitch = LEGEND
    for i, (name, key) in enumerate(zip(TXT[lang]["legend"], ("band", "eyes", "nose", "mouth", "skin"))):
        yy = ly + i * pitch
        ax.add_patch(Rectangle((lx, yy + 0.03), 0.13, 0.13, facecolor=hx(key), edgecolor="none"))
        ax.text(lx + 0.17, yy + 0.1, name, fontsize=8.5, ha="left", va="center", color=hx("muted"))
    fig.savefig(path, dpi=300); plt.close(fig)


def main():
    prs = Presentation(); prs.slide_width = Inches(W); prs.slide_height = Inches(H)
    for lang in ("en", "ko"): build_slide(prs, lang)
    os.makedirs(os.path.dirname(OUT_PPTX), exist_ok=True); prs.save(OUT_PPTX); print("wrote", OUT_PPTX)
    for lang in ("en", "ko"):
        p = OUT_PNG.format(lang=lang); preview(lang, p); print("wrote", p)


if __name__ == "__main__":
    main()
