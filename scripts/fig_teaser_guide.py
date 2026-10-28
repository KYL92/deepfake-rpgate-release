#!/usr/bin/env python
"""Element/flow guide for Figure 1, called by scripts/fig_teaser.py with ctx (numbers, paths, QA report):
  notes_figure(slide, ctx)  speaker notes (captions, export how-to) on slide 1
  build_slides(prs, ctx)    guide slides 2-3 of results/paper/fig_teaser.pptx (flow + visual legend; (b), (c), key message)
  write_md(ctx, path)       docs/figure1_guide.md (full guide with element, legend, glossary tables)
The slide text is written once (CONTENT below) and used by both the PowerPoint writer and a matplotlib preview. Slides use
Arial (Latin) + 맑은 고딕 (Hangul); the preview uses Liberation Sans (Arial metrics) + Noto Sans CJK KR, and text is
pre-wrapped at 90 % of each box width with explicit line breaks, so PowerPoint keeps the same lines. Set FIG_PREVIEW_DIR
to write slide previews (PNG) and get a text-fit / overlap check printed.
Markup in CONTENT: **bold**, _k = subscript k, \\_ = literal underscore.
"""
import os, re
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

SW, SH = 13.333, 7.5
LAT, EA = "Arial", "맑은 고딕"
PREV = ["Liberation Sans", "Noto Sans CJK KR"]
INK, MUTED, NAVY, TINT = "1A1A1A", "5A5A5A", "23395B", "EAF1FA"
FIG = dict(rgb="EAF1FA", hf="FDEEE0", grey="F2F2F2", edge="000000", red="C0392B", light="888888", cube=("F6F6F6", "E4E4E4", "CFCFCF"))
SLACK, LH = 0.90, 1.22                       # wrap at 90 % of the box width; line pitch = 1.22 x font size (exact spacing)
ASSETS = "results/figures/teaser_assets"

_MF = plt.figure(figsize=(1, 1), dpi=720); _MR = _MF.canvas.get_renderer()
def _fp(size, bold=False): return FontProperties(family=PREV, size=size, weight="bold" if bold else "normal")
def _tw(t, size, bold=False):
    if t == " ": return (_tw("a a", size, bold) - _tw("aa", size, bold))
    return _MR.get_text_width_height_descent(t, _fp(size, bold), ismath=False)[0] / 720


# ---------------------------------------------------------------- rich text: runs = [(text, bold, sub, colour)]
def parse(s, color=None):
    s = s.replace("\\_", "\x00"); runs = []
    for i, part in enumerate(s.split("**")):
        bold, pos = i % 2 == 1, 0
        for m in re.finditer(r"_([A-Za-z0-9])", part):
            if m.start() > pos: runs.append((part[pos:m.start()], bold, False, color))
            runs.append((m.group(1), bold, True, color)); pos = m.end()
        if pos < len(part): runs.append((part[pos:], bold, False, color))
    return [(t.replace("\x00", "_"), b, sb, c) for t, b, sb, c in runs if t]
def run_w(r, size): return _tw(r[0], size * (0.66 if r[2] else 1.0), r[1])
def wrap(runs, size, width):
    """Greedy word wrap at spaces -> list of lines (each a list of runs)."""
    words, cur = [], []
    for t, b, sb, c in runs:
        parts = t.split(" ")
        for j, ptxt in enumerate(parts):
            if ptxt: cur.append((ptxt, b, sb, c))
            if j < len(parts) - 1 and cur: words.append(cur); cur = []
    if cur: words.append(cur)
    lines, line, lw = [], [], 0.0
    for wd in words:
        w = sum(run_w(r, size) for r in wd); sp = _tw(" ", size, wd[0][1])
        if line and lw + sp + w > width * SLACK: lines.append(line); line, lw = [wd], w
        else: lw += (sp if line else 0.0) + w; line.append(wd)
    if line: lines.append(line)
    out = []
    for ln in lines:
        rl = []
        for k, wd in enumerate(ln):
            if k: rl.append((" ", wd[0][1], False, wd[0][3]))
            rl.extend(wd)
        out.append(rl)
    return out


# ---------------------------------------------------------------- slide elements (inches, y down)
NB = "\u00a0"
def keep(s):
    """Non-breaking spaces so that a value never leaves its label: 'ΔAUC −0.005', 'p = 0.028', '0.704 → 0.741', 'σ = 4', '특징 맵 F'."""
    s = re.sub(r"(ΔAUC|AUC|p|σ) (=?) ?([−+]?\d)", lambda m: m.group(1) + NB + (m.group(2) + NB if m.group(2) else "") + m.group(3), s)
    s = re.sub(r"(\d) → (\d)", r"\1" + NB + "→" + NB + r"\2", s)
    return s.replace("특징 맵 ", "특징" + NB + "맵" + NB).replace("Fake, ", "Fake," + NB).replace("반올림 전", "반올림" + NB + "전")
def T(x, y, w, paras, size, color=INK, after=0.0, align="left", h=None):
    """Text block: paras = list of markup strings; returns the element with wrapped lines and its needed height."""
    lines = [wrap(parse(keep(p), None), size, w) for p in paras]
    need = sum(len(l) for l in lines) * LH * size / 72 + after * (len(paras) - 1)
    return dict(kind="text", x=x, y=y, w=w, h=h if h is not None else need + 0.02, lines=lines, size=size, color=color, after=after, align=align, need=need)
def PIC(path, x, y, w, h): return dict(kind="pic", path=path, x=x, y=y, w=w, h=h)
def POLY(pts, fill, edge=FIG["edge"], lw=0.75, dash=False): return dict(kind="poly", pts=pts, fill=fill, edge=edge, lw=lw, dash=dash)
def RBOX(x, y, w, h, fill, edge=None, lw=0.75, dash=False, rad=0.06): return dict(kind="rbox", x=x, y=y, w=w, h=h, fill=fill, edge=edge, lw=lw, dash=dash, rad=rad)
def OVAL(cx, cy, w, h, fill, edge=None, lw=0.75): return dict(kind="oval", cx=cx, cy=cy, w=w, h=h, fill=fill, edge=edge, lw=lw)
def BADGE(cx, cy, d, num): return dict(kind="badge", cx=cx, cy=cy, d=d, num=num)
def TITLE(text): return dict(kind="title", x=0.6, y=0.32, w=12.1, h=0.68, text=text, size=36)

def glyph(kind, x, y, w=0.52, h=0.34):
    """Mini versions of the figure's visual vocabulary for the legend."""
    cy = y + h / 2
    if kind == "trap_rgb": return [POLY([(x, y), (x + w, y + 0.07), (x + w, y + h - 0.07), (x, y + h)], FIG["rgb"])]
    if kind == "trap_hf": return [POLY([(x, y), (x + w, y + 0.07), (x + w, y + h - 0.07), (x, y + h)], FIG["hf"])]
    if kind == "cube":
        s, d = 0.24, 0.12; x0, y0 = x + 0.08, y + h - s
        f, t_, sd = FIG["cube"]
        return [POLY([(x0 + s, y0), (x0 + s + d, y0 - d * 0.8), (x0 + s + d, y0 + s - d * 0.8), (x0 + s, y0 + s)], sd, lw=0.6),
                POLY([(x0, y0), (x0 + d, y0 - d * 0.8), (x0 + s + d, y0 - d * 0.8), (x0 + s, y0)], t_, lw=0.6),
                POLY([(x0, y0), (x0 + s, y0), (x0 + s, y0 + s), (x0, y0 + s)], f, lw=0.6)]
    if kind == "rbox": return [RBOX(x + 0.04, y + 0.05, w - 0.08, h - 0.10, FIG["grey"], FIG["edge"])]
    if kind == "node": return [OVAL(x + w / 2, cy, 0.30, 0.30, "FFFFFF", FIG["edge"], 0.9), OVAL(x + w / 2, cy, 0.07, 0.07, "000000")]
    if kind == "pic": return [PIC(f"{ASSETS}/input.png", x + (w - h) / 2, y, h, h)]
    if kind == "red": return [dict(kind="text", x=x - 0.02, y=y + 0.02, w=0.62, h=h, lines=[[[("0.741", True, False, FIG["red"])]]], size=13, color=FIG["red"], after=0, align="left", need=0.2)]
    if kind == "dash": return [RBOX(x + 0.03, y + 0.04, w - 0.06, h - 0.08, "FFFFFF", FIG["light"], 0.9, dash=True)]
    raise ValueError(kind)


# ---------------------------------------------------------------- content (single source for slides and the md file)
def content(ctx):
    n, sg = ctx["NUM"], ctx["sgn"]
    flow = [
        ("입력", "정렬된 얼굴 크롭(256×256×3)이 두 스트림에 함께 들어간다."),
        ("RGB 스트림", "ImageNet 사전학습 EfficientNet-B4가 특징 맵 F(8×8×1792)를 만든다."),
        ("RGB 벡터", "전역 평균 풀링(GAP)으로 F를 1792차원 벡터로 줄인다."),
        ("SRM 잔차", "고정 고역통과 필터 3종을 R·G·B 각 채널에 적용해 9채널 잔차를 얻는다."),
        ("HF CNN", "합성곱 블록 4개가 잔차를 고주파 특징 맵 H(32×32×56)로 바꾼다."),
        ("영역 사전 맵 P̃_k", "평균 얼굴의 5개 영역(밴드·눈·코·입·피부) 소프트 맵. 모든 프레임에 같은 템플릿."),
        ("게이팅 ⊙", "영역별 1×1 투영 φ_k(H)에 P̃_k를 곱해 더한다. 영역별로 가중된 고주파 맵이 된다."),
        ("융합 블록 T", "합성곱 블록 2개와 GAP가 게이트된 맵을 128차원 벡터로 줄인다."),
        ("분류", f"두 벡터를 이은 1920차원 특징으로 조작 점수를 낸다(예시 프레임: Fake, {n['p_fake']:.2f})."),
        ("합성곱 블록", "3×3 Conv → BN → ReLU. HF CNN은 4개, T는 2개를 쌓는다."),
    ]
    legend = [("trap_rgb", "RGB 스트림 블록"), ("trap_hf", "HF 스트림 블록"), ("cube", "특징 텐서(높이×너비×채널)"), ("rbox", "연산(GAP, 결합·선형)"),
              ("node", "원소별 곱(영역 게이팅)"), ("pic", "실제 샘플·모델 중간 출력"), ("red", "모델 출력·핵심 수치"), ("dash", "확대 설명")]
    b = [("방법", "학습이 끝난 모델에서 경로 하나를 끄거나 입력의 한 영역을 지운 뒤, 프레임 AUC의 변화(ΔAUC)를 잰다."),
         ("HF 스트림 차단", f"영역 게이트 출력을 모두 0으로 두면 ΔAUC {sg(n['ko_all'])}. 고주파 경로의 기여는 작다."),
         ("입 영역 흐림", f"입 영역을 가우시안 블러(σ = 4)로 지우면 ΔAUC {sg(n['occ_mouth'])}. HF를 꺼도 거의 그대로이므로, 이 하락은 주로 RGB 스트림이 입 주변을 보기 때문으로 해석된다.")]
    c = [("비교", "C01은 RGB 스트림만 쓰는 기준 모델, C13은 제안 모델. 막대는 무작위 수준인 AUC 0.5에서 시작하고, ΔAUC는 반올림 전 평균으로 계산했다."),
         ("Celeb-DF v2", f"학습에 없던 데이터셋. {n['cdf_c01']:.3f} → {n['cdf_c13']:.3f}, ΔAUC {sg(n['cdf_d'])}(Holm 보정 p = {n['cdf_holm']:.3f})."),
         ("FaceShifter", f"학습에 없던 조작. {n['fsh_c01']:.3f} → {n['fsh_c13']:.3f}, ΔAUC {sg(n['fsh_d'])}(보정 전 p = {n['fsh_p']:.3f}).")]
    key = ("핵심 메시지", "제안 모델은 학습 분포 성능을 유지하면서 교차 데이터셋 AUC를 유의하게 높였다. 그러나 (b)의 개입 결과는 이 향상이 영역 게이트 HF 경로 자체보다, "
           "이중 스트림 학습이 바꾼 RGB 표현에서 왔을 가능성을 시사한다.")
    return flow, legend, b, c, key


# ---------------------------------------------------------------- slide layouts
def slide2(ctx):
    flow, legend, _, _, _ = content(ctx)
    els = [TITLE("그림 1 읽는 법 1/2 — (a) 모델 흐름")]
    fw = 5.8; fh = fw * ctx["H"] / ctx["W"]
    els.append(PIC(f"{ctx['figdir']}/fig_teaser_numbered.png", 0.6, 1.25, fw, fh))
    els.append(T(0.6, 1.25 + fh + 0.12, fw, ["번호는 오른쪽 설명과 같다. (b)·(c)는 다음 쪽에서 설명한다."], 12, color=MUTED))
    ly = 1.25 + fh + 0.62
    els.append(T(0.6, ly, fw, ["**표기 규칙**"], 16))
    for i, (gk, lab) in enumerate(legend):
        col, row = i % 2, i // 2; gx, gy = 0.6 + col * 3.0, ly + 0.45 + row * 0.47
        els += glyph(gk, gx, gy)
        els.append(T(gx + 0.66, gy + 0.03, 2.3, [lab], 12))
    x_b, x_t, w_t, y = 6.85, 7.35, 12.73 - 7.35, 1.25
    for i, (lead, body) in enumerate(flow, start=1):
        t = T(x_t, y, w_t, [f"**{lead}** {body}"], 14)
        els.append(BADGE(x_b + 0.18, y + 0.165, 0.34, i)); els.append(t)
        y += t["need"] + 0.10
    return els


def slide3(ctx):
    _, _, b, c, key = content(ctx)
    els = [TITLE("그림 1 읽는 법 2/2 — (b) 개입 실험 · (c) 성능")]
    from PIL import Image
    def column(x, w, head, sub, img, items):
        out = [T(x, 1.25, w, [f"**{head}**"], 20), T(x, 1.68, w, [sub], 12, color=MUTED)]
        im = Image.open(img); ih = 2.0; iw = ih * im.width / im.height
        out.append(PIC(img, x, 2.02, iw, ih))
        y = 2.02 + ih + 0.14
        for lead, body in items:
            t = T(x, y, w, [f"**{lead}** {body}"], 14); out.append(t); y += t["need"] + 0.08
        return out, y
    lb, yb = column(0.6, 5.85, "(b) 테스트 시 개입", "학습된 C13 · Celeb-DF v2 · 시드 3개 평균", f"{ctx['figdir']}/fig_teaser_panel_b.png", b)
    lc, yc = column(6.88, 5.85, "(c) 성능", "FF++ c23 학습 · 프레임 단위 AUC · 시드 3개 평균", f"{ctx['figdir']}/fig_teaser_panel_c.png", c)
    els += lb + lc
    ky = max(yb, yc) + 0.06
    kt = T(0.85, ky + 0.16, 11.63, [f"**{key[0]}**  {key[1]}"], 15)
    els.append(RBOX(0.6, ky, 12.13, kt["need"] + 0.34, TINT, None, rad=0.08)); els.append(kt)
    return els


# ---------------------------------------------------------------- PowerPoint writer
def _ppt(slide, els, layout_title=True):
    from pptx.util import Inches, Pt, Emu
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.enum.text import PP_ALIGN, MSO_ANCHOR, MSO_AUTO_SIZE
    from pptx.enum.dml import MSO_LINE_DASH_STYLE
    from pptx.dml.color import RGBColor
    from pptx.oxml.ns import qn
    E = lambda v: Emu(int(round(v * 914400))); rgb = RGBColor.from_string
    def font(r, size, bold, color, sub=False):
        f = r.font; f.size = Pt(size); f.bold = bold; f.name = LAT; f.color.rgb = rgb(color)
        rPr = r._r.get_or_add_rPr()
        if sub: rPr.set("baseline", "-25000")
        for tag, face in (("a:ea", EA), ("a:cs", LAT)):
            el = rPr.find(qn(tag))
            if el is None: el = rPr.makeelement(qn(tag), {}); rPr.append(el)
            el.set("typeface", face)
    def frame(tf, anchor=MSO_ANCHOR.TOP):
        tf.word_wrap = True; tf.auto_size = MSO_AUTO_SIZE.NONE; tf.vertical_anchor = anchor
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    def style(sh, fill, edge, lw, dash=False):
        sh.shadow.inherit = False
        if fill: sh.fill.solid(); sh.fill.fore_color.rgb = rgb(fill)
        else: sh.fill.background()
        if edge:
            sh.line.color.rgb = rgb(edge); sh.line.width = Pt(lw)
            if dash: sh.line.dash_style = MSO_LINE_DASH_STYLE.DASH
        else: sh.line.fill.background()
    for e in els:
        k = e["kind"]
        if k == "title":
            ph = slide.shapes.title
            ph.left, ph.top, ph.width, ph.height = E(e["x"]), E(e["y"]), E(e["w"]), E(e["h"])
            frame(ph.text_frame, MSO_ANCHOR.MIDDLE); ph.text_frame.word_wrap = False
            p = ph.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.LEFT
            for r_ in list(p.runs): r_._r.getparent().remove(r_._r)
            r = p.add_run(); r.text = e["text"]; font(r, e["size"], True, INK)
        elif k == "text":
            tb = slide.shapes.add_textbox(E(e["x"]), E(e["y"]), E(e["w"]), E(e["h"])); frame(tb.text_frame)
            for i, lines in enumerate(e["lines"]):
                p = tb.text_frame.paragraphs[0] if i == 0 else tb.text_frame.add_paragraph()
                p.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER}[e["align"]]
                p.line_spacing = Pt(LH * e["size"]); p.space_after = Pt(e["after"] * 72)
                for li, line in enumerate(lines):
                    if li: p.add_line_break()
                    for t, bold, sub, col in line:
                        r = p.add_run(); r.text = t; font(r, e["size"], bold, col or e["color"], sub)
        elif k == "pic":
            slide.shapes.add_picture(e["path"], E(e["x"]), E(e["y"]), E(e["w"]), E(e["h"]))
        elif k == "poly":
            fb = slide.shapes.build_freeform(int(E(e["pts"][0][0])), int(E(e["pts"][0][1])), scale=1.0)
            fb.add_line_segments([(int(E(x)), int(E(y))) for x, y in e["pts"][1:]], close=True); sh = fb.convert_to_shape()
            style(sh, e["fill"], e["edge"], e["lw"], e["dash"])
        elif k == "rbox":
            sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, E(e["x"]), E(e["y"]), E(e["w"]), E(e["h"]))
            sh.adjustments[0] = min(0.5, e["rad"] / min(e["w"], e["h"])); style(sh, e["fill"], e["edge"], e["lw"], e["dash"])
        elif k == "oval":
            sh = slide.shapes.add_shape(MSO_SHAPE.OVAL, E(e["cx"] - e["w"] / 2), E(e["cy"] - e["h"] / 2), E(e["w"]), E(e["h"])); style(sh, e["fill"], e["edge"], e["lw"])
        elif k == "badge":
            sh = slide.shapes.add_shape(MSO_SHAPE.OVAL, E(e["cx"] - e["d"] / 2), E(e["cy"] - e["d"] / 2), E(e["d"]), E(e["d"])); style(sh, NAVY, None, 0)
            frame(sh.text_frame, MSO_ANCHOR.MIDDLE); sh.text_frame.word_wrap = False
            p = sh.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER; r = p.add_run(); r.text = str(e["num"]); font(r, 12, True, "FFFFFF")


def notes_figure(slide, ctx):
    cap_ko, cap_en = captions(ctx)
    slide.notes_slide.notes_text_frame.text = (
        "그림 1 편집용 원본(1.7배 크기). 그림 전체가 그룹 'Figure 1' 하나다. 그룹을 선택하고 마우스 오른쪽 → '그림으로 저장'(SVG/EMF/PNG). "
        "논문에는 17 cm 폭으로 넣으면 글자가 설계 크기(6–7.5 pt)가 된다. 바로 쓸 그림은 results/figures/fig_teaser.png(400 dpi)·.pdf.\n\n"
        f"[국문 캡션] {cap_ko.replace('**', '')}\n\n[English caption] {cap_en}")


def build_slides(prs, ctx):
    for els, note in ((slide2(ctx), "번호판(왼쪽)과 흐름 설명(오른쪽). 상세 표: docs/figure1_guide.md 1·5절."),
                      (slide3(ctx), "(b)·(c) 읽는 법과 핵심 메시지. 상세: docs/figure1_guide.md 2–4절. 그림 원본은 슬라이드 1.")):
        s = prs.slides.add_slide(prs.slide_layouts[5])        # "Title Only": real title placeholder
        _ppt(s, els); s.notes_slide.notes_text_frame.text = note
    if os.environ.get("FIG_PREVIEW_DIR"):
        d = os.environ["FIG_PREVIEW_DIR"]
        for i, els in ((2, slide2(ctx)), (3, slide3(ctx))):
            issues = check(els); print(f"[guide] slide {i}: {len(issues)} issue(s)" + "".join(f"\n  ! {s}" for s in issues))
            preview(els, f"{d}/guide_slide{i}.png")


# ---------------------------------------------------------------- preview (matplotlib) and checks
def preview(els, out):
    import matplotlib.image as mpimg
    from matplotlib.patches import Polygon, FancyBboxPatch, Ellipse
    fig = plt.figure(figsize=(SW, SH), dpi=100); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    hx = lambda c: "#" + c
    for z, e in enumerate(els, start=1):
        k = e["kind"]
        if k == "title":
            ax.text(e["x"], e["y"] + e["h"] / 2, e["text"], fontproperties=_fp(e["size"], True), va="center", ha="left", color=hx(INK), zorder=z)
        elif k == "text":
            y = e["y"]
            for lines in e["lines"]:
                for line in lines:
                    x = e["x"]; base = y + 0.80 * LH * e["size"] / 72
                    for t, bold, sub, col in line:
                        sz = e["size"] * (0.66 if sub else 1.0)
                        ax.text(x, base + (0.25 * e["size"] / 72 if sub else 0), t, fontproperties=_fp(sz, bold), va="baseline", ha="left", color=hx(col or e["color"]), zorder=z)
                        x += _tw(t, sz, bold)
                    y += LH * e["size"] / 72
                y += e["after"]
        elif k == "pic":
            ax.imshow(mpimg.imread(e["path"]), extent=(e["x"], e["x"] + e["w"], e["y"] + e["h"], e["y"]), aspect="auto", zorder=z)
        elif k == "poly":
            ax.add_patch(Polygon(e["pts"], closed=True, facecolor=hx(e["fill"]), edgecolor=hx(e["edge"]), lw=e["lw"], ls=(0, (2, 1.5)) if e["dash"] else "-", zorder=z))
        elif k == "rbox":
            ax.add_patch(FancyBboxPatch((e["x"], e["y"]), e["w"], e["h"], boxstyle=f"round,pad=0,rounding_size={e['rad']}", facecolor=hx(e["fill"]),
                                        edgecolor=hx(e["edge"]) if e["edge"] else "none", lw=e["lw"], ls=(0, (2, 1.5)) if e["dash"] else "-", zorder=z))
        elif k == "oval":
            ax.add_patch(Ellipse((e["cx"], e["cy"]), e["w"], e["h"], facecolor=hx(e["fill"]), edgecolor=hx(e["edge"]) if e["edge"] else "none", lw=e["lw"], zorder=z))
        elif k == "badge":
            ax.add_patch(Ellipse((e["cx"], e["cy"]), e["d"], e["d"], facecolor=hx(NAVY), edgecolor="none", zorder=z))
            ax.text(e["cx"], e["cy"], str(e["num"]), fontproperties=_fp(12, True), color="white", ha="center", va="center", zorder=z + 0.5)
    ax.set_xlim(0, SW); ax.set_ylim(SH, 0); fig.savefig(out, dpi=110); plt.close(fig)


def _bbox(e):
    k = e["kind"]
    if k in ("title", "text", "pic", "rbox"): return (e["x"], e["y"], e["x"] + e["w"], e["y"] + (e["need"] if k == "text" else e["h"]))
    if k == "poly": xs, ys = zip(*e["pts"]); return (min(xs), min(ys), max(xs), max(ys))
    if k == "oval": return (e["cx"] - e["w"] / 2, e["cy"] - e["h"] / 2, e["cx"] + e["w"] / 2, e["cy"] + e["h"] / 2)
    if k == "badge": return (e["cx"] - e["d"] / 2, e["cy"] - e["d"] / 2, e["cx"] + e["d"] / 2, e["cy"] + e["d"] / 2)


def check(els):
    issues = []
    for e in els:
        b = _bbox(e)
        if b[0] < 0.5 - 1e-6 or b[2] > SW - 0.5 + 1e-6 or b[1] < 0.3 or b[3] > SH - 0.45: issues.append(f"margin: {e['kind']} {tuple(round(v, 2) for v in b)}")
        if e["kind"] == "text" and e["need"] > e["h"] + 1e-6: issues.append(f"text taller than its box: {e['need']:.2f} > {e['h']:.2f}")
        if e["kind"] == "text":
            for lines in e["lines"]:
                for line in lines:
                    lw = sum(run_w(r, e["size"]) for r in line)
                    if lw > e["w"] * SLACK + 1e-3: issues.append(f"line wider than {SLACK:.0%} of its box: {''.join(r[0] for r in line)[:30]}")
    solid = [e for e in els if e["kind"] in ("text", "pic", "badge", "title")]
    for i in range(len(solid)):
        for j in range(i + 1, len(solid)):
            a, b = _bbox(solid[i]), _bbox(solid[j])
            if a[0] < b[2] - 0.01 and b[0] < a[2] - 0.01 and a[1] < b[3] - 0.01 and b[1] < a[3] - 0.01: issues.append(f"overlap: {solid[i]['kind']} x {solid[j]['kind']} {tuple(round(v, 2) for v in a)} / {tuple(round(v, 2) for v in b)}")
    return issues


# ---------------------------------------------------------------- captions and the md guide
def captions(ctx):
    n, sg = ctx["NUM"], ctx["sgn"]
    ko = ("**그림 1.** 제안 모델 개요와 핵심 결과. (a) 입력 얼굴 영상은 RGB 스트림(EfficientNet-B4, 특징 맵 F)과 고주파(HF) 스트림(SRM 잔차 9채널 → HF CNN, 특징 맵 H)으로 "
          "처리된다. H는 영역별 1×1 투영 φₖ를 거쳐 5개 영역 사전 맵 P̃ₖ(템플릿)와 원소별로 곱해져 합산되고, 융합 블록 T와 전역 평균 풀링(GAP)을 거쳐 RGB 벡터와 결합된 뒤 "
          "선형 분류기가 조작 점수를 출력한다. 합성곱 블록은 3×3 합성곱–배치 정규화–ReLU로 구성된다. "
          f"(b) 학습된 모델에 대한 테스트 시 개입(Celeb-DF v2, 3개 시드 평균): HF 스트림을 비활성화하면 AUC가 {abs(n['ko_all']):.3f} 감소하지만, 입 영역을 폐색하면 {abs(n['occ_mouth']):.3f} 감소한다. "
          f"(c) FF++ c23으로 학습한 모델의 프레임 단위 AUC(막대는 무작위 수준 0.5에서 시작): 교차 데이터셋 Celeb-DF v2에서 {n['cdf_c01']:.3f} → {n['cdf_c13']:.3f}"
          f"(Holm 보정 p = {n['cdf_holm']:.3f}), 미학습 조작 FaceShifter에서 {n['fsh_c01']:.3f} → {n['fsh_c13']:.3f}(p = {n['fsh_p']:.3f}).")
    en = ("Figure 1. Overview of the proposed detector and key results. (a) The aligned face crop is processed by an RGB stream (EfficientNet-B4, feature map F) "
          "and a high-frequency (HF) stream (9-channel SRM residual → HF CNN, feature map H). H is projected per region by 1×1 convolutions φₖ, multiplied "
          "element-wise by the five template region priors P̃ₖ and summed; the fusion block T and global average pooling (GAP) turn it into a vector that is "
          "concatenated with the RGB vector, and a linear classifier outputs the manipulation score. Each conv block is 3×3 conv–BN–ReLU. "
          f"(b) Test-time interventions on the trained model (Celeb-DF v2, mean of three seeds): disabling the HF stream lowers AUC by {abs(n['ko_all']):.3f}, "
          f"whereas occluding the mouth region lowers it by {abs(n['occ_mouth']):.3f}. (c) Frame-level AUC after FF++ c23 training (bars start at chance, 0.5): "
          f"Celeb-DF v2 {n['cdf_c01']:.3f} → {n['cdf_c13']:.3f} (Holm-corrected p = {n['cdf_holm']:.3f}); FaceShifter {n['fsh_c01']:.3f} → {n['fsh_c13']:.3f} (p = {n['fsh_p']:.3f}).")
    return ko, en


def write_md(ctx, path):
    n, sg, meta, N = ctx["NUM"], ctx["sgn"], ctx["meta"], ctx["N"]
    flow, legend, b, c, key = content(ctx)
    cap_ko, cap_en = captions(ctx)
    u = lambda s: s.replace("_k", "ₖ")
    ff, cd = N["ff_sample"], N["cdf_sample"]
    esc = lambda s: str(s).replace("_", "\\_")
    ff_id, cd_id = esc(ff["video_id"]), esc(cd["video_id"])
    qa_ok = ctx["qa_issues"] == 0
    rows = [
        ("①", "Input face crop", "얼굴 랜드마크로 정렬해 자른 RGB 프레임. 같은 영상이 두 스트림에 들어간다", "256×256×3"),
        ("②", "EfficientNet-B4 (RGB stream)", "ImageNet으로 사전학습한 합성곱 신경망. 색·질감·형태 단서를 담은 특징 맵 F를 만든다", "F: 8×8×1792"),
        ("③", "GAP → 1792-d", "전역 평균 풀링(GAP)으로 모든 위치를 평균 내어 벡터로 줄인다", "1792"),
        ("④", "SRM residual (9 channels)", "고정 SRM 고역통과 필터 3종을 R·G·B 각 채널에 적용해 미세한 질감·잡음(고주파 잔차)만 남긴다. 그림은 9채널 절댓값 평균", "256×256×9"),
        ("⑤", "HF CNN → H", "합성곱 블록 4개(stride 1·2·2·2, 16→32→48→56채널)와 1×1 합성곱으로 고주파 특징 맵 H를 만든다", "H: 32×32×56"),
        ("⑥", "Region prior P̃ₖ (template)", "평균 얼굴에서 만든 5개 영역(경계 밴드·눈·코·입·피부)의 소프트 마스크. 모든 프레임에 같은 템플릿을 쓰고 32×32로 줄여 쓴다. 왼쪽 사진은 이 영역을 샘플 얼굴에 겹친 것", "5×32×32"),
        ("⑦", "⊙ → Gated HF map, Σₖ P̃ₖ ⊙ φₖ(H)", "영역마다 1×1 합성곱 φₖ로 H를 투영하고 그 영역의 맵 P̃ₖ를 원소별로 곱한 뒤 5개를 더한다. 그림은 채널 방향 L2 크기", "32×32×56"),
        ("⑧", "Fusion T → GAP → 128-d", "합성곱 블록 2개(stride 2)로 8×8×128 맵을 만든 뒤 GAP로 벡터화한다", "128"),
        ("⑨", "Concat · Linear → Fake (score)", f"두 벡터를 이어 붙인 1920차원 특징을 선형 분류기에 넣고 softmax로 조작 점수를 낸다. 예시 프레임의 점수는 {n['p_fake']:.2f}", "2 (원본/조작)"),
        ("⑩", "Conv block (3×3)", "합성곱 블록의 구성: 3×3 합성곱 → 배치 정규화(BN) → ReLU. HF CNN은 4개, T는 2개", "—"),
    ]
    legend_md = [("파란 사다리꼴", "RGB 스트림의 신경망 블록. 오른쪽으로 좁아지는 모양은 공간 해상도가 줄어드는 것을 뜻한다"),
                 ("주황 사다리꼴", "HF 스트림의 신경망 블록(HF CNN, 융합 블록 T)"),
                 ("회색 직육면체", "특징 텐서. 위의 숫자는 높이×너비×채널, 기울임 글자 F·H는 논문 식 (1)의 기호"),
                 ("둥근 회색 상자", "연산 블록(GAP, 결합·선형 분류기)"),
                 ("원 안의 점(⊙)", "원소별 곱. 여기서는 영역 사전 맵으로 HF 특징을 게이팅한다"),
                 ("사진·열지도", "실제 샘플 영상과 학습된 모델(C13, 시드 0)의 중간 출력"),
                 ("빨간 글씨", "모델 출력과 핵심 수치"),
                 ("점선 상자·점선", "합성곱 블록 확대 설명과 그 연결선"),
                 ("꺾인 화살표", "데이터 흐름. 입력은 두 갈래로 나뉘고, HF 벡터는 위로 올라가 분류기에서 RGB 벡터와 합쳐진다")]
    gloss = [("RGB", "컬러 영상의 빨강·초록·파랑 채널. RGB 스트림은 원래 영상을 그대로 보는 경로"), ("HF", "high-frequency, 고주파. 영상의 미세한 질감·잡음 성분"),
             ("SRM", "Spatial Rich Model. 영상 위조 분석에 쓰는 고정 고역통과 필터 묶음"), ("CNN", "합성곱 신경망(convolutional neural network)"),
             ("GAP", "전역 평균 풀링(global average pooling). 특징 맵의 모든 위치를 평균 내어 벡터로 만든다"), ("BN", "배치 정규화(batch normalization)"),
             ("ReLU", "음수를 0으로 바꾸는 활성화 함수"), ("F, H", "RGB 특징 맵, 고주파 특징 맵(논문 식 (1))"),
             ("P̃ₖ", "영역 k(경계 밴드·눈·코·입·피부)의 사전 맵. 0–1 값의 부드러운 마스크"), ("φₖ", "영역 k 전용 1×1 합성곱(투영)"), ("T", "융합 합성곱 블록"),
             ("⊙, Σₖ", "원소별 곱, 5개 영역에 대한 합"), ("score", "모델이 낸 조작 점수(softmax 확률). (c)의 p는 통계 검정의 p값이다"),
             ("AUC", "ROC 곡선 아래 면적. 0.5는 무작위, 1은 완벽한 판별"), ("ΔAUC", "두 조건의 AUC 차이(개입 후 − 개입 전, 또는 C13 − C01)"),
             ("FF++ c23", "FaceForensics++의 c23(가벼운 압축) 판. 학습에 사용"), ("Celeb-DF v2", "학습에 쓰지 않은 다른 딥페이크 데이터셋(교차 데이터셋 평가)"),
             ("FaceShifter", "FF++에 들어 있지만 학습에서 뺀 조작 기법(미학습 조작 평가)"), ("C01, C13", "실험 조건 코드. C01 = RGB만 쓰는 기준 모델, C13 = 제안 모델"),
             ("Holm 보정", "여러 비교를 함께 검정할 때 p값을 보수적으로 조정하는 방법"), ("계층적 부트스트랩", "시드와 테스트 영상을 다시 뽑아 차이의 신뢰구간과 p값을 구하는 방법")]
    L = []
    L += ["# 12. 그림 1(대표 그림)의 구성 요소와 흐름", "",
          "> 이 문서는 `scripts/fig_teaser.py`가 그림·PPT와 함께 생성한다(설명 내용은 `scripts/fig_teaser_guide.py`). 그림을 고치면 같은 명령으로 다시 만든다.",
          "> 대상: 논문 그림 1 `results/figures/fig_teaser.png`·`.pdf`, 편집용 `results/paper/fig_teaser.pptx`(슬라이드 1 그림, 2–3 이 문서의 요약).", "",
          "## 0. 한눈에 보기", "",
          "- **(a) 모델 흐름.** 정렬된 얼굴 영상이 RGB 스트림과 고주파(HF) 스트림에 동시에 들어간다. HF 특징은 얼굴 5개 영역의 사전 맵으로 게이팅된 뒤 128차원 벡터로 요약되고, "
          "RGB 1792차원 벡터와 이어 붙여 선형 분류기가 조작 점수를 낸다.",
          f"- **(b) 테스트 시 개입.** 학습이 끝난 모델에서 HF 스트림을 끄면 Celeb-DF v2 AUC가 {abs(n['ko_all']):.3f} 줄지만, 입력의 입 영역을 흐리면 {abs(n['occ_mouth']):.3f} 줄어든다.",
          f"- **(c) 성능.** FF++ c23으로 학습했을 때 제안 모델(C13)은 기준 모델(C01)보다 Celeb-DF v2에서 {n['cdf_d']:.3f}, FaceShifter에서 {n['fsh_d']:.3f} 높다.", "",
          "![그림 1 번호판: 번호는 1절 표와 대응한다](../results/figures/fig_teaser_numbered.png)", "",
          "## 1. (a) 모델 흐름: 번호 순서", "",
          "| 번호 | 그림 표기 | 하는 일 | 출력 크기 |", "|---|---|---|---|"]
    L += [f"| {a} | {b_} | {c_} | {d} |" for a, b_, c_, d in rows]
    L += ["", "**흐름 요약.** ① → ② → ③이 RGB 경로, ① → ④ → ⑤ → ⑦ → ⑧이 HF 경로다. ⑥은 ⑦의 게이트 입력이고, ③과 ⑧이 ⑨에서 만난다. "
          "이 흐름은 논문 식 (1) ŷ = W · [GAP(F) ; GAP(T(Σₖ P̃ₖ ⊙ φₖ(H)))]과 같다.", "",
          "## 2. (b) 테스트 시 개입 읽는 법", "",
          "- **무엇을 했나.** 학습이 끝난 C13(시드 3개)에서 테스트할 때만 경로 하나를 끄거나 입력 영상의 한 영역을 지우고, Celeb-DF v2 프레임 AUC의 변화(ΔAUC = 개입 후 − 개입 전)를 쟀다. 값은 시드 3개 평균이다.",
          f"- **위 사진(HF off).** HF 스트림의 영역 게이트 출력을 모두 0으로 두었다. ΔAUC {sg(n['ko_all'])}. 고주파 경로가 최종 판단에 주는 기여가 작다.",
          f"- **아래 사진(입 영역 흐림).** 입 영역(프레임별 랜드마크로 만든 마스크, 없으면 템플릿)을 가우시안 블러(σ = 4, 가장자리 2 px 페더)로 지웠다. 붉은 점선이 지운 영역이다. "
          f"ΔAUC {sg(n['occ_mouth'])}. HF 스트림을 꺼도 거의 변하지 않으므로, 이 하락은 주로 RGB 스트림이 입 주변 내용에 의존하기 때문으로 해석된다.",
          f"- 사진은 Celeb-DF v2 합성 영상 한 프레임({cd_id}, 프레임 {cd['frame_idx']})이고, ΔAUC는 테스트 집합 전체(518영상)에서 계산했다.", "",
          "## 3. (c) 성능 읽는 법", "",
          "- C01은 RGB 스트림만 쓰는 기준 모델(EfficientNet-B4), C13은 제안 모델이다. 둘 다 FF++ c23으로 같은 레시피·시드 3개로 학습했다.",
          "- 막대 길이는 AUC 0.5(무작위 수준)부터 잰다. 아래 눈금이 0.5–0.8이다.",
          f"- **Celeb-DF v2**(학습에 쓰지 않은 데이터셋): {n['cdf_c01']:.3f} → {n['cdf_c13']:.3f}, ΔAUC {sg(n['cdf_d'])}(계층적 부트스트랩, Holm 보정 p = {n['cdf_holm']:.3f}). 사전 등록 1차 비교다.",
          f"- **FaceShifter**(학습에 쓰지 않은 조작): {n['fsh_c01']:.3f} → {n['fsh_c13']:.3f}, ΔAUC {sg(n['fsh_d'])}(보정 전 p = {n['fsh_p']:.3f}).",
          f"- ΔAUC는 반올림 전 평균으로 계산했다. 그래서 표시값끼리 뺀 값(FaceShifter {n['fsh_c13']:.3f} − {n['fsh_c01']:.3f} = {round(n['fsh_c13'], 3) - round(n['fsh_c01'], 3):.3f})과 ΔAUC({sg(n['fsh_d'])})는 0.001 다를 수 있다.", "",
          "## 4. 핵심 메시지", "", key[1] + " (논문 3.4절, 4절)", "",
          "## 5. 표기 규칙", "", "| 모양·색 | 뜻 |", "|---|---|"]
    L += [f"| {a} | {b_} |" for a, b_ in legend_md]
    L += ["", "## 6. 기호·약어", "", "| 기호·약어 | 풀이 |", "|---|---|"]
    L += [f"| {a} | {b_} |" for a, b_ in gloss]
    L += ["", "## 7. 그림에서 생략한 요소", "",
          "- **학습 때만 쓰는 보조 헤드와 손실.** RGB 밀집 보조 헤드(16×16 특징에서 1×1 합성곱)와 HF 헤드(H에서 1×1 합성곱), 손실 CE_dense·MIL_RGB·MIL_HF는 추론에 쓰이지 않아 뺐다. "
          "전체 구조는 `results/paper/fig_architecture.pptx`에 있다.",
          "- **HF 브랜치 안의 공유 1×1 합성곱 φ.** H에 포함된 것으로 보고 따로 그리지 않았다. 영역별 투영 φₖ는 게이트된 맵의 식에 나온다.",
          "- **구현 세부.** 사전 맵의 해상도 변환(64×64 → 32×32 평균 풀링), SRM의 fp32 계산, 입력 정규화.", "",
          "## 8. 레이아웃 규칙과 자동 점검 결과", "",
          "- 두 행의 중심선(RGB y = 0.84 in, HF y = 2.02 in)에 모든 블록의 앞면 중심을 맞췄다.",
          f"- HF 행 8개 요소 사이 간격은 모두 같다({meta['gap']:.3f} in). RGB 행도 같은 간격을 쓴다.",
          "- 왼쪽 끝선(x = 1.12 in)은 EfficientNet-B4·SRM 잔차·영역 사전 오버레이가, 오른쪽 끝선(x = 5.22 in)은 분류기·GAP·확대 상자가 공유한다.",
          f"- 게이트(⊙)의 중심과 5개 사전 맵 묶음의 중심이 같은 x({meta['node_cx']:.3f} in)에 있어 연결 화살표가 수직이다.",
          "- 같은 행의 캡션은 같은 기준선에 놓았다(HF 행, 하단 행과 (c)의 눈금).",
          ("- 자동 점검: 서로 다른 요소의 겹침, 화살표의 요소 관통, 선 교차, 여백 위반이 모두 0건이다" if qa_ok else f"- 자동 점검: 문제 {ctx['qa_issues']}건") +
          "(`results/figures/fig_teaser_qa.txt`).", "",
          "## 9. 캡션", "", "**국문**", "", cap_ko, "", "**English**", "", cap_en, "",
          "## 10. 파일과 편집 방법", "", "| 파일 | 용도 |", "|---|---|",
          "| `results/figures/fig_teaser.png`(400 dpi), `.pdf`(벡터) | 논문에 바로 넣는 그림. 2단 전체 폭 17 cm 기준으로 설계했다 |",
          "| `results/paper/fig_teaser.pptx` 슬라이드 1 | 편집용 원본. 그림 전체가 그룹 하나이며 1.7배 크기로 그려져 있다. 그룹을 선택하고 마우스 오른쪽 → '그림으로 저장'(SVG·EMF·PNG). 논문에 17 cm 폭으로 넣으면 글자가 설계 크기 6–7.5 pt가 된다 |",
          "| 슬라이드 2–3 | 이 문서의 요약(흐름·표기 규칙, (b)·(c) 읽는 법, 핵심 메시지) |",
          "| `results/figures/fig_teaser_numbered.png` | 번호판(설명용) |",
          "| `scripts/fig_teaser_assets.py` | 샘플 이미지와 모델 중간 출력 추출(C13 시드 0 추론, GPU 필요) |",
          "| `scripts/fig_teaser.py`, `scripts/fig_teaser_guide.py` | 레이아웃·렌더링·자동 점검, 설명 슬라이드와 이 문서 생성 |", "",
          "다시 만들기: `.venv/bin/python scripts/fig_teaser.py`(자산을 바꿨으면 먼저 `scripts/fig_teaser_assets.py`). "
          "글꼴은 그림이 Times New Roman, 설명 슬라이드가 Arial + 맑은 고딕이다. ⊙ 기호는 도형으로 그려 글꼴과 무관하고, 식 안의 ⊙ 글자는 PowerPoint가 대체 글꼴로 표시한다.", "",
          "## 11. 근거 자료", "", "| 내용 | 근거 |", "|---|---|",
          "| 구조·크기 | `src/models/detector.py`, `src/models/hf_branch.py`, `configs/conditions/C13.yaml`(게이트 G_k = P̃_k, HF 항만 융합) |".replace("G_k", "Gₖ").replace("P̃_k", "P̃ₖ"),
          "| 영역 사전 맵 | `src/data/priors.py`(경계 밴드 o = −4, d = 12, 기관 팽창 r = 10, σ = 4, 템플릿 랜드마크) |",
          f"| 샘플 | (a) FF++ c23 테스트 Deepfakes {ff_id} 프레임 {ff['frame_idx']}, (b) Celeb-DF v2 {cd_id} 프레임 {cd['frame_idx']} |",
          "| (b) 수치 | `results/summary/region_deltas.csv`(C13, CDFv2-test, ko:all, occ-blur:mouth, 시드 3개 평균) |",
          "| (c) 수치 | `results/summary/stats_primary.csv`(P1, frame) |", "",
          "## 변경 이력", "", "| 날짜 | 내용 |", "|---|---|",
          "| 2026-10-24 | 초판. 그림 정렬 재설계(레이아웃 엔진·자동 점검), 표기를 논문 식 (1)과 통일(F, H, φₖ, P̃ₖ), (a) 출력 표기를 score로 바꿔 (c)의 p값과 구분, (c)에 0.5–0.8 눈금 추가, 설명 슬라이드 2–3 추가 |", ""]
    open(path, "w", encoding="utf-8").write("\n".join(L))
