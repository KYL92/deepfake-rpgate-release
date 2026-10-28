#!/usr/bin/env python
"""Table 1 of the KSIIS paper: ablation study in the ✓/✗ style (component columns | metric columns), three blocks
(a) components, (b) region prior map, (c) gate / supervision variants, all relative to the proposed model C13.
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
    ("(a)", ["HF 스트림", "영역 게이팅", "보조 CE", "영역 MIL"],
     [("C13", [1, 1, 1, 1]), ("C17", [1, 1, 1, 0]), ("C02", [1, 0, 0, 0]), ("C01", [0, 0, 0, 0])]),
    ("(b)", ["경계 밴드", "기관 분리", "위치 정보", "고정 템플릿"],
     [("C13", [1, 1, 1, 1]), ("C13L", [1, 1, 1, 0]), ("C14", [1, 0, 1, 1]), ("C16", [0, 0, 1, 1]), ("C23", [0, 0, 0, None])]),
    ("(c)", ["신뢰도 게이트", "마스크 감독"],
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
    out = ["**표 1.** 절제 실험(ablation): 구성 요소에 따른 프레임 단위 AUC(FF++ c23 학습, 3개 시드 평균). (a) 구성 요소, (b) 영역 사전 맵, (c) 게이트·감독 변형", ""]
    for lab, cols, rows in BLOCKS:
        out.append("| " + " | ".join([lab] + cols + [m for _, m in METRICS]) + " |")
        out.append("|" + "|".join([":-:"] * (1 + len(cols) + len(METRICS))) + "|")
        for code, flags in rows:
            out.append("| " + " | ".join([code] + [MARK[f] for f in flags] + [cell(cm, pv, code, es) for es, _ in METRICS]) + " |")
        out.append("")
    out.append("주: ✓ 사용, ✗ 미사용, – 해당 없음. HF 스트림: SRM 잔차를 처리하는 고주파 갈래. 영역 게이팅: 영역 사전 맵으로 고주파 특징을 영역별로 곱해 합하는 단계(식 (1)). "
               "보조 CE: RGB 16×16 특징의 위치마다 진위를 맞히게 하는 밀집 보조 교차 엔트로피. 영역 MIL: 영역 점수 중 하나 이상이 조작 단서를 담도록 하는 다중 인스턴스 학습 손실. "
               "경계 밴드·기관 분리: 얼굴 윤곽 띠, 눈·코·입·피부를 각각 별도 맵으로 둠. 위치 정보: 맵이 얼굴의 특정 위치를 가리킴(✗는 균일 맵). "
               "고정 템플릿: 평균 얼굴로 만든 같은 맵을 모든 프레임에 씀(✗는 프레임별 랜드마크). 신뢰도 게이트: 게이트에 RGB 보조 헤드의 확신도 c로 만든 (1 − c)를 곱함. "
               "마스크 감독: 조작 마스크로 만든 영역 라벨로 학습. "
               f"* C13과의 차이 p < 0.05(계층적 부트스트랩, CDF-v2는 사전 등록 비교의 Holm 보정 p). 나머지 차이는 모두 p ≥ {min(ns):.3f}. "
               f"시드 간 표준편차는 FF++ ≤ {max(sds['FFc23-test']):.3f}, FSh {min(sds['FSh-test']):.3f}–{max(sds['FSh-test']):.3f}, "
               f"CDF-v2 {min(sds['CDFv2-test']):.3f}–{max(sds['CDFv2-test']):.3f}이며 시드별 값은 그림 2에 있다.")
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
        s = t.index("**표 1.**"); e = t.index("**표 2.**")
        t = t[:s] + block + "\n\n" + t[e:]
        open(a.write_md, "w", encoding="utf-8").write(t)
        print("Table 1 replaced in", a.write_md)
    print(block)


if __name__ == "__main__":
    main()
