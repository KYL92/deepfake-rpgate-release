#!/usr/bin/env python
"""Collect Tier 1 results into results/summary/ (CSV + tier1_summary.md with plain-language column notes):
  per-run table (A_val metrics from results/metrics.csv, 19-point test-AUC mean from oracle_test_log.csv, val trajectory,
  GPU-h, module weight norms), condition x eval-set means over seeds, LOMO table, budget, and — when present — the region
  analyses of scripts/eval_regions.py (knockout / occlusion / prior-swap ΔAUC from results/metrics_regions.csv, Grad-CAM
  concentration ratios from runs/*/cam/). C1 = the R0 runs R0_C01_FFc23_s{0,1,2}.
Usage: python scripts/collect_results.py [--out results/summary]
"""
import argparse, glob, json, os
import numpy as np, pandas as pd

SETS = ["FFc23-test", "FSh-test", "CDFv2-test"]
METHODS = ["DF", "F2F", "FaceSwap", "NT"]
REGIONS = ["band", "eyes", "nose", "mouth", "skin"]
PLANNED = 54
C1_RUNS = {f"R0_C01_FFc23_s{s}" for s in range(3)}


def finished(run_id: str) -> bool:
    d = f"runs/{run_id}"
    # perf.json is written at the end of training and ckpt_last.pth is removed then; ckpt_best.pth is not required, so the
    # summary can be rebuilt from a copy without checkpoints (the lab release)
    return os.path.exists(f"{d}/perf.json") and not os.path.exists(f"{d}/ckpt_last.pth")


def md(df: pd.DataFrame, nd: int = 3) -> str:
    if len(df) == 0:
        return "_(없음)_\n"
    f = df.copy()
    for c in f.columns:
        if f[c].dtype.kind == "f":
            f[c] = f[c].map(lambda v: "" if pd.isna(v) else f"{v:.{nd}f}")
    lines = ["| " + " | ".join(map(str, f.columns)) + " |", "|" + "---|" * len(f.columns)]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in f.values]
    return "\n".join(lines) + "\n"


def tier_runs(m: pd.DataFrame) -> pd.DataFrame:
    keep = (m.stage.isin(["S1", "S5"]) | m.run_id.isin(C1_RUNS)) & ~m.run_id.str.endswith("_dup")
    m = m[keep & m.run_id.map(finished)].copy()
    m.loc[m.run_id.isin(C1_RUNS), "stage"] = "S1"
    m["holdout"] = m["holdout"].fillna("").astype(str)
    return m


def oracle_summary(run_id: str) -> pd.DataFrame:
    p = f"runs/{run_id}/oracle_test_log.csv"
    if not os.path.exists(p):
        return pd.DataFrame()
    o = pd.read_csv(p)
    if "method" in o.columns:
        o = o[o.method == "all"]
    g = o.groupby("eval_set")["frame_auc"]
    return pd.DataFrame({"run_id": run_id, "eval_set": g.size().index, "n_points": g.size().values, "mean19": g.mean().values, "max19": g.max().values,
                         "last5": o.sort_values("point").groupby("eval_set")["frame_auc"].apply(lambda s: s.tail(5).mean()).reindex(g.size().index).values})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results/summary"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    m = pd.read_csv("results/metrics.csv")
    m = m[(m.perturb == "none") & (m.prior_mode == "na") & (m.subset == "all") & (m.ckpt_select == "val")]
    m = tier_runs(m).drop_duplicates(["run_id", "eval_set", "level"], keep="last")
    runs = sorted(m.run_id.unique())
    # --- per-run table --------------------------------------------------------------------------------------------
    fr = m[m.level == "frame"].pivot_table(index=["run_id", "stage", "condition", "holdout", "seed"], columns="eval_set", values="auc").reset_index()
    vi = m[m.level == "video"].pivot_table(index="run_id", columns="eval_set", values="auc").add_prefix("video:").reset_index()
    per_run = fr.merge(vi, on="run_id", how="left")
    perf = {r: json.load(open(f"runs/{r}/perf.json")) for r in runs}
    per_run["gpu_h"] = per_run.run_id.map(lambda r: perf[r].get("gpu_h"))
    per_run["best_point"] = per_run.run_id.map(lambda r: perf[r].get("best_point"))
    per_run["w_phi_k"] = per_run.run_id.map(lambda r: (perf[r].get("module_norms") or {}).get("phi_k"))
    per_run["w_tail"] = per_run.run_id.map(lambda r: (perf[r].get("module_norms") or {}).get("tail"))
    per_run["gate_G"] = per_run.run_id.map(lambda r: perf[r].get("gate_mean_last"))
    orc = pd.concat([oracle_summary(r) for r in runs], ignore_index=True) if runs else pd.DataFrame()
    if len(orc):
        o19 = orc.pivot_table(index="run_id", columns="eval_set", values="mean19").add_prefix("mean19:").reset_index()
        per_run = per_run.merge(o19, on="run_id", how="left")
    vl = []
    for r in runs:
        p = f"runs/{r}/val_log.csv"
        if os.path.exists(p):
            v = pd.read_csv(p); vl.append({"run_id": r, "val_best": v.val_frame_auc.max(), "val_mean19": v.val_frame_auc.mean(), "n_points": len(v)})
    if vl:
        per_run = per_run.merge(pd.DataFrame(vl), on="run_id", how="left")
    per_run.to_csv(f"{a.out}/per_run.csv", index=False)
    # --- condition means (S1) and LOMO (S5) -----------------------------------------------------------------------
    s1 = per_run[per_run.stage == "S1"]
    cols = [c for c in SETS + [f"FFc23-test:{x}" for x in METHODS] + [f"mean19:{s}" for s in SETS] if c in s1.columns]
    cond = s1.groupby("condition")[cols].agg(["mean", "std", "count"])
    cond.columns = [f"{c}|{s}" for c, s in cond.columns]
    cond = cond.reset_index(); cond.to_csv(f"{a.out}/condition_means.csv", index=False)
    s5 = per_run[per_run.stage == "S5"].copy()
    if len(s5):
        s5["holdout_auc"] = [r.get(f"FFc23-test:{h}", np.nan) for h, (_, r) in zip(s5.holdout, s5.iterrows())]
        lomo = s5.groupby(["condition", "holdout"])[["holdout_auc", "CDFv2-test", "FSh-test"]].agg(["mean", "std", "count"])
        lomo.columns = [f"{c}|{s}" for c, s in lomo.columns]; lomo = lomo.reset_index(); lomo.to_csv(f"{a.out}/lomo.csv", index=False)
    else:
        lomo = pd.DataFrame()
    # --- region analyses ---------------------------------------------------------------------------------------------
    reg_tables = {}
    if os.path.exists("results/metrics_regions.csv"):
        r = pd.read_csv("results/metrics_regions.csv")
        r = r[(r.subset == "all") & (r.level == "frame")].drop_duplicates(["run_id", "eval_set", "perturb", "prior_mode"], keep="last")
        r = r[r.run_id.map(finished)].copy(); r["holdout"] = r["holdout"].fillna("").astype(str)
        base = r[(r.perturb == "none") & (r.prior_mode == "na")].set_index(["run_id", "eval_set"])["auc"]
        r["auc0"] = [base.get((i, e), np.nan) for i, e in zip(r.run_id, r.eval_set)]
        r["delta"] = r.auc - r.auc0
        r["kind"] = np.where(r.prior_mode != "na", "swap:" + r.prior_mode.astype(str), r.perturb)
        r = r[r.kind != "none"]
        r.to_csv(f"{a.out}/region_deltas_per_run.csv", index=False)
        agg = r.groupby(["condition", "holdout", "kind", "eval_set"])["delta"].agg(["mean", "std", "count"]).reset_index()
        agg.to_csv(f"{a.out}/region_deltas.csv", index=False)
        for kind_prefix, name in (("ko:", "knockout"), ("occ-blur:", "occlusion_blur"), ("occ-mean:", "occlusion_mean"), ("swap:", "swap")):
            sub = agg[agg.kind.str.startswith(kind_prefix) & (agg.holdout == "")]
            if len(sub):
                sub = sub.assign(col=sub.kind.str.replace(kind_prefix, "", regex=False))
                reg_tables[name] = sub.pivot_table(index=["condition", "eval_set"], columns="col", values="mean").reset_index()
    cam_rows = []
    for p in glob.glob("runs/*/cam/*__cam.csv.gz"):
        run_id = p.split("/")[1]
        if not finished(run_id):
            continue
        c = pd.read_csv(p); es = os.path.basename(p).split("__")[0]
        cfg_cond = run_id.split("_")[1]
        taps = [t for t in ("rgb8", "fused") if f"mass_{t}_face" in c.columns]
        fk = c[c.label == 1]
        for t in taps:
            for k in REGIONS + ["face"]:
                fk[f"conc_{t}_{k}"] = fk[f"mass_{t}_{k}"] / fk[f"area_{k}"].clip(lower=1e-6)
            fk[f"conc_{t}_mask"] = fk[f"mass_{t}_mask"] / fk["area_mask"].clip(lower=1e-6)
            v = fk.groupby(["method", "vkey"])[[f"conc_{t}_{k}" for k in REGIONS + ["face", "mask"]]].mean().groupby("method").mean()
            for meth, row in v.iterrows():
                cam_rows.append({"run_id": run_id, "condition": cfg_cond, "eval_set": es, "tap": t, "method": meth, **{k.replace(f"conc_{t}_", ""): float(x) for k, x in row.items()}})
    cam = pd.DataFrame(cam_rows)
    if len(cam):
        cam.to_csv(f"{a.out}/cam_per_run.csv", index=False)
        cam_mean = cam.groupby(["condition", "tap", "eval_set", "method"])[REGIONS + ["face", "mask"]].mean().reset_index()
        cam_mean.to_csv(f"{a.out}/cam_concentration.csv", index=False)
    # --- budget ------------------------------------------------------------------------------------------------------
    bud = pd.DataFrame([{"run_id": r, "stage": per_run.set_index("run_id").loc[r, "stage"], "condition": perf[r].get("condition"), "gpu_h": perf[r].get("gpu_h"),
                         "img_s": perf[r].get("v_train"), "mem_gib": perf[r].get("max_mem_reserved_gib"), "oom": perf[r].get("oom"), "resumes": perf[r].get("resumes")} for r in runs])
    bud.to_csv(f"{a.out}/budget_runs.csv", index=False)
    # --- markdown ----------------------------------------------------------------------------------------------------
    n_done = len(runs); gpu_total = bud.gpu_h.sum() if len(bud) else 0.0
    L = [f"# Tier 1 결과 수집 ({pd.Timestamp.now():%Y-%m-%d %H:%M})\n",
         f"완료 실행 {n_done} / 계획 {PLANNED} (C1 3회는 R0 재사용), 합계 {gpu_total:.1f} GPU-h.\n",
         "## 용어\n",
         "| 약어 | 뜻 |\n|---|---|",
         "| A_val | 검증(val) frame AUC가 가장 높은 시점의 체크포인트로 잰 테스트 AUC(사전 등록 1차 지표) |",
         "| mean19 | 19개 평가 시점마다 잰 테스트 frame AUC의 평균(선택 방식과 무관한 궤적 요약, 보조 지표; 05 §6) |",
         "| frame / video AUC | 프레임 점수 / 영상별 프레임 평균 점수로 잰 ROC 아래 면적 |",
         "| FFc23-test | FaceForensics++ c23 테스트(실제 + DF·F2F·FaceSwap·NT), FFc23-test:X = 실제 대 조작 X만 |",
         "| FSh-test | FaceShifter(학습에 쓰지 않은 조작) 테스트 | ",
         "| CDFv2-test | Celeb-DF v2 테스트(교차 데이터셋) |",
         "| LOMO | leave-one-manipulation-out: 조작 하나를 학습에서 빼고 그 조작으로 평가 |",
         "| 영역 차단(knockout) | 테스트 시 영역 k의 게이트를 0으로 두었을 때의 AUC 변화(ΔAUC = 차단 − 기본) |",
         "| 영역 가림(occlusion) | RGB 입력에서 영역 k를 흐림(blur)·평균색(mean)으로 지웠을 때의 AUC 변화 |",
         "| prior 교체(swap) | B-R = 다른 프레임의 영역 prior, B-U = 균일 prior로 바꿔 넣었을 때의 AUC 변화 |",
         "| CAM 집중비 | Grad-CAM 질량 중 영역 k 안의 비율 ÷ 영역 k의 면적 비율(1 = 선호 없음) |",
         "| w_phi_k, w_tail | 영역별 HF 투영 φ_k와 HF 꼬리 합성곱의 평균 |가중치|(0이면 HF 경로가 죽은 것; 08 고장 점검) |\n",
         "## 1. 조건별 A_val frame AUC (시드 평균 ± 표준편차, n = 시드 수)\n"]
    show = cond[["condition"] + [c for c in cond.columns if c.endswith("|mean") or c.endswith("|std") or c.endswith("|count")]]
    L.append(md(show))
    L.append("\n## 2. 실행별\n"); L.append(md(per_run.drop(columns=[c for c in per_run.columns if c.startswith("video:")], errors="ignore")))
    if len(lomo):
        L.append("\n## 3. LOMO (hold-out 조작의 AUC = FFc23-test:hold-out)\n"); L.append(md(lomo))
    for name, t in reg_tables.items():
        L.append(f"\n## 영역 분석: {name} (ΔAUC = 개입 − 기본, 시드 평균; 음수 = 그 영역을 없애면 성능이 떨어짐)\n"); L.append(md(t))
    if len(cam):
        L.append("\n## CAM 집중비 (가짜 프레임, 영상 평균 → 조작 평균 → 시드 평균)\n"); L.append(md(cam_mean, 2))
    L.append("\n## 예산\n"); L.append(md(bud, 2))
    open(f"{a.out}/tier1_summary.md", "w").write("\n".join(L))
    print(f"[collect] {n_done} runs -> {a.out}/tier1_summary.md"); print(md(show))


if __name__ == "__main__":
    main()
