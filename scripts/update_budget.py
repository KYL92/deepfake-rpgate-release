#!/usr/bin/env python
"""Budget table from runs/*/perf.json (protocol Step 3.4): GPU-h per run by condition/stage, totals, projection."""
import glob, json, os
import pandas as pd
rows = []
for p in glob.glob("runs/*/perf.json"):
    d = json.load(open(p)); rid = os.path.basename(os.path.dirname(p))
    if rid.startswith("smoke"):
        continue
    rows.append(dict(run_id=rid, condition=d.get("condition"), gpu_h=d.get("gpu_h"), v_train=d.get("v_train"), mem=d.get("max_mem_reserved_gib"), oom=d.get("oom"), resumes=d.get("resumes")))
df = pd.DataFrame(rows)
if len(df) == 0:
    print("no finished runs"); raise SystemExit
df["stage"] = df.run_id.str.split("_").str[0]
print("# 예산 현황 (runs/*/perf.json)\n")
print(f"완료 실행 {len(df)}회, 합계 {df.gpu_h.sum():.1f} GPU-h, 1회 평균 {df.gpu_h.mean():.2f} (범위 {df.gpu_h.min():.2f}–{df.gpu_h.max():.2f}), 평균 {df.v_train.mean():.0f} img/s, OOM {int(df.oom.sum())}, 재개 {int(df.resumes.sum())}\n")
g = df.groupby(["stage", "condition"]).agg(n=("gpu_h", "size"), gpu_h_mean=("gpu_h", "mean"), gpu_h_sum=("gpu_h", "sum"), img_s=("v_train", "mean"), mem_gib=("mem", "max")).round(2)
g = g.reset_index()
print("| " + " | ".join(g.columns) + " |\n|" + "---|" * len(g.columns))
for _, r in g.iterrows():
    print("| " + " | ".join(str(v) for v in r.values) + " |")
print(f"\nTier 1 남은 실행 수 추정은 run_tier1.sh의 조건 목록(S1′ 9조건 × 3 + LOMO 24 + C19 3 = 54) − 완료 {len(df[df.stage.isin(['S1','S5'])])}.")
