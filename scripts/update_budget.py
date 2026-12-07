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
print("# Budget status (runs/*/perf.json)\n")
print(f"Finished runs: {len(df)}, total {df.gpu_h.sum():.1f} GPU-h, mean per run {df.gpu_h.mean():.2f} (range {df.gpu_h.min():.2f}–{df.gpu_h.max():.2f}), mean {df.v_train.mean():.0f} img/s, OOM {int(df.oom.sum())}, resumes {int(df.resumes.sum())}\n")
g = df.groupby(["stage", "condition"]).agg(n=("gpu_h", "size"), gpu_h_mean=("gpu_h", "mean"), gpu_h_sum=("gpu_h", "sum"), img_s=("v_train", "mean"), mem_gib=("mem", "max")).round(2)
g = g.reset_index()
print("| " + " | ".join(g.columns) + " |\n|" + "---|" * len(g.columns))
for _, r in g.iterrows():
    print("| " + " | ".join(str(v) for v in r.values) + " |")
print(f"\nRemaining Tier 1 runs = condition list in run_tier1.sh (S1′ 9 conditions × 3 + LOMO 24 + C19 3 = 54) − finished {len(df[df.stage.isin(['S1','S5'])])}.")
