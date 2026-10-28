#!/usr/bin/env python
"""B-T template: mean LM1 81-point shape over FF++ train frames -> convex hull SDF -> templates/sdf_BT*.npy"""
import argparse, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src.data.priors import signed_distance

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", default="data/manifests/ffc23.csv")
ap.add_argument("--out", default="datasets/derived/templates/sdf_BT.npy")
ap.add_argument("--split", default="train")
a = ap.parse_args()
df = pd.read_csv(a.manifest, dtype={"video_id": str, "target_id": str, "source_id": str}, keep_default_na=False)
df = df[(df.split == a.split) & (df.lm_source == "LM1")]
acc, n = np.zeros((81, 2)), 0
for p, g in df.groupby("prior_path"):
    lm = np.load(os.path.join(os.path.dirname(p), "lm81.npy"))
    rows = g.prior_row.astype(int).values
    pts = lm[rows]
    ok = np.isfinite(pts).all((1, 2))
    acc += pts[ok].sum(0); n += int(ok.sum())
mean_shape = acc / n
sdf = signed_distance(mean_shape, 256)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
np.save(a.out, sdf.astype(np.float32))
np.save(a.out.replace(".npy", "_mean_lm81.npy"), mean_shape.astype(np.float32))
print(f"template from {n} frames ({df.video_id.nunique()} videos) -> {a.out}; hull frac {(sdf<=0).mean():.3f}")
