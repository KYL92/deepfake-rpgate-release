#!/usr/bin/env python
"""FF++ per-ID metadata and pair relations (protocol "P0 common rules" 1-4) from the c23 manifest.

Frame counts are the preprocessing grab-loop counts (n_decoded), widths/heights come from the decoder.
For every original ID a: N_a, W_a, H_a; per method m: fake video id, n_m, W_m, H_m, dx = (W_a - W_m) // 2
(centre-crop shift of F2F/NT), and N*_a = min(N_a, n_DF, n_F2F, n_FaceSwap, n_NT, n_FSh).
Output: data/ffpp_pair_meta.csv (one row per original ID, all splits).
"""
import argparse, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src.data.dataset import load_manifest  # noqa: E402

METHODS = ["DF", "F2F", "FaceSwap", "NT", "FSh"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifests/ffc23.csv")
    ap.add_argument("--out", default="data/ffpp_pair_meta.csv")
    a = ap.parse_args()
    df = load_manifest(a.manifest)
    v = df.groupby(["method", "video_id"], as_index=False).first()[["split", "method", "video_id", "target_id", "source_id", "n_decoded", "n_meta", "width", "height"]]
    real = v[v.method == "real"].set_index("video_id")
    rows = []
    for vid, r in real.iterrows():
        row = dict(split=r.split, target_id=vid, N_a=int(r.n_decoded), W_a=int(r.width), H_a=int(r.height))
        ns = [row["N_a"]]
        for m in METHODS:
            f = v[(v.method == m) & (v.target_id == vid)]
            if len(f) != 1:
                row.update({f"vid_{m}": "", f"n_{m}": -1, f"W_{m}": -1, f"H_{m}": -1, f"dx_{m}": 0})
                continue
            f = f.iloc[0]
            row.update({f"vid_{m}": f.video_id, f"n_{m}": int(f.n_decoded), f"W_{m}": int(f.width), f"H_{m}": int(f.height),
                        f"dx_{m}": (int(r.width) - int(f.width)) // 2})
            ns.append(int(f.n_decoded))
        row["N_star"] = min(ns)
        row["n_methods"] = sum(1 for m in METHODS if row[f"n_{m}"] > 0)
        rows.append(row)
    out = pd.DataFrame(rows).sort_values(["split", "target_id"])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"{len(out)} IDs -> {a.out}; per split: {out.split.value_counts().to_dict()}; IDs with 5 methods: {(out.n_methods == 5).sum()}")
    for m in METHODS:
        ok = out[f"n_{m}"] > 0
        print(f"{m:9s} n==N_a {(out.loc[ok, f'n_{m}'] == out.loc[ok, 'N_a']).mean():.3f}  n>N_a {(out.loc[ok, f'n_{m}'] > out.loc[ok, 'N_a']).sum():4d}  "
              f"width differs {(out.loc[ok, f'W_{m}'] != out.loc[ok, 'W_a']).sum():4d}  height differs {(out.loc[ok, f'H_{m}'] != out.loc[ok, 'H_a']).sum():3d}  "
              f"dx values {sorted(out.loc[ok, f'dx_{m}'].unique().tolist())[:6]}")
    t = out[out.split == "test"]
    print(f"test: N_star median {t.N_star.median():.0f} min {t.N_star.min()} ; N_star < 32: {(t.N_star < 32).sum()}")


if __name__ == "__main__":
    main()
