#!/usr/bin/env python
"""Evaluate a finished run's ckpt_best.pth on its configured eval sets (or extra ones) — used by eval_all.sh.
Usage: python scripts/eval_run.py runs/<run_id> [--set data.eval_sets.FFc40-test='{manifest: data/manifests/ffc40.csv, split: test}'] [--timing]
"""
import argparse, json, os, sys, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch, yaml
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src.config import deep_merge
from src.data.dataset import filter_manifest, load_manifest
from src.evaluate import final_evaluation, score_dataset
from src.models.detector import build_model

ap = argparse.ArgumentParser()
ap.add_argument("run_dir")
ap.add_argument("--set", nargs="*", default=[])
ap.add_argument("--timing", action="store_true", help="only time the val loader + forward (v_eval)")
ap.add_argument("--workers", type=int, default=None)
ap.add_argument("--batch", type=int, default=None)
a = ap.parse_args()
cfg = yaml.safe_load(open(os.path.join(a.run_dir, "config.yaml")))
for ov in a.set:
    k, v = ov.split("=", 1); node = cfg; parts = k.split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = yaml.safe_load(v)
if a.workers is not None:
    cfg["system"]["num_workers"] = a.workers
if a.batch is not None:
    cfg["train"]["eval_batch_size"] = a.batch
torch.cuda.set_per_process_memory_fraction(float(cfg["system"]["mem_fraction"]))
torch.backends.cudnn.benchmark = True
model = build_model(cfg).cuda()
if cfg["train"].get("channels_last", True):
    model = model.to(memory_format=torch.channels_last)
ck = torch.load(os.path.join(a.run_dir, "ckpt_best.pth"), map_location="cpu", weights_only=False)
model.load_state_dict(ck["model"])
d = cfg["data"]
va = filter_manifest(load_manifest(d["val_manifest"]), split="val", methods=d.get("train_methods"), holdout=d.get("holdout"))
if a.timing:
    for rep in range(2):
        t0 = time.time(); s, perf = score_dataset(model, va, cfg); print(f"pass {rep}: {json.dumps({k: round(v, 2) for k, v in perf.items()})} wall {time.time()-t0:.1f}s")
    sys.exit()
perf = json.load(open(os.path.join(a.run_dir, "perf.json"))) if os.path.exists(os.path.join(a.run_dir, "perf.json")) else {}
final_evaluation(model, cfg, a.run_dir, va, ck.get("point", -1), perf.get("gpu_h", 0.0))
