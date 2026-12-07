#!/usr/bin/env python
"""E1/E2 (14 §3): score a finished run's ckpt_best.pth on extra evaluation sets and under test-time degradations.
Scores -> runs/<id>/scores/<set>__<perturb>__na.csv.gz, metric rows (perturb column set) -> results/metrics.csv.
tau (threshold metrics only) comes from the run's saved FF++ val scores. Existing (set, perturb) rows are skipped.
Usage: python scripts/eval_robust.py runs/<id> [runs/<id> ...] --sets FFc40-test FShc40-test --perturbs none
       python scripts/eval_robust.py runs/<id> --sets CDFv2-test FFc23-test --perturbs all
"""
import argparse, os, sys
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import pandas as pd, torch, yaml
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src.data.dataset import filter_manifest, load_manifest
from src.evaluate import append_metrics_csv, metrics_rows, save_scores, score_dataset, tau_from_val
from src.models.detector import build_model
from src.perturb import PERTURBS, PerturbedDataset

FF4 = ["real", "DF", "F2F", "FaceSwap", "NT"]
SETS = {"FFc23-test": dict(manifest="data/manifests/ffc23.csv", split="test", methods=FF4),
        "CDFv2-test": dict(manifest="data/manifests/cdfv2_test.csv", split="test", methods=None),
        "FSh-test": dict(manifest="data/manifests/ffc23.csv", split="test", methods=["real", "FSh"]),
        "FFc40-test": dict(manifest="data/manifests/ffc40.csv", split="test", methods=FF4),
        "FShc40-test": dict(manifest="data/manifests/ffc40.csv", split="test", methods=["real", "FSh"])}

ap = argparse.ArgumentParser()
ap.add_argument("run_dirs", nargs="+")
ap.add_argument("--sets", nargs="+", default=["CDFv2-test", "FFc23-test"])
ap.add_argument("--perturbs", nargs="+", default=["all"])
ap.add_argument("--metrics-csv", default="results/metrics.csv")
ap.add_argument("--force", action="store_true")
a = ap.parse_args()
perturbs = PERTURBS if a.perturbs == ["all"] else a.perturbs
have = set()
if os.path.exists(a.metrics_csv) and not a.force:
    m = pd.read_csv(a.metrics_csv, usecols=["run_id", "eval_set", "perturb", "prior_mode"], low_memory=False)
    have = set(map(tuple, m[m.prior_mode == "na"][["run_id", "eval_set", "perturb"]].astype(str).values))
manifests = {}
for rd in a.run_dirs:
    cfg = yaml.safe_load(open(os.path.join(rd, "config.yaml")))
    run_id = cfg["run"].get("run_id", os.path.basename(rd.rstrip("/")))
    todo = [(s, p) for s in a.sets for p in perturbs if (run_id, s, p) not in have]
    if not todo:
        print(f"[robust] {run_id}: nothing to do", flush=True); continue
    torch.cuda.set_per_process_memory_fraction(float(cfg["system"]["mem_fraction"]))
    model = build_model({**cfg, "model": {**cfg["model"], "pretrained": False}}).cuda()
    if cfg["train"].get("channels_last", True):
        model = model.to(memory_format=torch.channels_last)
    ck = torch.load(os.path.join(rd, "ckpt_best.pth"), map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    vname = "FFc23-val" + (f"-LOMO-{cfg['data']['holdout']}" if cfg["data"].get("holdout") else "")
    tau = tau_from_val(pd.read_csv(os.path.join(rd, "scores", f"{vname}__none__na.csv.gz")))
    holdout = cfg["data"].get("holdout")
    meta_base = dict(run_id=run_id, tier="", stage=cfg["run"]["stage"], condition=cfg["run"]["condition"], backbone=cfg["model"]["backbone"],
                     stream=cfg["model"]["stream"], boundary=cfg["data"]["prior"]["boundary"], lm=cfg["data"]["prior"]["landmarks"],
                     seed=cfg["run"]["seed"], train_set=cfg["data"]["train_set"] + (f"-LOMO-{holdout}" if holdout else ""), holdout=holdout or "",
                     ckpt_select="val", ckpt_point=ck.get("point", -1), prior_mode="na", gpu_h=0.0, eta="")
    for name, p in todo:
        es = SETS[name]
        if name not in manifests:
            manifests[name] = filter_manifest(load_manifest(es["manifest"]), split=es["split"], methods=es["methods"])
        s, perf = score_dataset(model, manifests[name], cfg, dataset_cls=PerturbedDataset, perturb=p)
        save_scores(s, rd, name, perturb=p)
        rows = metrics_rows(s, tau, {**meta_base, "perturb": p, "eval_set": name})
        if name.startswith("FFc"):
            for meth in sorted(set(s["method"]) - {"real"}):
                rows += metrics_rows(s[s["method"].isin(["real", meth])], tau, {**meta_base, "perturb": p, "eval_set": f"{name}:{meth}"})
        append_metrics_csv(rows, a.metrics_csv)
        fr = [r for r in rows if r["eval_set"] == name and r["subset"] == "all" and r["level"] == "frame"][0]
        print(f"[robust] {run_id} {name} {p}: frame AUC {fr['auc']:.4f} ({perf['v_eval']:.0f} img/s)", flush=True)
    del model; torch.cuda.empty_cache()
