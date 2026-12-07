"""Scoring a manifest with a model and turning scores into protocol metric rows (Step 4)."""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data.dataset import FrameDataset
from .metrics import evaluate_scores, select_tau_youden

SCORE_COLS = ["vkey", "video_id", "method", "label", "frame_idx", "logit_real", "logit_fake", "p_fake", "lm_source", "dfb_equiv"]


@torch.no_grad()
def score_dataset(model, df: pd.DataFrame, cfg: dict, device="cuda", batch_size: int | None = None, num_workers: int | None = None,
                  dataset_cls=FrameDataset, **ds_kwargs) -> tuple[pd.DataFrame, dict]:
    """Returns (scores DataFrame, perf dict with img/s and peak memory). dataset_cls/ds_kwargs: e.g. src.perturb.PerturbedDataset."""
    ds = dataset_cls(df, cfg, train=False, template_path=cfg["data"].get("template_sdf", ""), **ds_kwargs)
    bs = batch_size or cfg["train"].get("eval_batch_size", 128)
    nw = cfg["system"]["num_workers"] if num_workers is None else num_workers
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True, persistent_workers=False)
    model.eval()
    bench = torch.backends.cudnn.benchmark
    torch.backends.cudnn.benchmark = False  # eval shapes vary (last batch); autotuning cost 60 s on the first pass under contention
    cl = cfg["train"].get("channels_last", True)
    use_bf16 = cfg["train"].get("precision", "bf16") == "bf16"
    rows = []
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    n = 0
    for b in dl:
        x = b["image"].to(device, non_blocking=True)
        if cl:
            x = x.contiguous(memory_format=torch.channels_last)
        P = b["prior"].to(device, non_blocking=True) if "prior" in b else None
        S = b["sdf"].to(device, non_blocking=True) if "sdf" in b else None
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = model(x, P, S)
        lg = out["logits"].float()
        p = torch.softmax(lg, 1)[:, 1]
        lg = lg.cpu().numpy(); p = p.cpu().numpy()
        for i in range(len(p)):
            rows.append((f'{b["method"][i]}/{b["video_id"][i]}', b["video_id"][i], b["method"][i], int(b["label"][i]), int(b["frame_idx"][i]),
                         float(lg[i, 0]), float(lg[i, 1]), float(p[i]), b["lm_source"][i], int(b["dfb_equiv"][i])))
        n += len(p)
    el = time.time() - t0
    torch.backends.cudnn.benchmark = bench
    perf = {"v_eval": n / max(el, 1e-6), "n": n, "seconds": el, "max_mem_alloc_gib": torch.cuda.max_memory_allocated() / 2**30,
            "max_mem_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}
    return pd.DataFrame(rows, columns=SCORE_COLS), perf


def subset_frames(scores: pd.DataFrame, subset: str) -> pd.DataFrame:
    if subset == "all":
        return scores
    if subset == "dfb_equiv":
        return scores[scores["dfb_equiv"] == 1]
    if subset == "fallback":
        return scores[scores["lm_source"] != "LM1"]
    raise ValueError(subset)


def metrics_rows(scores: pd.DataFrame, tau: float | None, meta: dict, subsets=("all", "dfb_equiv", "fallback"), expected_frames: int = 32) -> list[dict]:
    rows = []
    for sub in subsets:
        s = subset_frames(scores, sub)
        if len(s) == 0 or s["label"].nunique() < 2:
            continue
        r = evaluate_scores(s, tau)
        for level in ("frame", "video"):
            d = dict(meta)
            d.update(subset=sub, level=level)
            d.update(r[level])
            d["fallback_rate"] = float((s["lm_source"] != "LM1").mean())
            rows.append(d)
    return rows


def tau_from_val(val_scores: pd.DataFrame) -> float:
    return select_tau_youden(val_scores["label"].values, val_scores["p_fake"].values)


def save_scores(scores: pd.DataFrame, run_dir: str, eval_set: str, perturb: str = "none", prior_mode: str = "na") -> str:
    os.makedirs(os.path.join(run_dir, "scores"), exist_ok=True)
    p = os.path.join(run_dir, "scores", f"{eval_set}__{perturb}__{prior_mode}.csv.gz")
    scores.to_csv(p, index=False, compression="gzip")
    return p


def append_metrics_csv(rows: list[dict], path: str = "results/metrics.csv"):
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df = pd.DataFrame(rows)
    header = not os.path.exists(path)
    df.to_csv(path, mode="a", index=False, header=header)


def final_evaluation(model, cfg: dict, run_dir: str, va: pd.DataFrame, best_point: int, gpu_h: float = 0.0, metrics_csv: str = "results/metrics.csv") -> list[dict]:
    """Score val (tau selection) and every configured eval set with the loaded checkpoint; write scores + metric rows."""
    from .data.dataset import filter_manifest, load_manifest
    run_id = cfg["run"].get("run_id", os.path.basename(run_dir))
    cond = cfg["run"]["condition"]
    holdout = cfg["data"].get("holdout")
    train_name = cfg["data"]["train_set"] + (f"-LOMO-{holdout}" if holdout else "")
    vs, _ = score_dataset(model, va, cfg)
    tau = tau_from_val(vs)
    val_name = "FFc23-val" if not holdout else f"FFc23-val-LOMO-{holdout}"
    save_scores(vs, run_dir, val_name)
    meta_base = dict(run_id=run_id, tier="", stage=cfg["run"]["stage"], condition=cond, backbone=cfg["model"]["backbone"], stream=cfg["model"]["stream"],
                     boundary=cfg["data"]["prior"]["boundary"], lm=cfg["data"]["prior"]["landmarks"], seed=cfg["run"]["seed"], train_set=train_name, holdout=holdout or "",
                     ckpt_select="val", ckpt_point=best_point, perturb="none", prior_mode="na", gpu_h=round(gpu_h, 4), eta="")
    rows = metrics_rows(vs, tau, {**meta_base, "eval_set": val_name})
    summary = {}
    for name, es in cfg["data"]["eval_sets"].items():
        if not es:
            continue
        df = filter_manifest(load_manifest(es["manifest"]), split=es.get("split"), methods=es.get("methods"))
        s, perf = score_dataset(model, df, cfg)
        save_scores(s, run_dir, name)
        rows += metrics_rows(s, tau, {**meta_base, "eval_set": name})
        if name.startswith("FFc23-test"):
            for m in sorted(set(s["method"]) - {"real"}):
                rows += metrics_rows(s[s["method"].isin(["real", m])], tau, {**meta_base, "eval_set": f"{name}:{m}"})
        r = evaluate_scores(s)
        summary[name] = (r["frame"]["auc"], r["video"]["auc"], perf["v_eval"])
        print(f"[final] {name}: frame AUC {r['frame']['auc']:.4f} video AUC {r['video']['auc']:.4f} (tau {tau:.3f}, v_eval {perf['v_eval']:.0f} img/s)", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(run_dir, "metrics.csv"), index=False)
    append_metrics_csv(rows, metrics_csv)
    return rows
