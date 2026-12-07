#!/usr/bin/env python
"""Training loop (DeepfakeBench recipe, bf16, 8GB cap) with 19 evaluation points, val-based selection, resume,
perf logging (M2/M4 probes) and optional oracle test logging for R0.

Usage:
  python -m src.train --config configs/conditions/C12.yaml [configs/smoke.yaml] [--set run.seed=1 ...]
  python -m src.train --config configs/conditions/C12.yaml --probe 300         # M2: 300 iters, no eval -> perf.json
  python -m src.train --config configs/conditions/C12.yaml --loader-only 200   # M4: loader throughput, no GPU
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src.config import load_configs  # noqa: E402
from src.data.dataset import FrameDataset, filter_manifest, load_manifest  # noqa: E402
from src.evaluate import final_evaluation, score_dataset  # noqa: E402
from src.metrics import evaluate_scores  # noqa: E402
from src.models.detector import build_model  # noqa: E402


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "nocommit"


def file_md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()[:12]


def seed_all(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def worker_init(worker_id: int):
    base = torch.initial_seed() % 2**31
    s = (base + worker_id) % 2**31
    random.seed(s); np.random.seed(s)


def free_mib() -> int:
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True)
        return int(out.strip().splitlines()[0])
    except Exception:
        return 1 << 30


def wait_for_gpu(min_free: int, retries: int = 3, wait_s: int = 600):
    for i in range(retries + 1):
        f = free_mib()
        if f >= min_free:
            return f
        print(f"[gpu] free {f} MiB < {min_free}; waiting {wait_s}s ({i+1}/{retries})", flush=True)
        if i < retries:
            time.sleep(wait_s)
    raise RuntimeError("GPU memory not available")


def build_loaders(cfg: dict, seed: int):
    d = cfg["data"]
    tr = filter_manifest(load_manifest(d["manifest"]), split=d.get("train_split", "train"), methods=d.get("train_methods"), holdout=d.get("holdout"))
    va = filter_manifest(load_manifest(d["val_manifest"]), split="val", methods=d.get("train_methods"), holdout=d.get("holdout"))
    tmpl = d.get("template_sdf", "")
    ds_tr = FrameDataset(tr, cfg, train=True, seed=seed, template_path=tmpl)
    g = torch.Generator(); g.manual_seed(seed)
    dl_tr = DataLoader(ds_tr, batch_size=cfg["train"]["batch_size"], shuffle=True, num_workers=cfg["system"]["num_workers"],
                       pin_memory=cfg["system"]["pin_memory"], drop_last=cfg["train"].get("drop_last", True),
                       worker_init_fn=worker_init, generator=g, persistent_workers=cfg["system"]["num_workers"] > 0, prefetch_factor=4 if cfg["system"]["num_workers"] > 0 else None)
    return tr, va, dl_tr



def oracle_rows(model, cfg: dict, point: int, epoch: int, it: int, scorer=None) -> list[list]:
    """R0 oracle logging: score every configured eval set at this point. Sets sharing (manifest, split) are scored
    once and split by `methods`; rows: (point, epoch, iter, eval_set, method, frame_auc, video_auc) with method='all'
    for the whole set plus one row per manipulation (real + that manipulation) when the set has several."""
    scorer = scorer or (lambda df: score_dataset(model, df, cfg)[0])
    cache, rows = {}, []
    for name, es in cfg["data"]["eval_sets"].items():
        if not es:
            continue
        key = (es["manifest"], es.get("split"))
        if key not in cache:
            cache[key] = scorer(filter_manifest(load_manifest(es["manifest"]), split=es.get("split")))
        s = cache[key]
        if es.get("methods"):
            s = s[s["method"].isin(es["methods"])]
        if len(s) == 0 or s["label"].nunique() < 2:
            continue
        rr = evaluate_scores(s)
        rows.append([point, epoch, it, name, "all", f"{rr['frame']['auc']:.6f}", f"{rr['video']['auc']:.6f}"])
        fakes = sorted(set(s["method"]) - {"real"})
        if len(fakes) > 1 and "real" in set(s["method"]):
            for m in fakes:
                r2 = evaluate_scores(s[s["method"].isin(["real", m])])
                rows.append([point, epoch, it, name, m, f"{r2['frame']['auc']:.6f}", f"{r2['video']['auc']:.6f}"])
    return rows

def module_norms(model) -> dict:
    """Mean |w| of the non-backbone weight tensors (hf.blocks, hf.phi, phi_k, tail, aux_head, hf_head, classifier). A module
    decayed to 0 silently disables the HF path (first-run fault check, 08): logged at every eval point and in perf.json."""
    acc: dict[str, list[float]] = {}
    for n, p in model.named_parameters():
        if n.startswith("backbone.") or p.ndim < 2:
            continue
        key = ("hf.phi" if n.startswith("hf.phi") else "hf.blocks") if n.startswith("hf.") else n.split(".")[0]
        acc.setdefault(key, []).append(float(p.detach().abs().mean()))
    return {k: round(sum(v) / len(v), 5) for k, v in acc.items()}


def eval_points(n_iter: int, epochs: int) -> dict[int, list[int]]:
    """epoch -> list of iteration indices (0-based) after which to evaluate (DeepfakeBench: 1 in epoch 0, then 2/epoch)."""
    pts = {}
    for e in range(epochs):
        if e == 0:
            pts[e] = [n_iter - 1]
        else:
            step = n_iter // 2
            pts[e] = sorted({step - 1, n_iter - 1})
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--run-id", default="")
    ap.add_argument("--probe", type=int, default=0, help="M2: run N iterations without evaluation and write perf.json")
    ap.add_argument("--loader-only", type=int, default=0, help="M4: iterate N batches of the train loader without GPU")
    ap.add_argument("--no-final-eval", action="store_true")
    ap.add_argument("--runs-dir", default="runs")
    args = ap.parse_args()

    cfg = load_configs(args.config, args.set)
    seed = int(cfg["run"]["seed"])
    seed_all(seed)
    tag = cfg["run"].get("tag") or ""
    cond = cfg["run"]["condition"]
    train_name = cfg["data"]["train_set"] + (f"-LOMO-{cfg['data']['holdout']}" if cfg["data"].get("holdout") else "")
    run_id = args.run_id or f"{time.strftime('%Y%m%d')}_{cfg['run']['stage']}_{cond}_{train_name}_s{seed}" + (f"_{tag}" if tag else "")
    run_dir = os.path.join(args.runs_dir, run_id)
    os.makedirs(run_dir, exist_ok=True)
    cfg["run"]["run_id"] = run_id

    tr, va, dl_tr = build_loaders(cfg, seed)
    n_iter = len(dl_tr)
    print(f"[run] {run_id}: train frames={len(tr)} videos={tr.video_id.nunique()} | val frames={len(va)} | iters/epoch={n_iter}", flush=True)

    if args.loader_only:
        t0 = time.time(); n = 0; t_first = None
        for i, b in enumerate(dl_tr):
            if i == 0:
                t_first = time.time()
            n += b["image"].shape[0]
            if i + 1 >= args.loader_only:
                break
        el = time.time() - t_first
        perf = {"v_loader": (n - b["image"].shape[0]) / max(el, 1e-6), "batches": args.loader_only, "startup_s": t_first - t0, "num_workers": cfg["system"]["num_workers"]}
        print("[M4]", json.dumps(perf), flush=True)
        with open(os.path.join(run_dir, "perf_loader.json"), "w") as f:
            json.dump(perf, f, indent=1)
        return

    # --- GPU setup -------------------------------------------------------------------------
    wait_for_gpu(cfg["system"].get("min_free_mib", 9216))
    torch.cuda.set_per_process_memory_fraction(float(cfg["system"]["mem_fraction"]))
    torch.backends.cudnn.benchmark = bool(cfg["system"].get("cudnn_benchmark", True))
    dev = "cuda"
    model = build_model(cfg).to(dev)
    cl = cfg["train"].get("channels_last", True)
    if cl:
        model = model.to(memory_format=torch.channels_last)
    if cfg["train"].get("grad_checkpointing"):
        model.set_grad_checkpointing(True)
    o = cfg["train"]["optimizer"]
    wd_aux = o.get("weight_decay_aux", None)   # L2 on the non-backbone modules (HF branch, phi_k, tail, heads, fusion classifier); None = same as backbone
    if wd_aux is None:
        params = model.parameters()
    else:
        is_bb = lambda n: n.startswith(("backbone.", "rgb_fc."))   # rgb_fc = the RGB classifier of tapped backbones (C01A*), decayed like backbone.classifier on B4
        bb = [p for n, p in model.named_parameters() if is_bb(n)]
        aux = [p for n, p in model.named_parameters() if not is_bb(n)]
        params = [{"params": bb, "weight_decay": float(o["weight_decay"])}, {"params": aux, "weight_decay": float(wd_aux)}]
        print(f"[opt] weight decay: backbone {o['weight_decay']} ({sum(p.numel() for p in bb)} params), other modules {wd_aux} ({sum(p.numel() for p in aux)} params)", flush=True)
    opt = torch.optim.Adam(params, lr=o["lr"], betas=tuple(o["betas"]), eps=o["eps"], weight_decay=o["weight_decay"])
    use_bf16 = cfg["train"].get("precision", "bf16") == "bf16"
    accum = int(cfg["train"].get("accum_steps", 1))
    epochs = int(cfg["train"]["epochs"])

    # provenance
    with open(os.path.join(run_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    with open(os.path.join(run_dir, "commit.txt"), "w") as f:
        f.write(git_commit() + "\n")
    prov = {"manifest_md5": file_md5(cfg["data"]["manifest"]), "seed": seed, "torch": torch.__version__, "n_train": len(tr), "n_val": len(va),
            "train_fail_rate_by_class": tr.groupby("label")["lm_source"].apply(lambda s: float((s != "LM1").mean())).to_dict()}
    try:
        prov["pip_freeze_diff"] = subprocess.run(["bash", "-c", f"diff <(sort requirements-lock.txt) <({sys.executable} -m pip freeze | sort) | head -50"], capture_output=True, text=True).stdout
    except Exception:
        pass
    with open(os.path.join(run_dir, "env_diff.txt"), "w") as f:
        f.write(json.dumps(prov, indent=1))

    # resume
    start_epoch, start_iter, best_auc, best_point, point = 0, 0, -1.0, -1, 0
    last_path = os.path.join(run_dir, "ckpt_last.pth")
    resumes = 0
    if os.path.exists(last_path):
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        start_epoch, start_iter, best_auc, best_point, point = ck["epoch"], ck["iter"] + 1, ck["best_auc"], ck["best_point"], ck["point"]
        resumes = ck.get("resumes", 0) + 1
        torch.set_rng_state(ck["rng"]["torch"]); torch.cuda.set_rng_state_all(ck["rng"]["cuda"]); np.random.set_state(ck["rng"]["np"]); random.setstate(ck["rng"]["py"])
        print(f"[resume] from epoch {start_epoch} iter {start_iter} (resume #{resumes})", flush=True)

    try:
        from torch.utils.tensorboard import SummaryWriter
        tb = SummaryWriter(os.path.join(run_dir, "tb"))
    except Exception:
        tb = None
    val_log = open(os.path.join(run_dir, "val_log.csv"), "a", newline="")
    vw = csv.writer(val_log)
    if val_log.tell() == 0:
        vw.writerow(["point", "epoch", "iter", "val_frame_auc", "val_video_auc", "val_ap", "val_eer", "train_loss", "elapsed_s", "img_per_s", "data_wait_frac", "mem_alloc_gib", "mem_reserved_gib"])
    oracle_log = None
    if cfg["train"].get("oracle_eval"):
        oracle_log = open(os.path.join(run_dir, "oracle_test_log.csv"), "a", newline="")
        ow = csv.writer(oracle_log)
        if oracle_log.tell() == 0:
            ow.writerow(["point", "epoch", "iter", "eval_set", "method", "frame_auc", "video_auc"])

    pts = eval_points(n_iter, epochs)
    t_start = time.time()
    perf = {"iters": 0, "imgs": 0, "train_s": 0.0, "data_wait_s": 0.0, "oom": 0, "resumes": resumes}
    perf_window = {"imgs": 0, "s": 0.0, "wait": 0.0}
    stats = {"G": float("nan")}   # mean gate value of the latest sampled training batch

    def save_last(epoch, it):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch, "iter": it, "best_auc": best_auc, "best_point": best_point, "point": point,
                    "resumes": resumes, "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(), "np": np.random.get_state(), "py": random.getstate()}}, last_path + ".tmp")
        os.replace(last_path + ".tmp", last_path)

    def run_eval(epoch, it, running_loss):
        nonlocal best_auc, best_point, point
        vs, vperf = score_dataset(model, va, cfg)
        r = evaluate_scores(vs)
        fa, vauc = r["frame"]["auc"], r["video"]["auc"]
        el = time.time() - t_start
        ips = perf_window["imgs"] / max(perf_window["s"], 1e-6)
        wf = perf_window["wait"] / max(perf_window["s"], 1e-6)
        vw.writerow([point, epoch, it, f"{fa:.6f}", f"{vauc:.6f}", f"{r['frame']['ap']:.6f}", f"{r['frame']['eer']:.6f}", f"{running_loss:.5f}", f"{el:.0f}", f"{ips:.1f}", f"{wf:.4f}",
                     f"{torch.cuda.max_memory_allocated()/2**30:.3f}", f"{torch.cuda.max_memory_reserved()/2**30:.3f}"]); val_log.flush()
        if tb:
            tb.add_scalar("val/frame_auc", fa, point); tb.add_scalar("val/video_auc", vauc, point); tb.add_scalar("val/ap", r["frame"]["ap"], point); tb.add_scalar("val/eer", r["frame"]["eer"], point)
        print(f"[eval {point}] ep {epoch} it {it}: val frame AUC {fa:.4f} video AUC {vauc:.4f} | loss {running_loss:.4f} | {ips:.0f} img/s wait {wf:.1%} | mem {torch.cuda.max_memory_reserved()/2**30:.2f} GiB | v_eval {vperf['v_eval']:.0f}", flush=True)
        print(f"[w {point}] gate mean G {stats['G']:.4f} | |w| {module_norms(model)}", flush=True)
        if oracle_log is not None:
            for row in oracle_rows(model, cfg, point, epoch, it):
                ow.writerow(row)
            oracle_log.flush()
        if fa > best_auc:
            best_auc, best_point = fa, point
            torch.save({"model": model.state_dict(), "point": point, "epoch": epoch, "iter": it, "val_frame_auc": fa, "cfg": cfg}, os.path.join(run_dir, "ckpt_best.pth"))
            vs.to_csv(os.path.join(run_dir, "scores", "val_best.csv.gz") if os.path.isdir(os.path.join(run_dir, "scores")) else os.path.join(run_dir, "val_best.csv.gz"), index=False)
        point += 1
        perf_window.update(imgs=0, s=0.0, wait=0.0)
        model.train()

    model.train()
    global_it = start_epoch * n_iter + start_iter
    done = False
    for epoch in range(start_epoch, epochs):
        running, n_run = 0.0, 0
        t_prev = time.time()
        for it, b in enumerate(dl_tr):
            if epoch == start_epoch and it < start_iter:
                continue
            t_data = time.time()
            wait = t_data - t_prev
            x = b["image"].to(dev, non_blocking=True)
            if cl:
                x = x.contiguous(memory_format=torch.channels_last)
            y = b["label"].to(dev, non_blocking=True)
            P = b["prior"].to(dev, non_blocking=True) if "prior" in b else None
            S = b["sdf"].to(dev, non_blocking=True) if "sdf" in b else None
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(x, P, S)
            aux = {k: (b[k].to(dev, non_blocking=True) if k in b else None) for k in ("prior_valid", "region_label", "mask_dense")}
            L = model.losses(out, y, P, valid=aux["prior_valid"], region_label=aux["region_label"], mask_dense=aux["mask_dense"])
            loss = L["total"] / accum
            loss.backward()
            if (it + 1) % accum == 0:
                opt.step(); opt.zero_grad(set_to_none=True)
            if not torch.isfinite(L["total"]):
                raise FloatingPointError(f"non-finite loss at epoch {epoch} iter {it}: { {k: float(v) for k, v in L.items()} }")
            running += float(L["total"]); n_run += 1
            torch.cuda.synchronize()
            t_now = time.time()
            step_s = t_now - t_prev
            if global_it >= 20:  # skip warm-up iterations in throughput accounting
                perf["iters"] += 1; perf["imgs"] += x.shape[0]; perf["train_s"] += step_s; perf["data_wait_s"] += wait
                perf_window["imgs"] += x.shape[0]; perf_window["s"] += step_s; perf_window["wait"] += wait
            t_prev = t_now
            if tb and global_it % 50 == 0:
                for k, v in L.items():
                    tb.add_scalar(f"train/loss_{k}", float(v), global_it)
                tb.add_scalar("train/img_per_s", x.shape[0] / max(step_s, 1e-6), global_it)
                tb.add_scalar("train/data_wait_frac", wait / max(step_s, 1e-6), global_it)
                tb.add_scalar("train/mem_alloc_GiB", torch.cuda.memory_allocated() / 2**30, global_it)
                tb.add_scalar("train/mem_reserved_GiB", torch.cuda.memory_reserved() / 2**30, global_it)
                if "G" in out:
                    G = out["G"].float()
                    tb.add_scalar("gate/mean_G", float(G.mean()), global_it); tb.add_scalar("gate/frac_G_gt_0.5", float((G > 0.5).float().mean()), global_it)
                for k, v in module_norms(model).items():
                    tb.add_scalar(f"w/{k}", v, global_it)
            if "G" in out and global_it % 50 == 0:
                stats["G"] = float(out["G"].float().mean())
            if args.probe and global_it % 50 == 0:
                print(f"  it {global_it} loss {float(L['total']):.4f} {x.shape[0]/max(step_s,1e-6):.0f} img/s wait {wait/max(step_s,1e-6):.1%} alloc {torch.cuda.memory_allocated()/2**30:.2f} reserved {torch.cuda.memory_reserved()/2**30:.2f} GiB", flush=True)
            global_it += 1
            if args.probe and global_it >= args.probe:
                done = True
                break
            if it in pts[epoch]:
                run_eval(epoch, it, running / max(n_run, 1))
                save_last(epoch, it)
        if done:
            break

    total_s = time.time() - t_start
    perf.update(v_train=perf["imgs"] / max(perf["train_s"], 1e-6), data_wait_frac=perf["data_wait_s"] / max(perf["train_s"], 1e-6),
                max_mem_alloc_gib=torch.cuda.max_memory_allocated() / 2**30, max_mem_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                wall_s=total_s, gpu_h=total_s / 3600, n_iter_per_epoch=n_iter, batch_size=cfg["train"]["batch_size"], condition=cond, num_workers=cfg["system"]["num_workers"],
                best_point=best_point, best_val_frame_auc=best_auc, free_mib_at_start=free_mib(), module_norms=module_norms(model), gate_mean_last=stats["G"])
    try:
        perf["nvidia_smi_proc_mib"] = subprocess.check_output(["bash", "-c", f"nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | grep '^{os.getpid()},' | cut -d, -f2"], text=True).strip()
    except Exception:
        pass
    with open(os.path.join(run_dir, "perf.json"), "w") as f:
        json.dump(perf, f, indent=1)
    print("[perf]", json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in perf.items()}), flush=True)
    if args.probe:
        return

    # --- final evaluation with the val-selected checkpoint --------------------------------------
    if not args.no_final_eval and best_point >= 0:
        ck = torch.load(os.path.join(run_dir, "ckpt_best.pth"), map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        final_evaluation(model, cfg, run_dir, va, best_point, perf["gpu_h"])
    if os.path.exists(last_path) and best_point >= 0 and not args.probe:
        os.remove(last_path)
    val_log.close()
    if oracle_log:
        oracle_log.close()


if __name__ == "__main__":
    main()
