#!/usr/bin/env python
"""Region-mechanism evaluations of one finished run (06 §6.2 / 07 §2): knockout (G_k = 0), pooled logits z_k, prior swap
(B-R′ other-frame prior, B-U′ uniform), RGB region occlusion and Grad-CAM region concentration. Idempotent: a pass whose
scores file exists is reused (--force rescored); metric rows go to results/metrics_regions.csv (same columns as metrics.csv,
`perturb` = none | ko:<region> | occ-<mode>:<region>, `prior_mode` = na | B-R | B-U).

Usage: python scripts/eval_regions.py runs/<run_id> [--what knockout zk swap occlude cam] [--regions band eyes nose mouth skin]
       [--occ-modes blur mean] [--cam-frames 8] [--sets FFc23-test FSh-test CDFv2-test] [--limit N videos/method] [--fpv F]
"""
import argparse, glob, json, os, sys, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np, pandas as pd, torch, yaml
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src.data.dataset import FrameDataset, filter_manifest, load_manifest
from src.evaluate import append_metrics_csv, metrics_rows, tau_from_val
from src.interpret import (DEFAULT_BAND, REGIONS, OccludedFrameDataset, RegionMaskDataset, gradcam_regions, knockout_names,
                           region_names, score_frames, subsample_frames)
from src.models.detector import build_model

ap = argparse.ArgumentParser()
ap.add_argument("run_dir")
ap.add_argument("--what", nargs="+", default=["zk", "knockout"], choices=["knockout", "zk", "swap", "occlude", "cam"])
ap.add_argument("--regions", nargs="+", default=REGIONS, help="occlusion regions (knockout uses the run's own prior channels)")
ap.add_argument("--occ-modes", nargs="+", default=["blur"], choices=["blur", "mean", "inpaint"])
ap.add_argument("--sigma", type=float, default=4.0); ap.add_argument("--feather", type=float, default=2.0)
ap.add_argument("--swap", nargs="+", default=["B-R", "B-U"])
ap.add_argument("--band-o", type=float, default=DEFAULT_BAND["o"]); ap.add_argument("--band-d", type=float, default=DEFAULT_BAND["d"]); ap.add_argument("--r", type=int, default=10)
ap.add_argument("--ko-all", action="store_true", help="also knock out every prior channel at once (whole gated HF term; AS8′ check)")
ap.add_argument("--cam-frames", type=int, default=8); ap.add_argument("--taps", nargs="+", default=["rgb8", "fused"]); ap.add_argument("--cam-batch", type=int, default=16)
ap.add_argument("--sets", nargs="*", default=None)
ap.add_argument("--limit", type=int, default=0, help="videos per method (0 = all)"); ap.add_argument("--fpv", type=int, default=0, help="frames per video for scoring passes (0 = all)")
ap.add_argument("--batch", type=int, default=None); ap.add_argument("--workers", type=int, default=None)
ap.add_argument("--out", default="results/metrics_regions.csv"); ap.add_argument("--force", action="store_true")
ap.add_argument("--out-dir", default=None, help="where scores/ and cam/ are cached (default: the run dir; use a scratch dir with --limit/--fpv)")
a = ap.parse_args()

run_dir = a.run_dir.rstrip("/"); run_id = os.path.basename(run_dir)
out_dir = a.out_dir or run_dir
if (a.limit or a.fpv) and a.out_dir is None:
    sys.exit("--limit/--fpv produce partial scores: give --out-dir (scratch) so the run's score cache is not polluted")
cfg = yaml.safe_load(open(os.path.join(run_dir, "config.yaml")))
if a.workers is not None:
    cfg["system"]["num_workers"] = a.workers
if a.batch is not None:
    cfg["train"]["eval_batch_size"] = a.batch
torch.cuda.set_per_process_memory_fraction(float(cfg["system"]["mem_fraction"]))
torch.backends.cudnn.benchmark = False
model = build_model(cfg).cuda()
if cfg["train"].get("channels_last", True):
    model = model.to(memory_format=torch.channels_last)
ck = torch.load(os.path.join(run_dir, "ckpt_best.pth"), map_location="cpu", weights_only=False)
model.load_state_dict(ck["model"]); model.eval()
band = {"o": a.band_o, "d": a.band_d}
tmpl = cfg["data"].get("template_sdf", "")
d = cfg["data"]; holdout = d.get("holdout")

# --- tau from the run's validation scores (Youden on val, as in final_evaluation) -------------------------------------
vfiles = sorted(glob.glob(os.path.join(run_dir, "scores", "FFc23-val*__none__na.csv.gz")))
if vfiles:
    tau = tau_from_val(pd.read_csv(vfiles[0]))
else:
    va = filter_manifest(load_manifest(d["val_manifest"]), split="val", methods=d.get("train_methods"), holdout=holdout)
    vs, _ = score_frames(model, FrameDataset(va, cfg, train=False, template_path=tmpl), cfg)
    tau = tau_from_val(vs)
meta_base = dict(run_id=run_id, tier="", stage=cfg["run"]["stage"], condition=cfg["run"]["condition"], backbone=cfg["model"]["backbone"], stream=cfg["model"]["stream"],
                 boundary=cfg["data"]["prior"].get("boundary", ""), lm=cfg["data"]["prior"].get("landmarks", ""), seed=cfg["run"]["seed"],
                 train_set=d["train_set"] + (f"-LOMO-{holdout}" if holdout else ""), holdout=holdout or "", ckpt_select="val", ckpt_point=ck.get("point", -1),
                 perturb="none", prior_mode="na", gpu_h="", eta="")

# --- eval sets grouped by (manifest, split): shared manifests are scored once --------------------------------------
groups = {}
for name, es in d["eval_sets"].items():
    if not es or (a.sets and name not in a.sets):
        continue
    key = (es["manifest"], es.get("split"))
    g = groups.setdefault(key, {"methods": set(), "sets": {}})
    g["sets"][name] = es.get("methods")
    if es.get("methods") is None:
        g["methods"] = None
    elif g["methods"] is not None:
        g["methods"] |= set(es["methods"])
for key, g in groups.items():
    df = filter_manifest(load_manifest(key[0]), split=key[1], methods=sorted(g["methods"]) if g["methods"] else None)
    if a.limit:
        keep = df.groupby("method")["video_id"].apply(lambda s: s.drop_duplicates().head(a.limit)).values
        df = df[df.video_id.isin(set(keep))]
    g["df"] = subsample_frames(df, a.fpv).reset_index(drop=True) if a.fpv else df.reset_index(drop=True)


def existing_rows():
    if not os.path.exists(a.out):
        return set()
    m = pd.read_csv(a.out, usecols=["run_id", "eval_set", "perturb", "prior_mode"])
    return set(map(tuple, m[m.run_id == run_id][["eval_set", "perturb", "prior_mode"]].astype(str).values))


def write_rows(scores_by_set: dict, perturb: str, prior_mode: str):
    have = existing_rows(); rows = []
    for name, s in scores_by_set.items():
        if (name, perturb, prior_mode) in have and not a.force:
            continue
        meta = {**meta_base, "perturb": perturb, "prior_mode": prior_mode, "eval_set": name}
        rows += metrics_rows(s, tau, meta, subsets=("all",))
        if name.startswith("FFc23-test"):
            for m in sorted(set(s["method"]) - {"real"}):
                rows += metrics_rows(s[s["method"].isin(["real", m])], tau, {**meta, "eval_set": f"{name}:{m}"}, subsets=("all",))
    append_metrics_csv(rows, a.out)
    return rows


def split_sets(g, s):
    return {name: (s if ms is None else s[s.method.isin(ms)]) for name, ms in g["sets"].items()}


def run_pass(tag: str, perturb: str, prior_mode: str, make_ds, knockout=None, export_z=False):
    """One scoring pass over every group; scores cached at scores/{set}__{tag}.csv.gz."""
    t0 = time.time(); summary = {}
    for key, g in groups.items():
        names = list(g["sets"])
        paths = {n: os.path.join(out_dir, "scores", f"{n}__{tag}.csv.gz") for n in names}
        if all(os.path.exists(p) for p in paths.values()) and not a.force:
            by_set = {n: pd.read_csv(p) for n, p in paths.items()}
        else:
            s, perf = score_frames(model, make_ds(g["df"]), cfg, knockout=knockout, export_z=export_z)
            by_set = split_sets(g, s)
            os.makedirs(os.path.join(out_dir, "scores"), exist_ok=True)
            for n, p in paths.items():
                by_set[n].to_csv(p, index=False, compression="gzip")
        rows = write_rows(by_set, perturb, prior_mode)
        for r in rows:
            if r["subset"] == "all" and r["level"] == "frame" and ":" not in r["eval_set"]:
                summary[r["eval_set"]] = round(r["auc"], 4)
    print(f"[{run_id}] {tag}: {summary} ({time.time() - t0:.0f}s)", flush=True)


plain = lambda df: FrameDataset(df, cfg, train=False, template_path=tmpl)
names = region_names(cfg)
if "zk" in a.what:
    run_pass("none__zk", "none", "na", plain, export_z=True)
if "knockout" in a.what:
    kn = knockout_names(model, cfg)
    if not kn:
        print(f"[{run_id}] knockout: not applicable (stream {cfg['model']['stream']}, gate {cfg['model'].get('gate')})")
    for k, nm in enumerate(kn):
        run_pass(f"ko-{nm}__na", f"ko:{nm}", "na", plain, knockout=[0 if nm == "hf" else k])
    if a.ko_all and len(kn) > 1:
        run_pass("ko-all__na", "ko:all", "na", plain, knockout=list(range(len(kn))))
if "swap" in a.what:
    uses_prior = (cfg["model"].get("gate", "none") != "none") or cfg["model"].get("feature_modulation") or cfg["model"].get("input_prior")
    if not uses_prior:
        print(f"[{run_id}] swap: not applicable (prior unused at test time)")
    else:
        for mode in a.swap:
            cfg2 = yaml.safe_load(yaml.safe_dump(cfg)); cfg2["data"]["prior"]["boundary"] = mode
            run_pass(f"none__{mode}", "none", mode, lambda df, c=cfg2: FrameDataset(df, c, train=False, template_path=tmpl))
if "occlude" in a.what:
    for mode in a.occ_modes:
        for reg in a.regions:
            run_pass(f"occ-{mode}-{reg}__na", f"occ-{mode}:{reg}", "na",
                     lambda df, m=mode, r=reg: OccludedFrameDataset(df, cfg, r, m, a.sigma, a.feather, band, a.r, template_path=tmpl))
if "cam" in a.what:
    os.makedirs(os.path.join(out_dir, "cam"), exist_ok=True)
    for key, g in groups.items():
        paths = {n: os.path.join(out_dir, "cam", f"{n}__cam.csv.gz") for n in g["sets"]}
        if all(os.path.exists(p) for p in paths.values()) and not a.force:
            print(f"[{run_id}] cam: exists for {list(g['sets'])}"); continue
        t0 = time.time()
        df = subsample_frames(g["df"], a.cam_frames)
        torch.cuda.empty_cache()
        c = gradcam_regions(model, RegionMaskDataset(df, cfg, band, a.r, template_path=tmpl), cfg, taps=a.taps, batch_size=a.cam_batch)
        for n, p in paths.items():
            split_sets(g, c)[n].to_csv(p, index=False, compression="gzip")
        taps = [t for t in a.taps if f"mass_{t}_face" in c.columns]
        fake = c[c.label == 1]
        conc = {t: {k: round(float((fake[f"mass_{t}_{k}"] / fake[f"area_{k}"].clip(lower=1e-6)).mean()), 2) for k in REGIONS} for t in taps}
        print(f"[{run_id}] cam {list(g['sets'])}: {len(c)} frames, fake concentration {conc} ({time.time() - t0:.0f}s)", flush=True)
