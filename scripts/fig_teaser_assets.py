#!/usr/bin/env python
"""Assets for the representative (teaser) figure: real sample crops and the intermediate maps of the trained C13 model
(seed 0). Writes PNG thumbnails + numbers.json to results/figures/teaser_assets/.
  input.png            aligned 256² crop (FF++ c23 test, Deepfakes)
  srm.png              SRM high-frequency residual magnitude (mean |r| over the 9 channels), grey
  prior_overlay.png    the five template prior regions drawn over the crop (band/eyes/nose/mouth/skin)
  prior_{k}.png        the five 64² prior maps P~_k as heat maps
  h.png                HF feature energy ||h||_2 at 32×32
  hfterm.png           region-gated HF term ||Σ_k P~_k ⊙ φ_k(h)||_2 at 32×32 (input of the fusion block)
  aux.png              dense RGB evidence a_fake − a_real at 16×16 (auxiliary head)
  hfev.png             HF evidence a_fake − a_real at 32×32 (HF head)
  cdf_input.png / cdf_mouth_blur.png   Celeb-DF v2 synthetic frame, original and with the mouth region blurred (σ = 4)
Usage: .venv/bin/python scripts/fig_teaser_assets.py [--run runs/S1_C13_FFc23_s0] [--ff VIDEO FRAME] [--cdf VIDEO FRAME]
"""
import argparse, json, os, sys
import numpy as np, pandas as pd, torch, cv2
import matplotlib; matplotlib.use("Agg")
from matplotlib import colormaps

sys.path.insert(0, os.getcwd())
from src.config import load_configs
from src.data.dataset import FrameDataset, load_manifest
from src.models.detector import build_model
from src.interpret import _lm_frame, hard_regions, occlude, DEFAULT_BAND

OUT = "results/figures/teaser_assets"
REGIONS = ["band", "eyes", "nose", "mouth", "skin"]
REGION_RGB = {"band": (210, 105, 30), "eyes": (47, 109, 181), "nose": (142, 68, 173), "mouth": (192, 57, 43), "skin": (241, 215, 181)}


def heat(a: np.ndarray, cmap="inferno", lo=1.0, hi=99.0, size=256, signed=False) -> np.ndarray:
    a = a.astype(np.float32)
    if signed:
        m = np.percentile(np.abs(a), hi) + 1e-6; a = (a / m + 1) / 2
    else:
        l, h = np.percentile(a, lo), np.percentile(a, hi); a = (a - l) / max(h - l, 1e-6)
    a = np.clip(a, 0, 1)
    rgb = (colormaps[cmap](a)[..., :3] * 255).astype(np.uint8)
    return cv2.resize(rgb, (size, size), interpolation=cv2.INTER_CUBIC if a.shape[0] < size else cv2.INTER_AREA)


def save(name, rgb):
    cv2.imwrite(os.path.join(OUT, name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/S1_C13_FFc23_s0")
    ap.add_argument("--ff", nargs=2, default=["608_675", "1009"]); ap.add_argument("--cdf", nargs=2, default=["id32_id33_0004", "261"])
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    cfg = load_configs(["configs/base.yaml", "configs/conditions/C13.yaml"], [])
    ff = load_manifest("data/manifests/ffc23.csv"); cd = load_manifest("data/manifests/cdfv2_test.csv")
    row_ff = ff[(ff.video_id == a.ff[0]) & (ff.frame_idx == int(a.ff[1]))].iloc[[0]]
    row_cd = cd[(cd.video_id == a.cdf[0]) & (cd.frame_idx == int(a.cdf[1]))].iloc[[0]]
    ds_ff = FrameDataset(row_ff.reset_index(drop=True), cfg, train=False); ds_cd = FrameDataset(row_cd.reset_index(drop=True), cfg, train=False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(cfg).to(dev).eval()
    ck = torch.load(os.path.join(a.run, "ckpt_best.pth"), map_location=dev); model.load_state_dict(ck["model"])
    caught = {}
    model.hf.register_forward_hook(lambda m, i, o: caught.__setitem__("h", o.detach().float()))
    model.tail.register_forward_hook(lambda m, i, o: caught.__setitem__("fused", i[0].detach().float()))

    def run(ds, img_override=None):
        it = ds[0]; x = it["image"][None].to(dev); P = it["prior"][None].to(dev)
        if img_override is not None:
            from src.data.dataset import to_tensor_normalized
            x = torch.from_numpy(to_tensor_normalized(img_override, ds.mean, ds.std))[None].to(dev)
        with torch.no_grad():
            r = model.hf.srm(x).float()
            out = model(x, P)
        p = torch.softmax(out["logits"].float(), 1)[0, 1].item()
        return dict(x=x, P=P[0].cpu().numpy(), srm=r[0].cpu().numpy(), out=out, p_fake=p, h=caught["h"][0].cpu().numpy(), fused=caught["fused"][0].cpu().numpy())

    # ---- FF++ sample: pipeline assets
    img = ds_ff._read_image(ds_ff.df.iloc[0]); res = run(ds_ff)
    save("input.png", img)
    srm_mag = np.abs(res["srm"]).mean(0)
    g = heat(srm_mag, "gray", 1, 99.5); save("srm.png", g)
    for k, name in enumerate(REGIONS):
        save(f"prior_{name}.png", heat(res["P"][k], "magma", 0, 100))
    # overlay of the five regions on the crop (hard template regions for crisp outlines, soft map alpha for the fill)
    ov = img.astype(np.float32).copy()
    for k, name in enumerate(REGIONS):
        Pk = cv2.resize(res["P"][k], (256, 256), interpolation=cv2.INTER_LINEAR); Pk = Pk / max(Pk.max(), 1e-6)
        col = np.array(REGION_RGB[name], np.float32); alpha = (0.55 * Pk)[..., None]
        ov = ov * (1 - alpha) + col * alpha
    save("prior_overlay.png", np.clip(ov, 0, 255).astype(np.uint8))
    save("h.png", heat(np.linalg.norm(res["h"], axis=0), "viridis", 1, 99.5))
    save("hfterm.png", heat(np.linalg.norm(res["fused"], axis=0), "viridis", 1, 99.5))
    aux = res["out"]["aux_logits"][0].float().cpu().numpy(); save("aux.png", heat(aux[1] - aux[0], "RdBu_r", signed=True))
    hfl = res["out"]["hf_logits"][0].float().cpu().numpy(); save("hfev.png", heat(hfl[1] - hfl[0], "RdBu_r", signed=True))
    G = res["out"]["G"][0].float().cpu().numpy()
    numbers = {"ff_sample": {"video_id": a.ff[0], "frame_idx": int(a.ff[1]), "method": str(row_ff.method.iloc[0]), "label": int(row_ff.label.iloc[0]), "p_fake": round(res["p_fake"], 4)},
               "gate_mean": [round(float(G[k].mean()), 4) for k in range(G.shape[0])], "h_shape": list(res["h"].shape), "fused_shape": list(res["fused"].shape),
               "aux_shape": list(aux.shape), "hfev_shape": list(hfl.shape)}
    # ---- Celeb-DF sample: intervention assets
    img_c = ds_cd._read_image(ds_cd.df.iloc[0]); res_c = run(ds_cd); save("cdf_input.png", img_c)
    lm = _lm_frame(ds_cd, ds_cd.df.iloc[0])
    if lm is None: lm = ds_cd.template_lm
    band = cfg["data"]["prior"].get("band", DEFAULT_BAND); r = int(cfg["data"]["prior"].get("r", 10))
    m = hard_regions(lm, band, r)["mouth"]
    img_occ = occlude(img_c, m, "blur", 4.0, 2.0); save("cdf_mouth_blur.png", img_occ)
    ys, xs = np.nonzero(m); mouth_bbox = [float(xs.min()) / 256, float(ys.min()) / 256, float(xs.max() + 1) / 256, float(ys.max() + 1) / 256]
    res_occ = run(ds_cd, img_override=img_occ)
    numbers["cdf_sample"] = {"video_id": a.cdf[0], "frame_idx": int(a.cdf[1]), "method": str(row_cd.method.iloc[0]), "label": int(row_cd.label.iloc[0]),
                             "p_fake": round(res_c["p_fake"], 4), "p_fake_mouth_blur": round(res_occ["p_fake"], 4), "mouth_bbox": [round(v, 4) for v in mouth_bbox]}
    # ---- aggregate intervention numbers (3 seeds, CDFv2-test) from the collected results
    rd = pd.read_csv("results/summary/region_deltas.csv"); sel = rd[(rd.condition == "C13") & (rd.holdout.isna()) & (rd.eval_set == "CDFv2-test")]
    numbers["delta_auc_cdf"] = {k: round(float(v), 4) for k, v in zip(sel.kind, sel["mean"])}
    numbers["auc"] = {"C01_cdf": 0.704, "C13_cdf": 0.741, "C01_fsh": 0.609, "C13_fsh": 0.651}
    json.dump(numbers, open(os.path.join(OUT, "numbers.json"), "w"), indent=1); print(json.dumps(numbers, indent=1))


if __name__ == "__main__":
    main()
