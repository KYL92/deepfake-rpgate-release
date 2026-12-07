#!/usr/bin/env python
"""Plain region-mask assets for Figure 1 of the Biomimetics v2 manuscript (no model needed): the five template region
masks as greyscale maps and the input crop with thin region outlines instead of the coloured fill of fig_teaser_assets.py.
Writes results/figures/teaser_assets/prior_outline.png and mask_{band,eyes,nose,mouth,skin}.png.
Usage: .venv/bin/python scripts/fig_prior_assets.py [--ff VIDEO FRAME]
"""
import argparse, os, sys
import numpy as np, cv2

sys.path.insert(0, os.getcwd())
from src.config import load_configs
from src.data.dataset import FrameDataset, load_manifest

OUT = "results/figures/teaser_assets"
REGIONS = ["band", "eyes", "nose", "mouth", "skin"]
LINE_RGB = {"band": (255, 255, 255), "eyes": (255, 255, 255), "nose": (255, 255, 255), "mouth": (255, 255, 255), "skin": (255, 255, 255)}


def save(name, rgb):
    cv2.imwrite(os.path.join(OUT, name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ff", nargs=2, default=["608_675", "1009"])
    a = ap.parse_args()
    cfg = load_configs(["configs/base.yaml", "configs/conditions/C13.yaml"], [])
    ff = load_manifest("data/manifests/ffc23.csv")
    row = ff[(ff.video_id == a.ff[0]) & (ff.frame_idx == int(a.ff[1]))].iloc[[0]]
    ds = FrameDataset(row.reset_index(drop=True), cfg, train=False)
    img = ds._read_image(ds.df.iloc[0]); P = ds[0]["prior"].numpy()
    out = img.copy()
    for k, name in enumerate(REGIONS):
        Pk = cv2.resize(P[k], (256, 256), interpolation=cv2.INTER_LINEAR); Pk = Pk / max(Pk.max(), 1e-6)
        g = (np.clip(Pk, 0, 1) * 255).astype(np.uint8)
        save(f"mask_{name}.png", np.repeat(g[..., None], 3, 2))                 # white = 1, black = 0
        if name == "skin":
            continue                                                             # skin = the remainder; its outline repeats the others
        cs, _ = cv2.findContours((Pk >= 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cs, -1, LINE_RGB[name], 2, lineType=cv2.LINE_AA)
    save("prior_outline.png", out)
    print("wrote", OUT + "/prior_outline.png, mask_*.png")


if __name__ == "__main__":
    main()
