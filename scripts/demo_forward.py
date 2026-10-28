#!/usr/bin/env python
"""Build the proposed model (C13, RP-Gate) and run a forward pass on random inputs; no dataset or GPU needed.
Usage: python scripts/demo_forward.py [--config configs/conditions/C13.yaml] [--no-pretrained]"""
import argparse, os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src.config import load_configs
from src.models.detector import build_model

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/conditions/C13.yaml")
ap.add_argument("--no-pretrained", action="store_true", help="skip downloading ImageNet weights")
a = ap.parse_args()
overrides = ["model.pretrained=false"] if a.no_pretrained else []
cfg = load_configs(["configs/base.yaml", a.config], overrides)
model = build_model(cfg).eval()
B = 2
x = torch.randn(B, 3, 256, 256)                       # normalised face crops
K = 5 if cfg["data"].get("prior", {}).get("kind", "BO") == "BO" else 1
prior = torch.rand(B, K, 64, 64)                       # region prior maps P~_k (64x64, resized inside the model)
with torch.no_grad():
    out = model(x, prior)
n_all = sum(p.numel() for p in model.parameters()); n_bb = sum(p.numel() for n, p in model.named_parameters() if n.startswith("backbone."))
print(f"config {a.config}: parameters {n_all/1e6:.2f} M (backbone {n_bb/1e6:.2f} M, added {(n_all-n_bb)/1e6:.2f} M)")
for k, v in out.items():
    print(f"  {k:12s} {tuple(v.shape)}")
print("  p(fake)     ", torch.softmax(out["logits"], 1)[:, 1].tolist())
