"""High-frequency stream: fixed SRM kernels (fp32) -> 4 conv blocks -> stride 8, 56 channels -> phi (1x1)."""
from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

SRM_YAML = os.path.join(os.path.dirname(__file__), "..", "..", "configs", "hf", "srm3.yaml")


def load_srm_kernels(path: str = SRM_YAML) -> torch.Tensor:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    ks = [torch.tensor(k["values"], dtype=torch.float32) * float(k["scale"]) for k in cfg["kernels"]]
    return torch.stack(ks, 0)  # (3, 5, 5)


class SRMConv(nn.Module):
    """Depthwise application of the 3 SRM kernels to each of the 3 RGB channels -> 9 channels. Always fp32."""

    def __init__(self):
        super().__init__()
        k = load_srm_kernels()  # (3,5,5)
        w = k.unsqueeze(1).repeat(3, 1, 1, 1)  # (9,1,5,5): groups=3 -> each RGB channel gets the 3 kernels
        self.register_buffer("weight", w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type="cuda", enabled=False):
            x = x.float()
            return F.conv2d(x, self.weight, padding=2, groups=3)


def conv_block(cin: int, cout: int, stride: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class HFBranch(nn.Module):
    def __init__(self, out_channels: int = 56, widths=(16, 32, 48)):
        super().__init__()
        self.srm = SRMConv()
        w1, w2, w3 = widths
        self.blocks = nn.Sequential(
            conv_block(9, w1, 1),
            conv_block(w1, w2, 2),   # stride 2
            conv_block(w2, w3, 2),   # stride 4
            conv_block(w3, out_channels, 2),  # stride 8
        )
        self.phi = nn.Conv2d(out_channels, out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = self.srm(x)
        return self.phi(self.blocks(r.to(x.dtype) if not torch.is_autocast_enabled() else r))
