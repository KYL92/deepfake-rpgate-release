"""Region-mechanism analyses on finished runs (design amendment 06 §6.2, protocol amendment 07 §2):

(1) region knockout  — G_k = 0 at test time, done with forward hooks on the HF projections (no model change):
                       per-region map φ_k: zero the k-th 56-channel block of phi_k's output; shared map (K = 1): zero φ.
(2) pooled logits    — z_k of the RGB auxiliary head and of the HF head (06 §6.2 items 4–5), exported per frame.
(3) Grad-CAM         — class-contrastive (logit_fake − logit_real) maps at the backbone stride-8 tap (every condition)
                       and at the HF tail input (fused map, RH conditions); region concentration = mass in H_k / area of H_k.
(4) region occlusion — RGB intervention inside one landmark region (blur / mean fill / inpainting) with the prior unchanged.
Regions H_k for (3) and (4) come from the frame's own 81-point landmarks (LM1 / LM1-T), template layout otherwise.
"""
from __future__ import annotations

import os
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data.dataset import FrameDataset
from .data.priors import KINDS, region_partition
from .evaluate import SCORE_COLS
from .models.detector import Detector

REGIONS = ["band", "eyes", "nose", "mouth", "skin"]
DEFAULT_BAND = {"o": -4.0, "d": 12.0}   # 07 §1: s in [-16, 8]


def region_names(cfg: dict) -> list[str]:
    """Prior channel names of a run: 5 regions (BO), band only (B), face (F) or the legacy single-channel band prior."""
    pc = cfg["data"].get("prior", {})
    if pc.get("type", "sdf") != "region":
        return ["band"]
    return list(KINDS[pc.get("kind", "BO")])


def knockout_names(model: Detector, cfg: dict) -> list[str]:
    """Which knockouts a model admits: one per prior channel for gated RH models, 'hf' (whole HF stream) for the ungated
    RH model (C2), none for RGB-only models."""
    if getattr(model, "stream", "R") != "RH":
        return []
    if model.gate == "none":
        return ["hf"]
    if model.hf_map == "shared_weighted":
        return []
    return region_names(cfg)


class Knockout:
    """Context manager zeroing the HF contribution of the given prior channels (G_k = 0 for every listed k)."""

    def __init__(self, model: Detector, ks: list[int]):
        self.model, self.ks, self.h = model, list(ks), None

    def __enter__(self):
        m = self.model
        if m.hf_map == "per_region" and m.K > 1:
            c8, ks = m.c8, self.ks

            def hook(_mod, _inp, out):
                out = out.clone()
                for k in ks:
                    out[:, k * c8:(k + 1) * c8] = 0
                return out
            self.h = m.phi_k.register_forward_hook(hook)
        else:                                       # shared φ (K = 1, or gate none): the whole HF term
            assert all(k == 0 for k in self.ks), self.ks
            self.h = m.hf.phi.register_forward_hook(lambda _m, _i, out: torch.zeros_like(out))
        return self

    def __exit__(self, *a):
        self.h.remove()


# ----------------------------------------------------------------------------------------------
# datasets
# ----------------------------------------------------------------------------------------------
def _lm_frame(ds: FrameDataset, row) -> np.ndarray | None:
    """Own-frame 81-point landmarks (crop coordinates) regardless of the prior's boundary setting; None if unavailable."""
    if not isinstance(row.prior_path, str) or row.prior_path == "" or str(row.lm_source) not in ("LM1", "LM1-T"):
        return None
    fn = "lm81_t.npy" if str(row.lm_source) == "LM1-T" else "lm81.npy"
    p = os.path.join(os.path.dirname(row.prior_path), fn)
    cache = ds.__dict__.setdefault("_lmf_cache", {})
    if p not in cache:
        cache[p] = np.load(p, mmap_mode="r") if os.path.exists(p) else None
    if cache[p] is None:
        return None
    lm = np.asarray(cache[p][int(row.prior_row)], dtype=np.float32)
    return lm if np.isfinite(lm).all() else None


def hard_regions(lm81: np.ndarray, band: dict, r: int, size: int = 256) -> dict[str, np.ndarray]:
    part = region_partition(lm81, size, band, r)
    return {k: part[k] for k in REGIONS + ["face"]}


def occlude(img: np.ndarray, m: np.ndarray, mode: str, sigma: float = 4.0, feather: float = 2.0) -> np.ndarray:
    """Replace the RGB content inside mask m (uint8 0/1, 256²): blur (Gaussian σ px), mean (region mean colour) or
    inpaint (Telea, radius 3). The mask edge is feathered by `feather` px so that the intervention adds no sharp seam."""
    if m.sum() == 0:
        return img
    if mode == "blur":
        k = int(2 * round(3 * sigma) + 1)
        alt = cv2.GaussianBlur(img, (k, k), sigma)
    elif mode == "mean":
        alt = np.empty_like(img)
        alt[:] = img[m > 0].reshape(-1, 3).mean(0).round().astype(np.uint8)
    elif mode == "inpaint":
        alt = cv2.inpaint(img, (m > 0).astype(np.uint8), 3, cv2.INPAINT_TELEA)
    else:
        raise ValueError(mode)
    w = m.astype(np.float32)
    if feather > 0:
        k = int(2 * round(3 * feather) + 1)
        w = cv2.GaussianBlur(w, (k, k), feather)
    w = w[..., None]
    return np.clip(img.astype(np.float32) * (1 - w) + alt.astype(np.float32) * w, 0, 255).astype(np.uint8)


class OccludedFrameDataset(FrameDataset):
    """Eval-time region occlusion (06 §6.2 item 2). region 'none' = control pass through the same code path."""

    def __init__(self, df, cfg, region: str, mode: str = "blur", sigma: float = 4.0, feather: float = 2.0,
                 band: dict | None = None, r: int = 10, **kw):
        super().__init__(df, cfg, train=False, **kw)
        self.occ_region, self.occ_mode, self.occ_sigma, self.occ_feather = region, mode, float(sigma), float(feather)
        self.occ_band, self.occ_r = band or DEFAULT_BAND, int(r)
        self.n_template = 0

    def _read_image(self, row):
        img = super()._read_image(row)
        if self.occ_region == "none":
            return img
        lm = _lm_frame(self, row)
        if lm is None:
            lm = self.template_lm
            self.n_template += 1
        m = hard_regions(lm, self.occ_band, self.occ_r)[self.occ_region]
        return occlude(img, m, self.occ_mode, self.occ_sigma, self.occ_feather)


class RegionMaskDataset(FrameDataset):
    """Frames plus the hard region partition of the frame (own landmarks, template fallback) area-averaged to 64²
    (K+1 channels: band, eyes, nose, mouth, skin, face), and the 16² manipulation-mask position label when the video has
    mask_labels.npz (train/val; -1 otherwise). Used for the Grad-CAM concentration ratios."""

    def __init__(self, df, cfg, band: dict | None = None, r: int = 10, **kw):
        super().__init__(df, cfg, train=False, **kw)
        self.reg_band, self.reg_r = band or DEFAULT_BAND, int(r)

    def __getitem__(self, i):
        out = super().__getitem__(i)
        row = self.df.iloc[i]
        lm = _lm_frame(self, row)
        own = lm is not None
        if lm is None:
            lm = self.template_lm
        hr = hard_regions(lm, self.reg_band, self.reg_r)
        R = np.stack([cv2.resize(hr[k].astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA) for k in REGIONS + ["face"]], 0)
        out["regions"] = torch.from_numpy(R)
        out["lm_own"] = int(own)
        if int(row.label) == 1:
            _, m16 = self._mask_labels(row, 5)
        else:
            m16 = np.full((1, 16, 16), -1.0, np.float32)
        out["mask16"] = torch.from_numpy(m16)
        return out


# ----------------------------------------------------------------------------------------------
# scoring
# ----------------------------------------------------------------------------------------------
def _loader(ds, cfg, batch_size=None, num_workers=None):
    bs = batch_size or cfg["train"].get("eval_batch_size", 128)
    nw = cfg["system"]["num_workers"] if num_workers is None else num_workers
    return DataLoader(ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True, persistent_workers=False)


def _to_dev(b, cfg, device="cuda"):
    x = b["image"].to(device, non_blocking=True)
    if cfg["train"].get("channels_last", True):
        x = x.contiguous(memory_format=torch.channels_last)
    P = b["prior"].to(device, non_blocking=True) if "prior" in b else None
    S = b["sdf"].to(device, non_blocking=True) if "sdf" in b else None
    return x, P, S


def _base_rows(b, lg: np.ndarray, p: np.ndarray) -> dict:
    n = len(p)
    return {"vkey": [f'{b["method"][i]}/{b["video_id"][i]}' for i in range(n)], "video_id": list(b["video_id"]), "method": list(b["method"]),
            "label": b["label"].numpy().astype(int), "frame_idx": b["frame_idx"].numpy().astype(int), "logit_real": lg[:, 0], "logit_fake": lg[:, 1],
            "p_fake": p, "lm_source": list(b["lm_source"]), "dfb_equiv": b["dfb_equiv"].numpy().astype(int)}


@torch.no_grad()
def score_frames(model: Detector, ds, cfg: dict, knockout: list[int] | None = None, export_z: bool = False,
                 batch_size=None, num_workers=None, device="cuda") -> tuple[pd.DataFrame, dict]:
    """Score a dataset (optionally under a knockout), returning the SCORE_COLS frame plus z_k columns when export_z."""
    dl = _loader(ds, cfg, batch_size, num_workers)
    model.eval()
    use_bf16 = cfg["train"].get("precision", "bf16") == "bf16"
    names = region_names(cfg)
    chunks = []
    t0 = time.time(); n = 0
    ctx = Knockout(model, knockout) if knockout else _NullCtx()
    with ctx:
        for b in dl:
            x, P, S = _to_dev(b, cfg, device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(x, P, S)
            lg = out["logits"].float()
            p = torch.softmax(lg, 1)[:, 1]
            d = _base_rows(b, lg.cpu().numpy(), p.cpu().numpy())
            if export_z and P is not None:
                for head, key in (("rgb", "aux_logits"), ("hf", "hf_logits")):
                    if key in out:
                        z = Detector._pooled_logit(out[key], P).cpu().numpy()
                        for k, nm in enumerate(names[:z.shape[1]]):
                            d[f"z_{head}_{nm}"] = z[:, k]
                if "G" in out:
                    G = out["G"].float()
                    for k, nm in enumerate(names[:G.shape[1]]):
                        d[f"G_{nm}"] = G[:, k].mean((1, 2)).cpu().numpy()
            chunks.append(pd.DataFrame(d)); n += len(p)
    el = time.time() - t0
    df = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=SCORE_COLS)
    return df, {"v_eval": n / max(el, 1e-6), "n": n, "seconds": el}


class _NullCtx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def gradcam_regions(model: Detector, ds: RegionMaskDataset, cfg: dict, taps=("rgb8", "fused"), batch_size=None, num_workers=None,
                    device="cuda") -> pd.DataFrame:
    """Per-frame Grad-CAM region masses. For each tap: mass_{tap}_{k} = Σ_x CAM(x)·H_k(x) with CAM ≥ 0 normalised to sum 1 at
    64², area_k = mean(H_k); concentration ratio = mass_k / area_k (1 = no preference). mass_{tap}_mask uses the 16²
    manipulation-mask position label when the video has one (train/val fakes), NaN otherwise."""
    taps = [t for t in taps if t == "rgb8" or getattr(model, "stream", "R") == "RH"]
    dl = _loader(ds, cfg, batch_size, num_workers)
    model.eval()
    for prm in model.parameters():
        prm.requires_grad_(False)
    use_bf16 = cfg["train"].get("precision", "bf16") == "bf16"
    feats: dict = {}
    hooks = []
    if "rgb8" in taps:
        hooks.append(model.backbone.blocks[2].register_forward_hook(lambda _m, _i, o: feats.__setitem__("rgb8", o)))
    if "fused" in taps:
        hooks.append(model.tail.register_forward_pre_hook(lambda _m, i: feats.__setitem__("fused", i[0])))
    chunks = []
    for b in dl:
        x, P, S = _to_dev(b, cfg, device)
        x.requires_grad_(True)
        feats.clear()
        with torch.enable_grad():
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(x, P, S)
            acts = {t: feats[t] for t in taps}
            for a in acts.values():
                a.retain_grad()
            s = (out["logits"][:, 1] - out["logits"][:, 0]).float().sum()
            s.backward()
        lg = out["logits"].detach().float()
        p = torch.softmax(lg, 1)[:, 1]
        d = _base_rows(b, lg.cpu().numpy(), p.cpu().numpy())
        R = b["regions"].to(device)                                      # (B,6,64,64)
        m16 = b["mask16"].to(device)                                     # (B,1,16,16), -1 = unknown
        d["lm_own"] = b["lm_own"].numpy().astype(int)
        area = R.mean((2, 3))                                            # (B,6)
        for k, nm in enumerate(REGIONS + ["face"]):
            d[f"area_{nm}"] = area[:, k].cpu().numpy()
        has_mask = (m16.flatten(1).min(1).values >= 0)
        m64 = F.interpolate(m16.clamp_min(0), size=(64, 64), mode="nearest")[:, 0]
        d["area_mask"] = torch.where(has_mask, m64.mean((1, 2)), torch.full_like(has_mask, float("nan"), dtype=torch.float32)).cpu().numpy()
        for t, a in acts.items():
            g, A = a.grad.float(), a.detach().float()
            w = g.mean((2, 3), keepdim=True)
            cam = F.relu((w * A).sum(1, keepdim=True))                  # (B,1,h,w)
            cam = F.interpolate(cam, size=(64, 64), mode="bilinear", align_corners=False)[:, 0]
            cam = cam / cam.flatten(1).sum(1).clamp_min(1e-12).view(-1, 1, 1)
            d[f"camsum_{t}"] = (A * w).sum(1).flatten(1).sum(1).cpu().numpy()   # raw (signed) evidence mass, before ReLU/normalisation
            for k, nm in enumerate(REGIONS + ["face"]):
                d[f"mass_{t}_{nm}"] = (cam * R[:, k]).sum((1, 2)).cpu().numpy()
            mm = (cam * m64).sum((1, 2))
            d[f"mass_{t}_mask"] = torch.where(has_mask, mm, torch.full_like(mm, float("nan"))).cpu().numpy()
        chunks.append(pd.DataFrame(d))
    for h in hooks:
        h.remove()
    return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()


def subsample_frames(df: pd.DataFrame, per_video: int) -> pd.DataFrame:
    """Evenly spaced `per_video` frames of every (method, video): the frame ranks round(linspace(0, n−1, min(per_video, n)))."""
    if per_video <= 0:
        return df
    d = df.sort_values(["method", "video_id", "frame_idx"])
    g = d.groupby(["method", "video_id"], sort=False)
    n = g["frame_idx"].transform("size").values.astype(int)
    r = g.cumcount().values.astype(int)
    m = np.minimum(per_video, n)
    j = np.where(n > 1, np.rint(r * (m - 1) / np.maximum(n - 1, 1)), 0)
    back = np.where(m > 1, np.rint(j * (n - 1) / np.maximum(m - 1, 1)), 0)
    return d[back == r].reset_index(drop=True)
