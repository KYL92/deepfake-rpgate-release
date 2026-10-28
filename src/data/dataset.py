"""Manifest-backed frame dataset returning the normalised RGB crop, the boundary prior P (and SDF), label and ids."""
from __future__ import annotations

import os
import random

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .augment import apply_geometry, build_photometric, sample_geometry, to_tensor_normalized
from .priors import band_prior, xray_prior, region_prior, KINDS, signed_distance

TEMPLATE_PATH_DEFAULT = os.environ.get("DF_TEMPLATE_SDF", "datasets/derived/templates/sdf_BT.npy")


def load_manifest(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"video_id": str, "target_id": str, "source_id": str, "hull_frac": float}, keep_default_na=False, na_values=[""])
    df["label"] = df["label"].astype(int)
    return df


def filter_manifest(df: pd.DataFrame, split: str | None = None, methods=None, holdout: str | None = None) -> pd.DataFrame:
    if split:
        df = df[df["split"] == split]
    if methods:
        df = df[df["method"].isin(methods)]
    if holdout:
        df = df[df["method"] != holdout]
    return df.reset_index(drop=True)


class FrameDataset(Dataset):
    def __init__(self, df: pd.DataFrame, cfg: dict, train: bool, seed: int = 0, template_path: str = TEMPLATE_PATH_DEFAULT):
        self.df = df.reset_index(drop=True)
        self.cfg = cfg
        self.train = train
        self.seed = seed
        pc = cfg["data"]["prior"]
        self.boundary = pc.get("boundary", "B1")      # B1 band | B2 xray | B-T template | B-R shuffled | B-U ones
        self.d = float(pc.get("d", 8))
        self.sigma = float(pc.get("sigma", self.d / 2))
        self.need_prior = cfg["model"].get("stream") == "RH" or bool(cfg["model"].get("aux_head")) or cfg["model"].get("input_prior") or cfg["model"].get("feature_modulation") or cfg["model"].get("band_loss")
        self.template = np.load(template_path).astype(np.float32) if os.path.exists(template_path) else None
        # multi-channel region prior (design amendment 06): channels built from the stored per-frame 81-point landmarks
        self.region = pc.get("type", "sdf") == "region"
        self.kind = pc.get("kind", "BO")                   # BO | B | O | F | U  (06 §2.3)
        self.band = pc.get("band", {"o": -8.0, "d": 16.0})
        self.organ_r = int(pc.get("r", 10))
        self.out_size = int(pc.get("out_size", 64))
        self.prior_shape = pc.get("shape", "landmark")
        self.label_source = cfg["data"].get("label_source", "video")   # video | mask (C19: region labels y_k and 16² position labels from the FF++ masks)
        self._ml_cache: dict[str, dict | None] = {}     # landmark | free (template shapes by similarity + organ centres) | centres (template pose, organ centres only)
        tl = template_path.replace(".npy", "_mean_lm81.npy")
        self.template_lm = np.load(tl).astype(np.float32) if os.path.exists(tl) else None
        self._lm_cache: dict[str, np.ndarray] = {}
        self._sdf_cache: dict[str, np.memmap] = {}
        self._photo = None
        self._rng = None
        self._pid = None
        self.aug_cfg = cfg["aug"]
        self.mean, self.std = tuple(cfg["aug"]["normalize"]["mean"]), tuple(cfg["aug"]["normalize"]["std"])

    def __len__(self):
        return len(self.df)

    def _worker_setup(self):
        pid = os.getpid()
        if self._pid != pid:
            wi = torch.utils.data.get_worker_info()
            wid = wi.id if wi is not None else 0
            s = self.seed * 100003 + wid
            self._rng = random.Random(s)
            self._photo = build_photometric(self.aug_cfg, seed=s)
            self._pid = pid
            self._sdf_cache = {}
            self._lm_cache = {}

    def _sdf(self, row) -> np.ndarray | None:
        """Per-frame SDF (float32, 256²) or None when the frame has no landmark prior (template fallback)."""
        if self.boundary == "B-T" or row.lm_source == "B-T" or not isinstance(row.prior_path, str) or row.prior_path == "":
            return None
        p = row.prior_path
        if p not in self._sdf_cache:
            self._sdf_cache[p] = np.load(p, mmap_mode="r")
        s = np.asarray(self._sdf_cache[p][int(row.prior_row)], dtype=np.float32)
        if not np.isfinite(s).all():
            return None
        return s

    def _lm(self, row) -> np.ndarray | None:
        """Per-frame 81-point landmarks in crop coordinates (lm81.npy next to sdf.npy), None if unavailable."""
        if self.boundary == "B-T" or row.lm_source == "B-T" or not isinstance(row.prior_path, str) or row.prior_path == "":
            return None
        fn = "lm81_t.npy" if str(row.lm_source) == "LM1-T" else "lm81.npy"   # LM1-T: original-frame points transformed into the crop
        if str(row.lm_source) not in ("LM1", "LM1-T"):
            return None                                                        # LM2 (MediaPipe) has no dlib index correspondence -> template
        p = os.path.join(os.path.dirname(row.prior_path), fn)
        if p not in self._lm_cache:
            self._lm_cache[p] = np.load(p, mmap_mode="r") if os.path.exists(p) else None
        if self._lm_cache[p] is None:
            return None
        lm = np.asarray(self._lm_cache[p][int(row.prior_row)], dtype=np.float32)
        return lm if np.isfinite(lm).all() else None

    def _mask_labels(self, row, K: int):
        """C19: (region_label (K,) int8 with -1 = unknown, mask16 (1,16,16) float32). Real frames: all 0. Fake frames without
        mask labels: unknown (-1) -> the loss falls back to MIL for them."""
        if int(row.label) == 0:
            return np.zeros(K, np.int8), np.zeros((1, 16, 16), np.float32)
        d = os.path.dirname(row.prior_path) if isinstance(row.prior_path, str) and row.prior_path else ""
        p = os.path.join(d, "mask_labels.npz")
        if p not in self._ml_cache:
            if len(self._ml_cache) > 512:
                self._ml_cache.clear()
            self._ml_cache[p] = None
            if d and os.path.exists(p):
                z = np.load(p)
                self._ml_cache[p] = {"idx": {int(f): i for i, f in enumerate(z["frame_idx"])}, "y": z["y"], "m16": z["mask16"]}
        z = self._ml_cache[p]
        if z is None or int(row.frame_idx) not in z["idx"]:
            return np.full(K, -1, np.int8), np.full((1, 16, 16), -1.0, np.float32)
        i = z["idx"][int(row.frame_idx)]
        return z["y"][i].astype(np.int8), z["m16"][i].astype(np.float32)[None]

    def _prior_from_sdf(self, sdf: np.ndarray | None) -> np.ndarray:
        if self.boundary == "B-U":
            return np.ones((256, 256), np.float32)
        if sdf is None:
            if self.template is None:
                return np.ones((256, 256), np.float32)
            sdf = self.template
        if self.boundary == "B2":
            return xray_prior(sdf, self.d)
        return band_prior(sdf, self.d, self.sigma)

    def _read_image(self, row) -> np.ndarray:
        """RGB uint8 crop; analysis datasets (src/interpret.py) override this to intervene on the image."""
        return cv2.cvtColor(cv2.imread(row.crop_path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    def __getitem__(self, i: int):
        self._worker_setup()
        row = self.df.iloc[i]
        img = self._read_image(row)
        if self.need_prior and self.region:
            return self._getitem_region(i, row, img)
        sdf = None
        if self.need_prior:
            src_row = row
            if self.boundary == "B-R":  # prior from another frame (fixed per index for eval, random for train)
                j = (self._rng.randrange(len(self.df)) if self.train else (i * 7919 + 13) % len(self.df))
                src_row = self.df.iloc[j]
            sdf = self._sdf(src_row)
            if sdf is None and self.template is not None and self.boundary != "B-U":
                sdf = self.template.copy()
        if self.train:
            geo = sample_geometry(self.aug_cfg, self._rng)
            img, sdf, _ = apply_geometry(img, sdf, None, geo)
            img = self._photo(image=img)["image"]
        x = torch.from_numpy(to_tensor_normalized(img, self.mean, self.std))
        out = {"image": x, "label": int(row.label), "video_id": str(row.video_id), "method": str(row.method),
               "frame_idx": int(row.frame_idx), "lm_source": str(row.lm_source), "dfb_equiv": int(row.fail_stage == "none")}
        if self.need_prior:
            P = self._prior_from_sdf(sdf)
            out["prior"] = torch.from_numpy(P)[None]
            if self.cfg["model"].get("input_prior"):
                out["sdf"] = torch.from_numpy(sdf if sdf is not None else np.full((256, 256), 64.0, np.float32))[None]
        return out

    def _getitem_region(self, i: int, row, img: np.ndarray):
        """Region-prior path (06 §2): landmarks (own frame; template for LM2/B-T/failures; another frame for B-R′) follow the
        geometric augmentation as points, then the partition is rebuilt from the augmented shape. Returns prior (K,out,out)
        and prior_valid (K,) for the region losses."""
        src_row = row
        if self.boundary == "B-R":
            j = (self._rng.randrange(len(self.df)) if self.train else (i * 7919 + 13) % len(self.df))
            src_row = self.df.iloc[j]
        kind = "U" if self.boundary == "B-U" else self.kind
        lm = None if kind == "U" else (self.template_lm.copy() if self.boundary == "B-T" else self._lm(src_row))
        if lm is None and kind != "U" and self.template_lm is not None:
            lm = self.template_lm.copy()
        geo = None
        if self.train:
            geo = sample_geometry(self.aug_cfg, self._rng)
            img, _, lm = apply_geometry(img, None, lm, geo)
            img = self._photo(image=img)["image"]
        x = torch.from_numpy(to_tensor_normalized(img, self.mean, self.std))
        out = {"image": x, "label": int(row.label), "video_id": str(row.video_id), "method": str(row.method),
               "frame_idx": int(row.frame_idx), "lm_source": str(row.lm_source), "dfb_equiv": int(row.fail_stage == "none")}
        P, valid = region_prior(lm, kind, 256, self.out_size, self.band, self.organ_r, self.sigma, shape=self.prior_shape, tpl81=self.template_lm)
        out["prior"] = torch.from_numpy(P)
        out["prior_valid"] = torch.from_numpy(valid)
        if self.label_source == "mask":
            yk, m16 = self._mask_labels(row, P.shape[0])
            if geo is not None and m16[0, 0, 0] >= 0:                       # follow the image geometry (flip, rotation) at 16²
                m = m16[0]
                if geo["flip"]:
                    m = np.ascontiguousarray(m[:, ::-1])
                if geo["angle"] != 0.0:
                    Mr = cv2.getRotationMatrix2D((7.5, 7.5), geo["angle"], 1.0)
                    m = cv2.warpAffine(m, Mr, (16, 16), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
                m16 = m[None]
            out["region_label"] = torch.from_numpy(yk.astype(np.int64))
            out["mask_dense"] = torch.from_numpy(m16)
        return out
