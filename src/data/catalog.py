"""Enumerate videos of each dataset/split with labels, following the protocol's split rules.

FF++: manipulated video `a_b` follows the split that contains pair {a, b} (official JSON, 720/140/140 ids).
CDF-v2: only List_of_testing_videos.txt (518 videos); the list's label is 1 = real, 0 = fake -> inverted here.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

DATA_ROOT = os.environ.get("DF_DATA_ROOT", "datasets")
DERIVED_ROOT = os.environ.get("DF_DERIVED_ROOT", os.path.join(DATA_ROOT, "derived"))

FF_METHODS = {  # folder name -> manifest method code
    "Deepfakes": "DF",
    "Face2Face": "F2F",
    "FaceSwap": "FaceSwap",
    "NeuralTextures": "NT",
    "FaceShifter": "FSh",
}
FF_TRAIN_METHODS = ("DF", "F2F", "FaceSwap", "NT")  # T1 (FaceShifter is evaluation-only)
FF_SET_TO_COMP = {"FFc23": "c23", "FFc40": "c40", "FFraw": "raw"}
CDF_METHODS = {"Celeb-synthesis": "CDF-synth", "Celeb-real": "CDF-real", "YouTube-real": "YT-real"}


@dataclass(frozen=True)
class VideoItem:
    dataset: str
    split: str
    method: str
    video_id: str
    target_id: str
    source_id: str
    label: int
    path: str
    mask_path: str = ""

    @property
    def key(self) -> str:
        return f"{self.dataset}/{self.method}/{self.video_id}"


def ff_root() -> str:
    return os.path.join(DATA_ROOT, "FF++")


def load_ff_splits() -> dict[str, str]:
    """id -> split, from the official JSON pair lists."""
    out: dict[str, str] = {}
    for split in ("train", "val", "test"):
        with open(os.path.join(ff_root(), "splits", f"{split}.json")) as f:
            for a, b in json.load(f):
                out[a] = split
                out[b] = split
    return out


def list_ff(dataset: str = "FFc23", splits=("train", "val", "test"), methods=None, with_masks: bool = False) -> list[VideoItem]:
    comp = FF_SET_TO_COMP[dataset]
    id2split = load_ff_splits()
    methods = set(methods) if methods else {"real", *FF_METHODS.values()}
    items: list[VideoItem] = []
    odir = os.path.join(ff_root(), "original_sequences", "youtube", comp, "videos")
    if "real" in methods and os.path.isdir(odir):
        for fn in sorted(os.listdir(odir)):
            if not fn.endswith(".mp4"):
                continue
            vid = fn[:-4]
            sp = id2split.get(vid)
            if sp in splits:
                items.append(VideoItem(dataset, sp, "real", vid, vid, "", 0, os.path.join(odir, fn)))
    for folder, code in FF_METHODS.items():
        if code not in methods:
            continue
        mdir = os.path.join(ff_root(), "manipulated_sequences", folder, comp, "videos")
        if not os.path.isdir(mdir):
            continue
        maskdir = os.path.join(ff_root(), "manipulated_sequences", folder, "masks", "videos")
        for fn in sorted(os.listdir(mdir)):
            if not fn.endswith(".mp4"):
                continue
            vid = fn[:-4]
            a, b = vid.split("_")
            sp = id2split.get(a)
            if sp != id2split.get(b):
                raise RuntimeError(f"cross-split pair {vid}")
            if sp in splits:
                mp = os.path.join(maskdir, fn) if with_masks and os.path.exists(os.path.join(maskdir, fn)) else ""
                items.append(VideoItem(dataset, sp, code, vid, a, b, 1, os.path.join(mdir, fn), mp))
    return items


def list_cdf_test() -> list[VideoItem]:
    root = os.path.join(DATA_ROOT, "Celeb-DF-v2")
    items: list[VideoItem] = []
    with open(os.path.join(root, "List_of_testing_videos.txt")) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            lab, rel = line.split()
            label = 1 - int(lab)  # list: 1 = real, 0 = fake -> ours: fake = 1
            folder, fn = rel.split("/")
            vid = fn[:-4]
            parts = vid.split("_")
            target = parts[0]
            source = parts[1] if folder == "Celeb-synthesis" else ""
            items.append(VideoItem("CDFv2", "test", CDF_METHODS[folder], vid, target, source, label, os.path.join(root, rel)))
    return items


def list_set(dataset: str, **kw) -> list[VideoItem]:
    if dataset.startswith("FF"):
        return list_ff(dataset, **kw)
    if dataset == "CDFv2":
        return list_cdf_test()
    raise ValueError(dataset)


def crop_dir(item: VideoItem) -> str:
    return os.path.join(DERIVED_ROOT, "crops", item.dataset, item.method, item.video_id)


def prior_dir(item: VideoItem) -> str:
    return os.path.join(DERIVED_ROOT, "priors", item.dataset, item.method, item.video_id)
