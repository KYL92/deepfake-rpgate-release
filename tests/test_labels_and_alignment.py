"""Label mapping unit tests (CDF inversion, FF++ folder mapping) and prior/augmentation alignment (<= 1 px)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, cv2, random
import pytest
from src.data import catalog
from src.data.augment import apply_geometry, sample_geometry
from src.data.priors import signed_distance, band_prior


needs_cdf = pytest.mark.skipif(not os.path.exists(os.path.join(catalog.DATA_ROOT, "Celeb-DF-v2", "List_of_testing_videos.txt")), reason="Celeb-DF v2 not available (DF_DATA_ROOT)")
needs_ff = pytest.mark.skipif(not os.path.exists(os.path.join(catalog.DATA_ROOT, "FF++", "splits", "train.json")), reason="FaceForensics++ not available (DF_DATA_ROOT)")


@needs_cdf
def test_cdf_label_inversion():
    items = catalog.list_cdf_test()
    assert len(items) == 518
    by = {}
    for i in items:
        by.setdefault((i.method, i.label), 0); by[(i.method, i.label)] += 1
    assert by == {("CDF-synth", 1): 340, ("CDF-real", 0): 108, ("YT-real", 0): 70}
    # explicit lines of the list: "1 YouTube-real/..." must be real (label 0), "0 Celeb-synthesis/..." fake (1)
    for i in items:
        assert (i.label == 1) == (i.method == "CDF-synth")
        assert ("synthesis" in i.path) == (i.label == 1)


@needs_ff
def test_ff_folder_label_and_split():
    items = catalog.list_ff("FFc23")
    assert len(items) == 6000
    for i in items:
        assert (i.label == 1) == ("manipulated_sequences" in i.path)
        assert (i.method == "real") == ("original_sequences" in i.path)
        folder = i.path.split("/manipulated_sequences/")[1].split("/")[0] if i.label else None
        if folder:
            assert catalog.FF_METHODS[folder] == i.method
    id2split = catalog.load_ff_splits()
    for i in items:
        assert id2split[i.target_id] == i.split
        if i.source_id:
            assert id2split[i.source_id] == i.split
    counts = {}
    for i in items:
        counts[(i.split, i.method)] = counts.get((i.split, i.method), 0) + 1
    assert all(v == {"train": 720, "val": 140, "test": 140}[s] for (s, m), v in counts.items())


def test_geometry_alignment_le_1px():
    """Warped SDF vs SDF recomputed from the identically transformed landmarks: mean |diff| inside the band <= 1 px
    (the discretisation floor of the distance transform itself is ~0.3 px)."""
    rng = random.Random(0)
    base = np.array([[128 + 60 * np.cos(t), 140 + 75 * np.sin(t)] for t in np.linspace(0, 2 * np.pi, 40, endpoint=False)], np.float32)
    cfg = {"hflip_p": 0.5, "rotate": {"limit": [-10, 10], "p": 1.0}}
    img = np.zeros((256, 256, 3), np.uint8)
    worst = 0.0
    for _ in range(30):
        geo = sample_geometry(cfg, rng)
        sdf0 = signed_distance(base, 256)
        _, sdf_aug, pts_aug = apply_geometry(img, sdf0, base.copy(), geo)
        sdf_ref = signed_distance(pts_aug, 256)
        band = np.abs(sdf_ref) <= 8
        worst = max(worst, float(np.abs(sdf_aug - sdf_ref)[band].mean()))
        P = band_prior(sdf_aug, 8, 4)
        assert P.max() > 0.9 and P.min() < 0.01
    assert worst <= 1.0, worst
