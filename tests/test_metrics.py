"""Metric implementation vs sklearn and vs the DeepfakeBench video aggregation (copied verbatim)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, pandas as pd
from sklearn import metrics as skm
from src.metrics import evaluate_scores, eer_dfb, select_tau_youden, threshold_metrics


def dfb_get_video_metrics(image, pred, label):
    result_dict = {}
    new_label, new_pred = [], []
    for item in np.transpose(np.stack((image, pred, label)), (1, 0)):
        s = item[0]
        parts = s.split('/')
        a = parts[-2]
        if a not in result_dict:
            result_dict[a] = []
        result_dict[a].append(item)
    for video in result_dict.values():
        pred_sum = label_sum = leng = 0
        for frame in video:
            pred_sum += float(frame[1]); label_sum += int(frame[2]); leng += 1
        new_pred.append(pred_sum / leng); new_label.append(int(label_sum / leng))
    fpr, tpr, _ = skm.roc_curve(new_label, new_pred)
    return skm.auc(fpr, tpr)


def make_df(seed=0, n_vid=60, k=32):
    rng = np.random.default_rng(seed)
    rows = []
    for v in range(n_vid):
        lab = int(v % 5 != 0)
        for f in range(k):
            p = np.clip(rng.normal(0.65 if lab else 0.35, 0.3), 0, 1)
            rows.append(dict(video_id=f"v{v:03d}", method="x", label=lab, frame_idx=f, p_fake=p))
    return pd.DataFrame(rows)


def test_frame_metrics_match_sklearn():
    df = make_df()
    r = evaluate_scores(df)["frame"]
    assert abs(r["auc"] - skm.roc_auc_score(df.label, df.p_fake)) < 1e-9
    assert abs(r["ap"] - skm.average_precision_score(df.label, df.p_fake)) < 1e-9
    assert abs(r["eer"] - eer_dfb(df.label.values, df.p_fake.values)) < 1e-12


def test_video_auc_matches_dfb():
    df = make_df(1)
    names = [f"set/{v}/{f:04d}.png" for v, f in zip(df.video_id, df.frame_idx)]
    ref = dfb_get_video_metrics(np.array(names), df.p_fake.values.astype(str), df.label.values.astype(str))
    r = evaluate_scores(df)["video"]
    assert abs(r["auc"] - ref) < 1e-9


def test_tau_youden_and_threshold_metrics():
    df = make_df(2)
    tau = select_tau_youden(df.label.values, df.p_fake.values)
    tm = threshold_metrics(df.label.values, df.p_fake.values, tau)
    fpr, tpr, thr = skm.roc_curve(df.label, df.p_fake)
    assert abs(tm["bacc_tau"] - (1 + (tpr - fpr).max()) / 2) < 1e-9
    assert 0 <= tau <= 1


def test_edge_single_class():
    df = make_df(3)
    df["label"] = 1
    r = evaluate_scores(df)["frame"]
    assert np.isnan(r["auc"]) and r["const_acc"] == 1.0
