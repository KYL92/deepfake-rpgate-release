"""Frame/video metrics matching DeepfakeBench training/metrics/utils.py, plus threshold metrics with tau_val."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn import metrics as skm


def eer_dfb(y_true: np.ndarray, y_score: np.ndarray) -> float:
    fpr, tpr, _ = skm.roc_curve(y_true, y_score, pos_label=1)
    fnr = 1 - tpr
    return float(fpr[np.nanargmin(np.abs(fnr - fpr))])


def video_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Video score = mean frame p_fake; video label = int(mean label) (DeepfakeBench)."""
    key = "vkey" if "vkey" in df.columns else "video_id"  # vkey = method/video_id (FF++ reuses a_b names across methods)
    g = df.groupby(key, sort=False).agg(p_fake=("p_fake", "mean"), label=("label", "mean"), n=("p_fake", "size"), method=("method", "first"))
    g["label"] = g["label"].astype(int)
    return g.reset_index()


def basic_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=np.float64)
    out = {"n_real": int((y_true == 0).sum()), "n_fake": int((y_true == 1).sum())}
    if out["n_real"] == 0 or out["n_fake"] == 0:
        out.update(auc=np.nan, ap=np.nan, eer=np.nan)
    else:
        fpr, tpr, _ = skm.roc_curve(y_true, y_score, pos_label=1)
        out["auc"] = float(skm.auc(fpr, tpr))
        out["ap"] = float(skm.average_precision_score(y_true, y_score))
        out["eer"] = float(fpr[np.nanargmin(np.abs((1 - tpr) - fpr))])
    out["acc05"] = float(((y_score > 0.5).astype(int) == y_true).mean())
    out["const_acc"] = float(max(out["n_real"], out["n_fake"]) / max(1, len(y_true)))
    return out


def threshold_metrics(y_true: np.ndarray, y_score: np.ndarray, tau: float) -> dict:
    y_true = np.asarray(y_true).astype(int)
    pred = (np.asarray(y_score) >= tau).astype(int)  # >= matches sklearn roc_curve thresholds
    acc_real = float((pred[y_true == 0] == 0).mean()) if (y_true == 0).any() else np.nan
    acc_fake = float((pred[y_true == 1] == 1).mean()) if (y_true == 1).any() else np.nan
    return {"tau": float(tau), "acc_tau": float((pred == y_true).mean()), "bacc_tau": float(np.nanmean([acc_real, acc_fake])),
            "acc_real": acc_real, "acc_fake": acc_fake}


def select_tau_youden(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Threshold on validation frame scores maximising Youden's J = TPR - FPR (= 2*bACC - 1)."""
    fpr, tpr, thr = skm.roc_curve(y_true, y_score, pos_label=1)
    j = tpr - fpr
    k = int(np.argmax(j))
    t = float(thr[k])
    return min(max(t, 0.0), 1.0) if np.isfinite(t) else 0.5


def evaluate_scores(df: pd.DataFrame, tau: float | None = None) -> dict:
    """df columns: video_id, method, label, p_fake. Returns frame- and video-level metric dicts."""
    res = {}
    fr = basic_metrics(df["label"].values, df["p_fake"].values)
    vs = video_scores(df)
    vi = basic_metrics(vs["label"].values, vs["p_fake"].values)
    if tau is not None:
        fr.update(threshold_metrics(df["label"].values, df["p_fake"].values, tau))
        vi.update(threshold_metrics(vs["label"].values, vs["p_fake"].values, tau))
    fr["n_video"] = vi["n_video"] = int(len(vs))
    res["frame"], res["video"] = fr, vi
    return res
