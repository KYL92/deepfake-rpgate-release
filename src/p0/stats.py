"""Statistics for the P0 pilot: Wilcoxon signed-rank, Hodges-Lehmann, video bootstrap CIs, Holm, bootstrap AUC."""
from __future__ import annotations
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score


def hodges_lehmann(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan")
    i, j = np.triu_indices(len(x))
    return float(np.median((x[i] + x[j]) / 2.0))


def boot_ci(x: np.ndarray, fn, n_boot: int = 10000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    if fn is np.median:
        vals = np.median(x[idx], axis=1)
    else:
        vals = np.array([fn(x[r]) for r in idx])
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def hl_boot_ci(x: np.ndarray, n_boot: int = 10000, seed: int = 0) -> tuple[float, float]:
    """Bootstrap CI of the Hodges-Lehmann estimate, vectorised over Walsh averages."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    i, j = np.triu_indices(n)
    vals = np.empty(n_boot)
    chunk = max(1, int(2e7 // len(i)))
    for s in range(0, n_boot, chunk):
        b = min(chunk, n_boot - s)
        idx = rng.integers(0, n, size=(b, n))
        xs = x[idx]
        vals[s:s + b] = np.median((xs[:, i] + xs[:, j]) / 2.0, axis=1)
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def wilcoxon_p(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    x = x[x != 0]
    if len(x) < 5:
        return float("nan")
    return float(stats.wilcoxon(x, alternative="two-sided").pvalue)


def holm(pvals: list[float]) -> list[float]:
    p = np.asarray(pvals, float)
    m = np.isfinite(p).sum()
    order = np.argsort(np.where(np.isfinite(p), p, np.inf))
    adj = np.full_like(p, np.nan)
    running = 0.0
    for rank, k in enumerate(order):
        if not np.isfinite(p[k]):
            continue
        running = max(running, (m - rank) * p[k])
        adj[k] = min(1.0, running)
    return adj.tolist()


def summarize_log_ratio(x: np.ndarray, n_boot: int = 10000, seed: int = 0) -> dict:
    """x = log ratio per video. Returns median ratio, HL ratio with bootstrap CI, Wilcoxon p (H0: ratio = 1)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    hl = hodges_lehmann(x)
    lo, hi = hl_boot_ci(x, n_boot, seed)
    return dict(n=int(len(x)), median=float(np.exp(np.median(x))) if len(x) else np.nan, hl=float(np.exp(hl)),
                ci_lo=float(np.exp(lo)), ci_hi=float(np.exp(hi)), p=wilcoxon_p(x), frac_gt1=float((x > 0).mean()) if len(x) else np.nan)


def auc_boot(scores_pos: np.ndarray, scores_neg: np.ndarray, n_boot: int = 10000, seed: int = 0) -> dict:
    """AUC of positive (fake) vs negative (real) video-level scores with a bootstrap CI over videos (both groups)."""
    p = np.asarray(scores_pos, float); n = np.asarray(scores_neg, float)
    p, n = p[np.isfinite(p)], n[np.isfinite(n)]
    if len(p) == 0 or len(n) == 0:
        return dict(auc=np.nan, ci_lo=np.nan, ci_hi=np.nan, n_pos=len(p), n_neg=len(n))
    rng = np.random.default_rng(seed)
    y = np.r_[np.ones(len(p)), np.zeros(len(n))]
    s = np.r_[p, n]
    auc = roc_auc_score(y, s)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        ip = rng.integers(0, len(p), len(p)); i_n = rng.integers(0, len(n), len(n))
        vals[b] = roc_auc_score(np.r_[np.ones(len(p)), np.zeros(len(n))], np.r_[p[ip], n[i_n]])
    return dict(auc=float(auc), ci_lo=float(np.quantile(vals, 0.025)), ci_hi=float(np.quantile(vals, 0.975)), n_pos=int(len(p)), n_neg=int(len(n)))


def auc_cluster_boot(y: np.ndarray, s: np.ndarray, groups: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    """Frame-level AUC with a video-cluster bootstrap CI (resample videos, keep all their frames)."""
    y = np.asarray(y); s = np.asarray(s, float); groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    auc = roc_auc_score(y, s)
    rng = np.random.default_rng(seed)
    order = np.argsort(inv, kind="stable")
    starts = np.searchsorted(inv[order], np.arange(len(uniq) + 1))
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([order[starts[g]:starts[g + 1]] for g in pick])
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        vals.append(roc_auc_score(yy, s[idx]))
    vals = np.array(vals)
    return dict(auc=float(auc), ci_lo=float(np.quantile(vals, 0.025)), ci_hi=float(np.quantile(vals, 0.975)), n_videos=int(len(uniq)), n_frames=int(len(y)))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, c - h), min(1.0, c + h)
