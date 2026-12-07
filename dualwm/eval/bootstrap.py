"""Bootstrap intervals over windows and over episodes (the evaluation windows come from fewer episodes than windows, so
episode-clustered intervals resample whole episodes)."""
from __future__ import annotations

import numpy as np


def boot_mean(x, n: int = 4000, seed: int = 0):
    """-> (mean, 2.5 %, 97.5 %, n) of a window-bootstrap of the mean (non-finite values dropped)."""
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if len(x) < 2:
        return (float(x.mean()) if len(x) else float("nan")), float("nan"), float("nan"), len(x)
    m = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), len(x)


def episode_members(episode_ids):
    """window positions grouped by episode: list of index arrays"""
    ep = np.asarray(episode_ids)
    return [np.where(ep == e)[0] for e in np.unique(ep)]


def cluster_draw(rng, members):
    """one episode-clustered resample: the windows of len(members) episodes drawn with replacement"""
    return np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))])


def paired_ci(d, members=None, n: int = 2000, seed: int = 0):
    """Paired differences d (per window) -> dict(diff, ci_window, ci_episode or None, n); None for < 2 windows."""
    d = np.asarray(d, float)
    if len(d) < 2:
        return None
    rng = np.random.default_rng(seed)
    w = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    out = dict(diff=float(d.mean()), ci_window=[float(np.percentile(w, 2.5)), float(np.percentile(w, 97.5))],
               ci_episode=None, n=int(len(d)))
    if members is not None:
        c = np.array([d[cluster_draw(rng, members)].mean() for _ in range(n)])
        out["ci_episode"] = [float(np.percentile(c, 2.5)), float(np.percentile(c, 97.5))]
    return out


def paired_ci_fn(fn_a, fn_b, W: int, members=None, n: int = 100, seed: int = 1):
    """Paired difference of a statistic computed on resampled windows (FID, FVD): fn_a(w) - fn_b(w) for the same
    resampled window indices w in both runs. -> dict(diff, ci_window, ci_episode or None, n_boot)."""
    allw = np.arange(W)
    d0 = fn_a(allw) - fn_b(allw)
    r1, r2 = np.random.default_rng(seed), np.random.default_rng(seed + 1)
    bw, bc = [], []
    for _ in range(n):
        w = r1.integers(0, W, W)
        bw.append(fn_a(w) - fn_b(w))
        if members is not None:
            w = cluster_draw(r2, members)
            bc.append(fn_a(w) - fn_b(w))
    out = dict(diff=float(d0), ci_window=[float(np.percentile(bw, 2.5)), float(np.percentile(bw, 97.5))],
               ci_episode=None, n_boot=int(n))
    if members is not None:
        out["ci_episode"] = [float(np.percentile(bc, 2.5)), float(np.percentile(bc, 97.5))]
    return out


def significant(ci) -> bool:
    return ci is not None and not (ci[0] <= 0 <= ci[1])
