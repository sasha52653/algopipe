"""Statistics for validation: deflated Sharpe ratio, block bootstrap, paired differences."""
from __future__ import annotations
import math
from statistics import NormalDist
import numpy as np

EULER = 0.5772156649015329
Z = NormalDist()


def deflated_sharpe(daily: np.ndarray, n_trials: int, trial_sharpes_daily: list[float] | None = None) -> dict:
    """Probability that the true Sharpe exceeds the best one expected from n_trials attempts by luck alone
    (Bailey and Lopez de Prado, 2014). daily: daily returns. trial_sharpes_daily: per-day Sharpe of each trial in the
    family, for the variance of Sharpe across trials; with fewer than two known, the null variance 1/T is used (what
    the research used for its trial counts of 10, 100 and 450). The variance is never taken below 1/T: a few known
    trials with near-equal Sharpes (a grid of near-identical candidates, or only the first trials of a planned batch)
    would otherwise make the expected maximum vanish while the trial count stays large."""
    x = np.asarray(daily, float); x = x[np.isfinite(x)]; T = len(x)
    if T < 10 or x.std() == 0:
        return {"dsr": None, "trials": n_trials}
    sr = x.mean() / x.std()
    m = x - x.mean(); s2 = (m ** 2).mean()
    skew = (m ** 3).mean() / s2 ** 1.5; kurt = (m ** 4).mean() / s2 ** 2
    if trial_sharpes_daily is not None and len(trial_sharpes_daily) >= 2:
        v = max(float(np.var(trial_sharpes_daily, ddof=1)), 1.0 / T)
    else:
        v = 1.0 / T
    n = max(int(n_trials), 1)
    sr0 = 0.0 if n == 1 else math.sqrt(v) * ((1 - EULER) * Z.inv_cdf(1 - 1 / n) + EULER * Z.inv_cdf(1 - 1 / (n * math.e)))
    den = math.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr ** 2, 1e-12))
    p = Z.cdf((sr - sr0) * math.sqrt(T - 1) / den)
    return {"dsr": round(p, 6), "trials": n, "sharpe_ann": round(sr * math.sqrt(365), 4), "sharpe_expected_max_ann": round(sr0 * math.sqrt(365), 4),
            "days": T, "skew": round(skew, 4), "kurtosis": round(kurt, 4)}


def block_bootstrap_sharpe(daily: np.ndarray, n: int, seed: int = 0, mean_block: int = 10) -> dict:
    """Stationary block bootstrap of daily returns: percentiles of the annualized Sharpe and of the annual return (%)."""
    x = np.asarray(daily, float); x = x[np.isfinite(x)]; T = len(x)
    rng = np.random.default_rng(seed); sh, rt = np.empty(n), np.empty(n)
    for k in range(n):
        idx = np.empty(T, int); i = rng.integers(T)
        for j in range(T):
            idx[j] = i
            i = rng.integers(T) if rng.random() < 1 / mean_block else (i + 1) % T
        y = x[idx]; sh[k] = y.mean() / y.std() * math.sqrt(365) if y.std() > 0 else 0.0; rt[k] = y.mean() * 365 * 100
    q = lambda a, p: round(float(np.percentile(a, p)), 4)
    return {"sharpe_p05": q(sh, 5), "sharpe_p50": q(sh, 50), "sharpe_p95": q(sh, 95), "net_p05": q(rt, 5), "net_p50": q(rt, 50), "share_net_positive": round(float((rt > 0).mean()), 4)}


def paired(a: dict, b: dict) -> dict:
    """a, b: {day: net}. Paired daily difference on common days: mean (% per year) and t statistic."""
    days = sorted(set(a) & set(b))
    if len(days) < 10:
        return {"t": None, "mean": None, "days": len(days)}
    d = np.array([a[x] - b[x] for x in days])
    t = d.mean() / d.std(ddof=1) * math.sqrt(len(d)) if d.std(ddof=1) > 0 else 0.0
    return {"t": round(float(t), 4), "mean": round(float(d.mean() * 365 * 100), 4), "days": len(days)}
