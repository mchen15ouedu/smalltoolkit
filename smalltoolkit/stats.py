"""Skill scores, trend tests, and resampling.

The skill-score functions (RMSE / bias / NSE / CC ...) were reimplemented at
least a dozen times in Python and again in R, often as Python loops carrying a
real bug (``m[i] == np.nan`` instead of ``=``, which silently never matches).
Here they are single, vectorized, NaN-safe definitions.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "align_valid",
    "rmse",
    "mae",
    "bias",
    "rbias",
    "nbias",
    "symmetric_bias",
    "nse",
    "kge",
    "cc",
    "skill_scores",
    "linear_trend",
    "mann_kendall",
    "lowess_fit",
    "bootstrap_resample",
]


def align_valid(sim, obs):
    """Return ``(sim, obs)`` as 1-D float arrays with non-finite pairs dropped."""
    sim = np.asarray(sim, dtype="float64").ravel()
    obs = np.asarray(obs, dtype="float64").ravel()
    if sim.shape != obs.shape:
        raise ValueError(f"shape mismatch: sim{sim.shape} obs{obs.shape}")
    good = np.isfinite(sim) & np.isfinite(obs)
    return sim[good], obs[good]


def rmse(sim, obs):
    """Root mean squared error."""
    s, o = align_valid(sim, obs)
    return float(np.sqrt(np.mean((s - o) ** 2))) if s.size else np.nan


def mae(sim, obs):
    """Mean absolute error."""
    s, o = align_valid(sim, obs)
    return float(np.mean(np.abs(s - o))) if s.size else np.nan


def bias(sim, obs):
    """Mean bias (sim - obs)."""
    s, o = align_valid(sim, obs)
    return float(np.mean(s - o)) if s.size else np.nan


def rbias(sim, obs):
    """Relative bias in percent: ``mean(sim - obs) / mean(obs) * 100``."""
    s, o = align_valid(sim, obs)
    denom = np.mean(o)
    return float(np.mean(s - o) / denom * 100.0) if s.size and denom != 0 else np.nan


def nbias(sim, obs):
    """Normalized (symmetric) bias %: ``sum(sim - obs) / sum(sim + obs) * 100``.

    This is the form used in the CREST stats scripts (and the one whose loop
    version carried the ``== np.nan`` bug).
    """
    s, o = align_valid(sim, obs)
    denom = np.sum(s + o)
    return float(np.sum(s - o) / denom * 100.0) if s.size and denom != 0 else np.nan


def symmetric_bias(sim, obs):
    """Per-pair symmetric bias mean ``(sim - obs)/(sim + obs)`` ignoring 0/0 pairs.

    The variant used in the Arequipa pixel-stat notebooks.
    """
    s, o = align_valid(sim, obs)
    tot = s + o
    nz = tot != 0
    return float(np.mean((s[nz] - o[nz]) / tot[nz])) if np.any(nz) else np.nan


def nse(sim, obs):
    """Nash-Sutcliffe efficiency."""
    s, o = align_valid(sim, obs)
    denom = np.sum((o - np.mean(o)) ** 2)
    return float(1.0 - np.sum((s - o) ** 2) / denom) if s.size and denom != 0 else np.nan


def kge(sim, obs):
    """Kling-Gupta efficiency (2009)."""
    s, o = align_valid(sim, obs)
    if s.size < 2 or np.std(o) == 0 or np.mean(o) == 0:
        return np.nan
    r = np.corrcoef(s, o)[0, 1]
    alpha = np.std(s) / np.std(o)
    beta = np.mean(s) / np.mean(o)
    return float(1.0 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2))


def cc(sim, obs, method="pearson"):
    """Correlation coefficient -- ``method`` is ``'pearson'`` or ``'spearman'``."""
    s, o = align_valid(sim, obs)
    if s.size < 2:
        return np.nan
    if method == "spearman":
        from scipy.stats import spearmanr

        return float(spearmanr(s, o).correlation)
    return float(np.corrcoef(s, o)[0, 1])


def skill_scores(sim, obs, metrics=None, cc_method="pearson"):
    """Return a dict of skill scores in one call.

    Default metrics: ``cc rbias nbias rmse mae nse kge`` plus the sample size.
    """
    funcs = {
        "cc": lambda a, b: cc(a, b, method=cc_method),
        "rbias": rbias,
        "nbias": nbias,
        "rmse": rmse,
        "mae": mae,
        "nse": nse,
        "kge": kge,
    }
    if metrics is None:
        metrics = ["cc", "rbias", "nbias", "rmse", "mae", "nse", "kge"]
    s, o = align_valid(sim, obs)
    out = {m: funcs[m](sim, obs) for m in metrics}
    out["n"] = int(s.size)
    return out


# --------------------------------------------------------------------------- #
# Trend tests
# --------------------------------------------------------------------------- #
def linear_trend(x, y=None, alpha=0.05):
    """OLS linear trend with R^2, p-value and a CI on the slope.

    If *y* is None, *x* is treated as the series and a 0..n-1 index is the
    predictor (the common ``trend over time`` case).  Returns a dict ready to
    drop into a figure annotation.
    """
    from scipy import stats as ss

    if y is None:
        y = np.asarray(x, dtype="float64").ravel()
        x = np.arange(y.size, dtype="float64")
    x = np.asarray(x, dtype="float64").ravel()
    y = np.asarray(y, dtype="float64").ravel()
    good = np.isfinite(x) & np.isfinite(y)
    x, y = x[good], y[good]
    if x.size < 3:
        return {k: np.nan for k in ("slope", "intercept", "r2", "p_value",
                                    "std_err", "ci_low", "ci_high", "n")}
    res = ss.linregress(x, y)
    tcrit = ss.t.ppf(1 - alpha / 2, x.size - 2)
    half = tcrit * res.stderr
    return {
        "slope": float(res.slope),
        "intercept": float(res.intercept),
        "r2": float(res.rvalue ** 2),
        "p_value": float(res.pvalue),
        "std_err": float(res.stderr),
        "ci_low": float(res.slope - half),
        "ci_high": float(res.slope + half),
        "n": int(x.size),
    }


def mann_kendall(y, alpha=0.05):
    """Non-parametric Mann-Kendall trend test (wraps :mod:`pymannkendall`).

    Returns a dict with ``trend, p_value, tau, slope`` (Sen's slope).
    """
    import pymannkendall as mk

    y = np.asarray(y, dtype="float64").ravel()
    y = y[np.isfinite(y)]
    r = mk.original_test(y, alpha=alpha)
    return {
        "trend": r.trend,
        "p_value": float(r.p),
        "tau": float(r.Tau),
        "slope": float(r.slope),
        "significant": bool(r.h),
    }


def lowess_fit(x, y, frac=0.3):
    """LOWESS smooth of *y* vs *x*; returns ``(x_sorted, y_smooth, r2)``."""
    from statsmodels.nonparametric.smoothers_lowess import lowess

    x = np.asarray(x, dtype="float64").ravel()
    y = np.asarray(y, dtype="float64").ravel()
    good = np.isfinite(x) & np.isfinite(y)
    x, y = x[good], y[good]
    sm = lowess(y, x, frac=frac, return_sorted=True)
    xs, ys = sm[:, 0], sm[:, 1]
    # R^2 of the smoother evaluated at the data points
    y_hat = np.interp(x, xs, ys)
    ss_res = np.sum((y - y_hat) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot != 0 else np.nan
    return xs, ys, r2


# --------------------------------------------------------------------------- #
# Resampling
# --------------------------------------------------------------------------- #
def bootstrap_resample(X, n=None, rng=None):
    """Row-resample a 1-/2-D array (or DataFrame) with replacement.

    Used by the triple-collocation and significance scripts.  Returns the same
    type as the input (DataFrame in, DataFrame out).
    """
    rng = np.random.default_rng() if rng is None else rng
    is_df = hasattr(X, "iloc")
    arr = X.to_numpy() if is_df else np.asarray(X)
    size = arr.shape[0]
    n = size if n is None else int(n)
    idx = rng.integers(0, size, size=n)
    out = arr[idx]
    if is_df:
        return X.iloc[idx].reset_index(drop=True)
    return out
