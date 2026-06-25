"""Triple collocation (TC) error and correlation estimation.

The covariance-based TC algorithm (plus a bootstrap wrapper and a log
pre-processing step) was copy-pasted across five ``.py`` scripts, three
notebooks and three R scripts, each with the same latent bugs (out-of-range
``cc[3]`` index, ``np.zero`` typo) and only the grid dimensions differing.  This
is the single canonical version.

Given three collocated estimates X, Y, Z of the same geophysical variable, TC
returns each product's random-error standard deviation (RMSE against the unknown
truth) and its correlation with the truth -- without needing a reference.
"""

from __future__ import annotations

import numpy as np

__all__ = ["log_preprocess", "triple_collocation", "tc_grid"]


def log_preprocess(data, threshold=0.001, clip_min=None):
    """Drop sub-*threshold* values then log-transform (for precipitation TC).

    *data* is an (n, 3) array or DataFrame.  Rows where any column is below
    *threshold* are removed before taking ``log``.  Returns the same type.
    """
    is_df = hasattr(data, "iloc")
    arr = data.to_numpy(dtype="float64") if is_df else np.asarray(data, dtype="float64")
    keep = np.all(arr >= threshold, axis=1)
    arr = arr[keep]
    if clip_min is not None:
        arr = np.clip(arr, clip_min, None)
    out = np.log(arr)
    if is_df:
        import pandas as pd

        return pd.DataFrame(out, columns=list(data.columns))
    return out


def triple_collocation(X, n_boot=None, rng=None):
    """Estimate per-product error std and truth-correlation for 3 datasets.

    Parameters
    ----------
    X : array-like, shape (n, 3) or (3, n), or DataFrame with 3 columns
        Collocated samples of the three products.
    n_boot : int, optional
        If given, bootstrap-resample *n_boot* times and return the mean estimate.

    Returns
    -------
    dict
        ``{'rmse': (3,), 'corr': (3,)}`` -- random-error std and correlation with
        truth for products [0, 1, 2].
    """
    data = _as_3col(X)
    if n_boot:
        rng = np.random.default_rng() if rng is None else rng
        rmses, corrs = [], []
        n = data.shape[0]
        for _ in range(int(n_boot)):
            idx = rng.integers(0, n, size=n)
            r = _tc_once(data[idx])
            rmses.append(r["rmse"])
            corrs.append(r["corr"])
        return {"rmse": np.nanmean(rmses, axis=0), "corr": np.nanmean(corrs, axis=0)}
    return _tc_once(data)


def _tc_once(data):
    # data: (n, 3); drop incomplete rows
    good = np.all(np.isfinite(data), axis=0) if data.shape[0] == 3 else np.all(
        np.isfinite(data), axis=1
    )
    d = data[good] if data.ndim == 2 and data.shape[1] == 3 else data
    if d.shape[0] < 3:
        return {"rmse": np.full(3, np.nan), "corr": np.full(3, np.nan)}
    c = np.cov(d, rowvar=False)  # 3x3 covariance
    # error variances (set tiny/zero cross-covariances aside -> NaN)
    with np.errstate(divide="ignore", invalid="ignore"):
        var_e = np.array([
            c[0, 0] - c[0, 1] * c[0, 2] / c[1, 2],
            c[1, 1] - c[0, 1] * c[1, 2] / c[0, 2],
            c[2, 2] - c[0, 2] * c[1, 2] / c[0, 1],
        ])
        rho2 = np.array([
            c[0, 1] * c[0, 2] / (c[0, 0] * c[1, 2]),
            c[0, 1] * c[1, 2] / (c[1, 1] * c[0, 2]),
            c[0, 2] * c[1, 2] / (c[2, 2] * c[0, 1]),
        ])
    rmse = np.sqrt(np.where(var_e > 0, var_e, np.nan))
    corr = np.sqrt(np.clip(rho2, 0.0, 1.0))
    return {"rmse": rmse, "corr": corr}


def tc_grid(stack, n_boot=None, min_obs=10):
    """Apply triple collocation per pixel over a ``(3, T, rows, cols)`` stack.

    Returns ``(rmse, corr)`` each shaped ``(3, rows, cols)``.  Pixels with fewer
    than *min_obs* finite timesteps (in all three products) are NaN.  Runs
    serially -- for very large grids wrap in your own multiprocessing.
    """
    stack = np.asarray(stack, dtype="float64")
    if stack.ndim != 4 or stack.shape[0] != 3:
        raise ValueError("stack must have shape (3, T, rows, cols)")
    _, T, rows, cols = stack.shape
    rmse = np.full((3, rows, cols), np.nan)
    corr = np.full((3, rows, cols), np.nan)
    for i in range(rows):
        for j in range(cols):
            samples = stack[:, :, i, j].T  # (T, 3)
            good = np.all(np.isfinite(samples), axis=1)
            if good.sum() < min_obs:
                continue
            r = triple_collocation(samples[good], n_boot=n_boot)
            rmse[:, i, j] = r["rmse"]
            corr[:, i, j] = r["corr"]
    return rmse, corr


def _as_3col(X):
    if hasattr(X, "to_numpy"):
        arr = X.to_numpy(dtype="float64")
    else:
        arr = np.asarray(X, dtype="float64")
    if arr.ndim != 2:
        raise ValueError("expected a 2-D array/DataFrame")
    if arr.shape[1] == 3:
        return arr
    if arr.shape[0] == 3:
        return arr.T
    raise ValueError(f"need exactly 3 products; got shape {arr.shape}")
