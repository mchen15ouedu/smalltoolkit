"""Drought / extreme-spell indices: SPI, climatology, area fraction, durations.

Distilled from the NLDAS / GFDL / IDS SPI pipelines and the NLDAS heatwave
scripts (which shared an identical ``assign_score`` consecutive-day counter).
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "monthly_climatology",
    "compute_spi",
    "rolling_sum",
    "spi_drought_fraction",
    "percentile_threshold_days",
    "consecutive_run_length",
    "count_spells",
    "spell_duration_grid",
]


def monthly_climatology(files, dates):
    """Per-calendar-month mean and std rasters from a dated file series.

    Returns ``{month: {'mean': arr, 'std': arr}}`` for months 1..12 present in
    *dates*.  The base for z-score SPI / temperature anomalies.
    """
    from . import raster

    import pandas as pd

    dates = pd.DatetimeIndex(dates)
    out = {}
    for m in range(1, 13):
        sel = [f for f, d in zip(files, dates) if d.month == m]
        if not sel:
            continue
        stack = np.stack([raster.read_band(f) for f in sel], axis=0)
        out[m] = {"mean": np.nanmean(stack, axis=0), "std": np.nanstd(stack, axis=0)}
    return out


def compute_spi(value, mean, std, method="zscore"):
    """Standardized Precipitation Index.

    ``method='zscore'`` returns ``(value - mean) / std`` (the simple normal
    approximation used in the NLDAS pipeline).  ``method='gamma'`` fits a gamma
    distribution per the GFDL notebook (``alpha=(mean/std)**2, beta=std**2/mean``)
    and maps through its CDF to a standard-normal quantile.
    """
    value = np.asarray(value, dtype="float64")
    mean = np.asarray(mean, dtype="float64")
    std = np.asarray(std, dtype="float64")
    if method == "zscore":
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(std > 0, (value - mean) / std, np.nan)
    if method == "gamma":
        from scipy.stats import gamma, norm

        with np.errstate(divide="ignore", invalid="ignore"):
            alpha = (mean / std) ** 2
            beta = std ** 2 / mean
        cdf = gamma.cdf(value, a=alpha, scale=beta)
        return norm.ppf(np.clip(cdf, 1e-6, 1 - 1e-6))
    raise ValueError("method must be 'zscore' or 'gamma'")


def rolling_sum(stack, window=3, axis=0):
    """Rolling sum over *window* steps along *axis* (e.g. 3-month accumulation).

    *stack* is a numpy array of shape ``(T, ...)``.  Output has the same T; the
    first ``window-1`` entries are NaN.
    """
    stack = np.asarray(stack, dtype="float64")
    out = np.full_like(stack, np.nan)
    for t in range(window - 1, stack.shape[axis]):
        sl = [slice(None)] * stack.ndim
        sl[axis] = slice(t - window + 1, t + 1)
        out_idx = [slice(None)] * stack.ndim
        out_idx[axis] = t
        out[tuple(out_idx)] = np.nansum(stack[tuple(sl)], axis=axis)
    return out


def spi_drought_fraction(spi_raster, shp, threshold=-1.5, band=1):
    """Fraction of each polygon's pixels with SPI below *threshold* (drought area).

    The ``spicount`` zonal add-stat -- per feature, the share of valid pixels in
    drought (e.g. SPI < -1.5 == "D2 or worse").  Returns a 1-D array per feature.
    """
    from . import raster

    gdf = shp if hasattr(shp, "geometry") else _read(shp)
    fractions = []
    for geom in gdf.geometry:
        arr, _ = raster.mask_by_shape(spi_raster, [geom], crop=True)
        valid = np.isfinite(arr)
        n = valid.sum()
        if n == 0:
            fractions.append(np.nan)
        else:
            fractions.append(float(np.sum(arr[valid] < threshold) / n))
    return np.array(fractions)


def percentile_threshold_days(stack, q=90, comparison="greater", axis=0):
    """Count timesteps beyond the *q*-th percentile per pixel (heat/wet days).

    *comparison* is ``'greater'`` (>= percentile, heatwave/wet) or ``'less'``
    (<= percentile, coldwave/dry).  Returns a count grid.
    """
    stack = np.asarray(stack, dtype="float64")
    thr = np.nanpercentile(stack, q, axis=axis)
    if comparison == "greater":
        exceed = stack >= thr
    elif comparison == "less":
        exceed = stack <= thr
    else:
        raise ValueError("comparison must be 'greater' or 'less'")
    return np.nansum(exceed, axis=axis)


def consecutive_run_length(mask):
    """Longest run of consecutive True values in a 1-D boolean array."""
    mask = np.asarray(mask, dtype=bool).ravel()
    if not mask.any():
        return 0
    best = run = 0
    for v in mask:
        run = run + 1 if v else 0
        best = max(best, run)
    return best


def count_spells(mask, min_run=5):
    """Number of runs of consecutive True values at least *min_run* long.

    The ``assign_score`` heatwave-spell counter (scored when a spell reaches
    >= 5 days), generalized.
    """
    mask = np.asarray(mask, dtype=bool).ravel()
    spells = run = 0
    for v in mask:
        if v:
            run += 1
        else:
            if run >= min_run:
                spells += 1
            run = 0
    if run >= min_run:
        spells += 1
    return spells


def spell_duration_grid(exceedance_stack, min_run=5, axis=0, reducer="longest"):
    """Per-pixel spell metric over a boolean exceedance stack ``(T, rows, cols)``.

    *reducer* is ``'longest'`` (longest consecutive run) or ``'count'`` (number
    of spells >= *min_run*).
    """
    arr = np.asarray(exceedance_stack)
    arr = np.moveaxis(arr, axis, 0)
    T = arr.shape[0]
    rest = arr.reshape(T, -1)
    fn = consecutive_run_length if reducer == "longest" else (
        lambda m: count_spells(m, min_run=min_run)
    )
    out = np.array([fn(rest[:, k]) for k in range(rest.shape[1])])
    return out.reshape(arr.shape[1:])


def _read(path):
    import geopandas as gpd

    return gpd.read_file(path)
