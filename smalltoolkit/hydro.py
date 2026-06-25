"""Streamflow analysis: baseflow separation, BFI, low-flow days, recession.

The Lyne-Hollick separation was already cleanly factored in ``baseflow_Sep.py``;
it is lifted here with NaN guards.  The low-flow-day counting, seasonal
aggregation and falling-limb / recession detection were spread across the P8 and
fallingLimbSlope / P6_flowAnalysis scripts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "lh_baseflow",
    "bfi",
    "low_flow_days",
    "assign_season",
    "seasonal_aggregate",
    "falling_limbs",
    "peak_recessions",
]


# --------------------------------------------------------------------------- #
# Baseflow separation (Lyne-Hollick recursive digital filter)
# --------------------------------------------------------------------------- #
def _lh_single_pass(q, beta, reverse=False):
    n = q.size
    bf = q.copy()
    qf = np.zeros(n)
    idx = range(n - 1, -1, -1) if reverse else range(n)
    prev = None
    for i in idx:
        if prev is None:
            prev = i
            continue
        qf_i = beta * qf[prev] + (1.0 + beta) / 2.0 * (q[i] - q[prev])
        if qf_i > 0:
            bf[i] = q[i] - qf_i
        else:
            bf[i] = q[i]
        bf[i] = min(bf[i], q[i])
        qf[i] = qf_i
        prev = i
    return bf


def lh_baseflow(q, beta=0.925, passes=3):
    """Lyne-Hollick baseflow separation (Nathan & McMahon).

    *passes* alternate forward/backward/forward (the common 3-pass scheme).
    NaNs are linearly interpolated before filtering and restored afterwards.
    Returns the baseflow array (same length as *q*).
    """
    q = np.asarray(q, dtype="float64")
    nan_mask = ~np.isfinite(q)
    if nan_mask.all():
        return q.copy()
    work = q.copy()
    if nan_mask.any():
        good = ~nan_mask
        work[nan_mask] = np.interp(np.flatnonzero(nan_mask),
                                   np.flatnonzero(good), work[good])
    bf = work
    for p in range(passes):
        bf = _lh_single_pass(bf, beta, reverse=(p % 2 == 1))
    bf = np.minimum(bf, work)
    bf = np.maximum(bf, 0.0)
    bf[nan_mask] = np.nan
    return bf


def bfi(q, beta=0.925, passes=3):
    """Baseflow index = total baseflow volume / total streamflow volume."""
    q = np.asarray(q, dtype="float64")
    base = lh_baseflow(q, beta=beta, passes=passes)
    good = np.isfinite(q) & np.isfinite(base)
    denom = np.sum(q[good])
    return float(np.sum(base[good]) / denom) if denom > 0 else np.nan


# --------------------------------------------------------------------------- #
# Low-flow days / seasonal aggregation
# --------------------------------------------------------------------------- #
def low_flow_days(series, threshold, freq="ME", normalize=False):
    """Count timesteps below *threshold* per period (default monthly).

    With ``normalize=True`` the series is divided by its max first, so
    *threshold* is a fraction of peak (the "contraction days" definition).
    """
    s = series.copy().astype("float64")
    if normalize:
        s = s / s.max()
    below = (s < threshold).astype(int)
    return below.resample(freq).sum()


_SEASONS = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
            6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}


def assign_season(month):
    """Map a month number (1-12) to a meteorological season string."""
    return _SEASONS[int(month)]


def seasonal_aggregate(series, how="sum"):
    """Aggregate a datetime-indexed series by (year, season) -> DataFrame.

    DJF is assigned to the year of Jan/Feb (December rolls forward).
    """
    s = series.copy()
    idx = pd.DatetimeIndex(s.index)
    season = idx.month.map(_SEASONS)
    year = idx.year.where(idx.month != 12, idx.year + 1)
    df = pd.DataFrame({"value": s.values, "season": season, "year": year})
    return getattr(df.groupby(["year", "season"])["value"], how)().unstack("season")


# --------------------------------------------------------------------------- #
# Recession / falling limb
# --------------------------------------------------------------------------- #
def falling_limbs(series, slope_threshold=-0.4, min_len=2):
    """Find falling-limb segments and their linear slopes.

    A falling limb is a run of consecutive steps whose first difference is below
    *slope_threshold*.  Returns a list of dicts ``{start, end, length, slope}``
    where *slope* is the OLS slope over the segment.
    """
    y = np.asarray(series, dtype="float64")
    diff = np.diff(y)
    falling = diff < slope_threshold
    limbs = []
    i = 0
    n = falling.size
    while i < n:
        if falling[i]:
            j = i
            while j < n and falling[j]:
                j += 1
            seg = slice(i, j + 1)  # include the endpoint value
            length = j - i + 1
            if length >= min_len:
                xs = np.arange(length, dtype="float64")
                ys = y[seg]
                slope = float(np.polyfit(xs, ys, 1)[0])
                limbs.append({"start": i, "end": j, "length": length, "slope": slope})
            i = j
        else:
            i += 1
    return limbs


def peak_recessions(series, prominence=None, drop_threshold=0.0, dt_hours=1.0):
    """Detect peaks then measure the recession (falling limb) after each.

    Wraps :func:`scipy.signal.find_peaks`.  Returns a list of dicts with the peak
    index, the recession length in steps and in hours, and the total drop.
    """
    from scipy.signal import find_peaks

    y = np.asarray(series, dtype="float64")
    peaks, _ = find_peaks(y, prominence=prominence)
    out = []
    for p in peaks:
        i = p
        while i + 1 < y.size and y[i + 1] <= y[i] - drop_threshold:
            i += 1
        steps = i - p
        out.append({
            "peak_index": int(p),
            "recession_steps": int(steps),
            "recession_hours": float(steps * dt_hours),
            "drop": float(y[p] - y[i]),
        })
    return out
