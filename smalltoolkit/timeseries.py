"""Date-range file iteration, filename<->date parsing, and series alignment.

The single most pervasive control structure in the corpus is "make a date range,
``strftime`` it into a filename template, open the file".  Close behind is the
"which timesteps are missing?" set-difference (three near-identical
``missing_*`` scripts) and the "align two time series and drop NaNs" block.
"""

from __future__ import annotations

import datetime as _dt
import glob as _glob
import os
import re
from typing import Iterable

import numpy as np
import pandas as pd

__all__ = [
    "daterange",
    "fname_for_date",
    "date_from_filename",
    "iter_files",
    "collect_existing_timestamps",
    "find_missing",
    "read_timeseries_csv",
    "align_series",
    "normalize_by_max",
    "resample_series",
]


def daterange(start, end, freq="1D", inclusive="both"):
    """Thin wrapper over :func:`pandas.date_range` with a stable signature.

    Normalizes the deprecated ``closed=`` keyword to ``inclusive=`` so callers
    don't have to care about the pandas version.
    """
    return pd.date_range(start=start, end=end, freq=freq, inclusive=inclusive)


def fname_for_date(t, template, directory=None):
    """``t.strftime(template)`` (optionally joined to *directory*).

    *template* is a strftime pattern, e.g. ``'mrms_corr_%Y%m%d%H.tif'`` or
    ``'q.%Y%m%d_%H00.crest.tif'``.
    """
    name = pd.Timestamp(t).strftime(template)
    return os.path.join(directory, name) if directory else name


def date_from_filename(name, fmt=None, pattern=None):
    """Extract a timestamp from a filename.

    Provide *fmt* (a strftime pattern with a regex-extractable date) **or**
    *pattern* (a regex whose first group is fed to ``pd.to_datetime``).  This
    replaces the brittle ``f[38:51]`` / ``fName[:-27]`` string slicing.
    """
    base = os.path.basename(name)
    if pattern is not None:
        m = re.search(pattern, base)
        if not m:
            raise ValueError(f"pattern {pattern!r} did not match {base!r}")
        return pd.to_datetime(m.group(1))
    if fmt is not None:
        # Build a regex from the strftime tokens to locate the date substring.
        token_re = _strftime_to_regex(fmt)
        m = re.search(token_re, base)
        if not m:
            raise ValueError(f"could not find a date matching {fmt!r} in {base!r}")
        return pd.to_datetime(_dt.datetime.strptime(m.group(0), fmt))
    raise ValueError("provide either `fmt` or `pattern`")


def iter_files(start, end, template, directory=None, freq="1D", skip_missing=True):
    """Yield ``(timestamp, path)`` over a date range, optionally skipping absent files.

    Replaces the ~20 hand-written ``for t in pd.date_range(...): f = dir + t.strftime(...)``
    loops.
    """
    for t in daterange(start, end, freq=freq):
        path = fname_for_date(t, template, directory)
        if skip_missing and not os.path.exists(path):
            continue
        yield t, path


def collect_existing_timestamps(directory, template, freq_hint=None):
    """Return the set of timestamps for files in *directory* matching *template*.

    *template* is a strftime pattern.  Files are matched by converting the
    pattern to a glob and parsing each name back to a timestamp.
    """
    glob_pat = _strftime_to_glob(template)
    found = set()
    for path in _glob.glob(os.path.join(directory, glob_pat)):
        try:
            found.add(date_from_filename(path, fmt=template))
        except ValueError:
            continue
    return found


def find_missing(start, end, template, directory, freq="1D"):
    """Return the sorted list of timestamps in the range whose file is missing.

    Consolidates ``missing_mrms.py`` / ``missing_nldas.py`` / ``missing_mrms_copy.py``.
    """
    expected = set(daterange(start, end, freq=freq))
    existing = collect_existing_timestamps(directory, template)
    return sorted(expected - existing)


# --------------------------------------------------------------------------- #
# Series loading / alignment
# --------------------------------------------------------------------------- #
def read_timeseries_csv(path, datetime_col=0, value_cols=None, fmt=None, **kwargs):
    """Read a CSV with a datetime index (parses *datetime_col* as the index)."""
    df = pd.read_csv(path, **kwargs)
    col = df.columns[datetime_col] if isinstance(datetime_col, int) else datetime_col
    df[col] = pd.to_datetime(df[col], format=fmt)
    df = df.set_index(col)
    if value_cols is not None:
        df = df[value_cols]
    return df


def align_series(a, b, how="inner", tolerance=None):
    """Align two datetime-indexed Series/DataFrames and drop unmatched rows.

    ``how='inner'`` keeps the timestamp intersection; ``how='nearest'`` uses
    :func:`pandas.merge_asof` within *tolerance* (e.g. ``'30min'``).  Returns a
    two-column DataFrame ``['a', 'b']`` with NaN rows dropped.
    """
    sa = a.iloc[:, 0] if hasattr(a, "columns") else a
    sb = b.iloc[:, 0] if hasattr(b, "columns") else b
    sa = sa.rename("a")
    sb = sb.rename("b")
    if how == "nearest":
        left = sa.sort_index().reset_index()
        right = sb.sort_index().reset_index()
        tol = pd.Timedelta(tolerance) if tolerance else None
        merged = pd.merge_asof(
            left, right,
            left_on=left.columns[0], right_on=right.columns[0],
            direction="nearest", tolerance=tol,
        ).set_index(left.columns[0])[["a", "b"]]
        return merged.dropna()
    df = pd.concat([sa, sb], axis=1, join=("inner" if how == "inner" else "outer"))
    return df.dropna()


def normalize_by_max(values):
    """Divide by the (nan-ignoring) maximum -- 0..1 normalization."""
    arr = np.asarray(values, dtype="float64")
    mx = np.nanmax(arr)
    return arr / mx if mx not in (0, np.nan) else arr


def resample_series(df, freq="ME", how="sum"):
    """Resample a datetime-indexed Series/DataFrame (``how`` in sum/mean/min/max)."""
    res = df.resample(freq)
    return getattr(res, how)()


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
_STRFTIME_TOKENS = {
    "%Y": r"\d{4}", "%m": r"\d{2}", "%d": r"\d{2}",
    "%H": r"\d{2}", "%M": r"\d{2}", "%S": r"\d{2}", "%j": r"\d{3}",
}


def _strftime_to_regex(fmt):
    out = re.escape(fmt)
    for tok, rx in _STRFTIME_TOKENS.items():
        out = out.replace(re.escape(tok), rx)
    return out


def _strftime_to_glob(fmt):
    out = fmt
    for tok in _STRFTIME_TOKENS:
        out = out.replace(tok, "*")
    # collapse runs of ** into single *
    return re.sub(r"\*+", "*", out)
