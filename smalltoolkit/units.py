"""Unit conversions and nodata/NaN masking helpers.

These tiny operations were scattered as magic-number multiplies throughout the
scripts (``temp - 273.15``, ``q * 0.0283``, ``data[data < 0] = np.nan``,
``np.nan_to_num(x, nan=-9999)`` ...).  Naming them removes the guesswork.
"""

from __future__ import annotations

import numpy as np

from .constants import (
    CFS_TO_CMS,
    KELVIN_OFFSET,
    M3_TO_KM3,
    MM_TO_M,
    NODATA,
    SECONDS_PER_DAY,
)

__all__ = [
    "kelvin_to_celsius",
    "celsius_to_kelvin",
    "cfs_to_cms",
    "flux_to_depth",
    "mm_to_km3",
    "m3s_to_km3_per_period",
    "mask_invalid",
    "fill_nodata",
]


def kelvin_to_celsius(a):
    """Kelvin -> degrees Celsius (NaN preserved)."""
    return np.asarray(a, dtype="float64") - KELVIN_OFFSET


def celsius_to_kelvin(a):
    """Degrees Celsius -> Kelvin."""
    return np.asarray(a, dtype="float64") + KELVIN_OFFSET


def cfs_to_cms(q):
    """Cubic feet per second -> cubic meters per second (USGS discharge)."""
    return np.asarray(q, dtype="float64") * CFS_TO_CMS


def flux_to_depth(flux, seconds):
    """Convert a mass/area flux (e.g. mm/s, kg m^-2 s^-1) to a depth over *seconds*.

    ``mm/s * 3*3600`` (3-hourly), ``kg m^-2 s^-1 * 3600`` (hourly), etc. all
    collapse to this.  1 kg m^-2 == 1 mm of water, so the same call works for
    precip flux.
    """
    return np.asarray(flux, dtype="float64") * float(seconds)


def mm_to_km3(depth_mm, area_km2):
    """Basin-mean depth (mm) over an area (km^2) -> volume (km^3)."""
    return np.asarray(depth_mm, dtype="float64") * MM_TO_M * float(area_km2) * 1e-3


def m3s_to_km3_per_period(q_m3s, interval_seconds):
    """Flow rate (m^3/s) integrated over *interval_seconds* -> volume (km^3).

    Use ``interval_seconds=86400`` for a daily mean flow, ``900`` for 15-minute
    data, etc.
    """
    return np.asarray(q_m3s, dtype="float64") * float(interval_seconds) * M3_TO_KM3


def mask_invalid(arr, nodata=NODATA, negative_to_nan=False):
    """Return *arr* as float with *nodata* (and optionally negatives) set to NaN.

    Replaces the ``data[data == -9999] = np.nan`` / ``data[data < 0] = np.nan``
    idiom that appears in almost every script.
    """
    out = np.asarray(arr, dtype="float64").copy()
    if nodata is not None:
        out[out == nodata] = np.nan
    if negative_to_nan:
        out[out < 0] = np.nan
    return out


def fill_nodata(arr, nodata=NODATA):
    """Inverse of :func:`mask_invalid` -- replace NaN with *nodata* for writing."""
    return np.nan_to_num(np.asarray(arr, dtype="float64"), nan=float(nodata))
