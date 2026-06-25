"""NetCDF reading, CF-time decoding, de-accumulation, and NetCDF->GeoTIFF.

The conversion scripts (GLDAS / NLDAS / IMERG / Daymet / WRF / NoahMP) all began
by opening a NetCDF, pulling lat/lon and one variable, and (for land-model
output) differencing successive accumulated fields.  netCDF4 is imported lazily
so the rest of smalltoolkit works without it.
"""

from __future__ import annotations

import numpy as np

from .constants import NODATA

__all__ = [
    "read_nc_var",
    "nc_latlon",
    "decode_nc_time",
    "deaccumulate",
    "nc_to_geotiff",
]


def read_nc_var(path, var, time_index=None, nodata_to_nan=True, squeeze=True):
    """Read a variable from a NetCDF file as a numpy array.

    *var* names differ by dataset (``Tair_f_inst``, ``precipitationCal``,
    ``RAINRATE`` ...) so it is always explicit.  ``time_index`` selects a single
    step along the first axis.
    """
    from netCDF4 import Dataset

    with Dataset(path) as ds:
        data = ds.variables[var][:]
    data = np.ma.filled(data, np.nan).astype("float64")
    if time_index is not None:
        data = data[time_index]
    if squeeze:
        data = np.squeeze(data)
    if nodata_to_nan:
        data[data <= NODATA] = np.nan
    return data


def nc_latlon(path, lat_name=None, lon_name=None):
    """Return ``(lon, lat)`` 1-D arrays, auto-detecting common coordinate names.

    Handles ``lat/lon``, ``latitude/longitude`` and WRF's ``XLAT/XLONG``.
    """
    from netCDF4 import Dataset

    lat_candidates = [lat_name] if lat_name else ["lat", "latitude", "XLAT", "y"]
    lon_candidates = [lon_name] if lon_name else ["lon", "longitude", "XLONG", "x"]
    with Dataset(path) as ds:
        lat = _first_var(ds, lat_candidates)
        lon = _first_var(ds, lon_candidates)
    lat = np.asarray(lat)
    lon = np.asarray(lon)
    if lat.ndim == 2:
        lat = lat[:, 0]
    if lon.ndim == 2:
        lon = lon[0, :]
    return lon, lat


def decode_nc_time(path, time_name="time"):
    """Decode a CF "<units> since <date>" time axis to a pandas DatetimeIndex."""
    import pandas as pd
    from netCDF4 import Dataset, num2date

    with Dataset(path) as ds:
        tvar = ds.variables[time_name]
        units = tvar.units
        calendar = getattr(tvar, "calendar", "standard")
        values = tvar[:]
    dates = num2date(values, units=units, calendar=calendar,
                     only_use_cftime_datetimes=False, only_use_python_datetimes=True)
    return pd.DatetimeIndex([np.datetime64(d) for d in dates])


def deaccumulate(curr, prev, clamp_min=0.0):
    """Incremental field from successive run-accumulated fields (curr - prev).

    NoahMP/WRF write *accumulated* runoff/precip; the per-step value is the
    difference, clamped at *clamp_min* to absorb model resets.  Replaces the
    near-identical blocks in ``NoahMP_inputProc`` / ``NoahOut_proc`` / ``NoahMP_outputProc``.
    """
    out = np.asarray(curr, dtype="float64") - np.asarray(prev, dtype="float64")
    if clamp_min is not None:
        out = np.where(out < clamp_min, clamp_min, out)
    return out


def nc_to_geotiff(path, var, out, *, time_index=0, scale=1.0, offset=0.0,
                  lat_name=None, lon_name=None, nodata=NODATA, flip=None):
    """One-shot NetCDF variable -> GeoTIFF (read var + lat/lon, scale, write).

    The whole body of the GLDAS/IMERG/Daymet conversion scripts collapses to a
    ``daterange`` loop around this call.
    """
    from . import raster

    data = read_nc_var(path, var, time_index=time_index) * scale + offset
    lon, lat = nc_latlon(path, lat_name=lat_name, lon_name=lon_name)
    return raster.array_to_geotiff(out, data, lon=lon, lat=lat,
                                   nodata=nodata, flip=flip)


def _first_var(ds, names):
    for n in names:
        if n and n in ds.variables:
            return ds.variables[n][:]
    raise KeyError(f"none of {names} found in NetCDF; have {list(ds.variables)}")
