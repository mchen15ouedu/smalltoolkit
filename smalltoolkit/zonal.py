"""Polygon zonal statistics and the flow-length / wet-dry reach logic.

Two flavors of zonal stats recurred: the :mod:`rasterstats` ``zonal_stats``
wrapper (~10 notebooks) and a ``rasterio.mask`` + reduce flavor.  The DOE
drought project additionally copy-pasted a ``calculate_zonal_stats`` 7 times
that thresholds the per-reach value into a flowing/not-flowing 0/1 mask and
multiplies by reach length.
"""

from __future__ import annotations

import glob as _glob

import numpy as np
import pandas as pd

__all__ = [
    "zonal_stats_df",
    "zonal_timeseries",
    "zonal_binary_mask",
    "flow_length",
]


def _read_vector(shp):
    import geopandas as gpd

    return shp if hasattr(shp, "geometry") else gpd.read_file(shp)


def zonal_stats_df(shp, raster, stats="mean", band=1, nodata=None,
                   all_touched=False, id_field=None):
    """Per-feature zonal statistics as a DataFrame (one row per polygon).

    *stats* is a string or list accepted by :func:`rasterstats.zonal_stats`
    (``'mean' 'max' 'sum' 'std' 'min' 'count' ...``).  If *id_field* is given,
    the DataFrame is indexed by that attribute.
    """
    from rasterstats import zonal_stats

    gdf = _read_vector(shp)
    if isinstance(stats, str):
        stats = stats.split()
    results = zonal_stats(gdf, raster, stats=stats, band=band,
                          nodata=nodata, all_touched=all_touched, geojson_out=False)
    out = pd.DataFrame(results)
    if id_field is not None and id_field in gdf.columns:
        out.index = gdf[id_field].values
        out.index.name = id_field
    return out


def zonal_timeseries(shp, rasters, stat="mean", dates=None, band=1,
                     nodata=None, id_field=None):
    """Zonal *stat* of each raster in a series -> DataFrame ``[time x feature]``.

    *rasters* may be a glob string or a list of paths.  *dates* (optional) sets
    the row index; otherwise the file order is used.  Missing/unreadable rasters
    yield a NaN row rather than aborting (the try/except several scripts wrapped
    by hand).
    """
    from rasterstats import zonal_stats

    gdf = _read_vector(shp)
    paths = sorted(_glob.glob(rasters)) if isinstance(rasters, str) else list(rasters)
    cols = gdf[id_field].values if (id_field and id_field in gdf.columns) else range(len(gdf))

    rows = []
    for p in paths:
        try:
            res = zonal_stats(gdf, p, stats=[stat], band=band, nodata=nodata)
            rows.append([r[stat] for r in res])
        except Exception:
            rows.append([np.nan] * len(gdf))
    idx = pd.Index(dates, name="time") if dates is not None else pd.RangeIndex(len(paths))
    return pd.DataFrame(rows, index=idx, columns=cols)


def zonal_binary_mask(shp, raster, threshold, stat="max", band=1, nodata=None):
    """Return a 0/1 array (one entry per feature): 1 where zonal *stat* >= *threshold*.

    The "is this reach flowing?" mask copy-pasted across the DOE scripts (the
    threshold and stat varied; everything else was identical).
    """
    from rasterstats import zonal_stats

    gdf = _read_vector(shp)
    res = zonal_stats(gdf, raster, stats=[stat], band=band, nodata=nodata)
    vals = np.array([(r[stat] if r[stat] is not None else np.nan) for r in res],
                    dtype="float64")
    return (vals >= threshold).astype(int)


def flow_length(shp, raster, threshold, stat="max", length_field=None,
                band=1, nodata=None):
    """Total length of reaches whose zonal *stat* >= *threshold* (flowing length).

    If *length_field* names an attribute it is used as the per-reach length;
    otherwise the projected geometry length is used (reproject the shapefile to a
    metric CRS first for meaningful units).  Returns the scalar sum.
    """
    gdf = _read_vector(shp)
    mask = zonal_binary_mask(gdf, raster, threshold, stat=stat, band=band, nodata=nodata)
    if length_field is not None and length_field in gdf.columns:
        lengths = gdf[length_field].to_numpy(dtype="float64")
    else:
        lengths = gdf.geometry.length.to_numpy(dtype="float64")
    return float(np.nansum(mask * lengths))
