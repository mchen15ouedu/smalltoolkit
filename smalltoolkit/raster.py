"""Raster (GeoTIFF) I/O and grid operations -- the rasterio-based core.

This module replaces the most-duplicated code in the whole collection: the
``array2raster`` / ``array2raster2`` / ``write_geotif`` family (copy-pasted ~20
times with subtly different array orientation, band indexing, nodata and
compression) and the parallel read / clip / reproject / resample / stack idioms.

Everything standardizes on **rasterio** (GDAL is not importable as ``osgeo`` in
the target environments).  All heavy imports are done lazily inside the functions
so ``import smalltoolkit.raster`` works even without rasterio installed.
"""

from __future__ import annotations

import glob as _glob
from typing import Iterable, Sequence

import numpy as np

from .constants import DEFAULT_CRS, NODATA

__all__ = [
    "read_band",
    "read_raster",
    "get_extent",
    "transform_from_lonlat",
    "array_to_geotiff",
    "write_like",
    "clip_raster",
    "mask_by_shape",
    "reproject_raster",
    "resample_to_grid",
    "align_raster",
    "accumulate_rasters",
    "temporal_stats",
    "sample_at_points",
]


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #
def read_band(path, band=1, nodata_to_nan=True, dtype="float64"):
    """Open a raster and return one band as a numpy array.

    Replaces ``gdal.Open(f).GetRasterBand(1).ReadAsArray()`` and the equivalent
    ``with rasterio.open(f) as src: src.read(1)`` scattered everywhere.

    Parameters
    ----------
    nodata_to_nan : bool
        If True, the dataset nodata value is converted to NaN (array is cast to
        float).  Negatives are *not* touched -- use ``units.mask_invalid`` for
        the ``data[data < 0] = nan`` behaviour.
    """
    import rasterio

    with rasterio.open(path) as src:
        arr = src.read(band).astype(dtype)
        nod = src.nodata
    if nodata_to_nan and nod is not None:
        arr[arr == nod] = np.nan
    return arr


def read_raster(path, band=1):
    """Return ``(array, profile)`` -- the band data plus rasterio's metadata dict."""
    import rasterio

    with rasterio.open(path) as src:
        arr = src.read(band)
        profile = src.profile.copy()
    return arr, profile


def get_extent(path_or_src):
    """Return ``(xmin, ymin, xmax, ymax)`` for a raster path or open dataset.

    Consolidates the ``minx = gt[0]; maxx = minx + gt[1]*RasterXSize ...`` math
    that was inlined in many scripts.
    """
    import rasterio

    if hasattr(path_or_src, "bounds"):
        b = path_or_src.bounds
    else:
        with rasterio.open(path_or_src) as src:
            b = src.bounds
    return (b.left, b.bottom, b.right, b.top)


# --------------------------------------------------------------------------- #
# Writing -- the unified array_to_geotiff
# --------------------------------------------------------------------------- #
def transform_from_lonlat(lon, lat):
    """Build a north-up affine transform from 1-D (or 2-D) lon/lat coordinates.

    The coordinates are treated as pixel *centers*; the returned transform has a
    negative y-resolution (row 0 == north).  Returns ``(transform, flip_ud)``
    where *flip_ud* is True when the input latitudes are ascending (south->north)
    and the data array therefore needs ``np.flipud`` to become north-up.
    """
    from rasterio.transform import from_origin

    lon = np.asarray(lon, dtype="float64")
    lat = np.asarray(lat, dtype="float64")
    if lon.ndim == 2:
        lon = lon[0, :]
    if lat.ndim == 2:
        lat = lat[:, 0]

    nx, ny = lon.size, lat.size
    xres = (lon.max() - lon.min()) / (nx - 1) if nx > 1 else 1.0
    yres = (lat.max() - lat.min()) / (ny - 1) if ny > 1 else 1.0
    # top-left *corner* = center of NW pixel shifted half a cell out
    west = lon.min() - xres / 2.0
    north = lat.max() + yres / 2.0
    transform = from_origin(west, north, xres, yres)
    flip_ud = bool(lat[0] < lat[-1]) if ny > 1 else False
    return transform, flip_ud


def array_to_geotiff(
    path,
    array,
    *,
    lon=None,
    lat=None,
    transform=None,
    crs=DEFAULT_CRS,
    nodata=NODATA,
    flip=None,
    compress="deflate",
    dtype=None,
):
    """Write a 2-D (or 3-D ``band, row, col``) array to a GeoTIFF.

    Georeferencing comes from **either** ``transform`` (+ ``crs``) **or** the
    ``lon``/``lat`` coordinate arrays (from which a north-up transform is
    derived).  This single function replaces ~20 copies of ``array2raster``.

    Parameters
    ----------
    flip : {None, 'ud', 'rot90', 'transpose'}
        Orientation fix applied before writing.  The different source datasets
        needed different fixes: GLDAS/Daymet/WRF used ``np.flipud`` (``'ud'``),
        one IMERG reader used ``np.rot90``, another ``np.transpose``.  When
        ``lon``/``lat`` are given and ``flip is None``, the up/down flip is
        applied automatically iff the latitudes are ascending.
    nodata : float or None
        NaNs in *array* are replaced with this before writing.
    """
    import rasterio

    arr = np.asarray(array)
    auto_flip_ud = False
    if transform is None:
        if lon is None or lat is None:
            raise ValueError("Provide either `transform` or both `lon` and `lat`.")
        transform, auto_flip_ud = transform_from_lonlat(lon, lat)

    # orientation
    if flip == "ud" or (flip is None and auto_flip_ud):
        arr = np.flipud(arr) if arr.ndim == 2 else arr[:, ::-1, :]
    elif flip == "rot90":
        arr = np.rot90(arr)
    elif flip == "transpose":
        arr = arr.T
    elif flip not in (None,):
        raise ValueError(f"unknown flip={flip!r}")

    if dtype is not None:
        arr = arr.astype(dtype)
    elif arr.dtype.kind == "f":
        arr = arr.astype("float32")

    if nodata is not None and arr.dtype.kind == "f":
        arr = np.where(np.isnan(arr), nodata, arr).astype(arr.dtype)

    if arr.ndim == 2:
        count, height, width = 1, arr.shape[0], arr.shape[1]
        bands = arr[np.newaxis, :, :]
    elif arr.ndim == 3:
        count, height, width = arr.shape
        bands = arr
    else:
        raise ValueError("array must be 2-D or 3-D (band, row, col)")

    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": count,
        "dtype": str(arr.dtype),
        "crs": crs,
        "transform": transform,
        "nodata": nodata,
    }
    if compress:
        profile["compress"] = compress
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(bands)
    return path


def write_like(path, array, template, *, nodata=NODATA, compress="deflate", band=1):
    """Write *array* to GeoTIFF copying CRS/transform from a *template* raster.

    This is the ``write_geotif(dst, arr, like=sample)`` pattern (the most common
    writer in the triple-collocation and accumulation scripts).
    """
    import rasterio

    arr = np.asarray(array)
    with rasterio.open(template) as src:
        profile = src.profile.copy()
    profile.update(
        count=1 if arr.ndim == 2 else arr.shape[0],
        dtype=str(arr.dtype if arr.dtype.kind != "f" else "float32"),
        nodata=nodata,
    )
    if compress:
        profile["compress"] = compress
    data = arr.astype(profile["dtype"])
    with rasterio.open(path, "w", **profile) as dst:
        if data.ndim == 2:
            dst.write(data, band)
        else:
            dst.write(data)
    return path


# --------------------------------------------------------------------------- #
# Clip / mask / reproject / resample / align
# --------------------------------------------------------------------------- #
def clip_raster(src, out, bounds, crs=None):
    """Clip a raster to ``bounds=(xmin, ymin, xmax, ymax)`` (a gdalwarp -te / window)."""
    import rasterio
    from rasterio.windows import from_bounds

    with rasterio.open(src) as ds:
        window = from_bounds(*bounds, transform=ds.transform)
        data = ds.read(window=window)
        profile = ds.profile.copy()
        profile.update(
            height=data.shape[1],
            width=data.shape[2],
            transform=ds.window_transform(window),
        )
        if crs:
            profile["crs"] = crs
    with rasterio.open(out, "w", **profile) as dst:
        dst.write(data)
    return out


def mask_by_shape(src, shapes, crop=True, nodata_to_nan=True, all_touched=False):
    """Clip a raster to polygon geometries; return ``(array, transform)``.

    *shapes* may be a GeoDataFrame, a geometry, or an iterable of geometries.
    The geometries are reprojected to the raster CRS when needed (the
    ``gdf.to_crs(src.crs)`` guard several scripts forgot).
    """
    import rasterio
    from rasterio.mask import mask as rio_mask

    with rasterio.open(src) as ds:
        geoms = _to_geometry_list(shapes, ds.crs)
        out, transform = rio_mask(ds, geoms, crop=crop, all_touched=all_touched)
        nod = ds.nodata
    arr = out[0].astype("float64") if out.shape[0] == 1 else out.astype("float64")
    if nodata_to_nan and nod is not None:
        arr[arr == nod] = np.nan
    return arr, transform


def reproject_raster(src, out, dst_crs=DEFAULT_CRS, resampling="bilinear", nodata=NODATA):
    """Reproject a raster to *dst_crs* (calculate_default_transform + reproject)."""
    import rasterio
    from rasterio.warp import (
        Resampling,
        calculate_default_transform,
        reproject,
    )

    rs = getattr(Resampling, resampling)
    with rasterio.open(src) as ds:
        transform, width, height = calculate_default_transform(
            ds.crs, dst_crs, ds.width, ds.height, *ds.bounds
        )
        profile = ds.profile.copy()
        profile.update(crs=dst_crs, transform=transform, width=width, height=height,
                       nodata=nodata)
        with rasterio.open(out, "w", **profile) as dst:
            for i in range(1, ds.count + 1):
                reproject(
                    source=rasterio.band(ds, i),
                    destination=rasterio.band(dst, i),
                    src_transform=ds.transform,
                    src_crs=ds.crs,
                    dst_transform=transform,
                    dst_crs=dst_crs,
                    resampling=rs,
                )
    return out


def resample_to_grid(src, ref, out, resampling="bilinear", nodata=NODATA):
    """Reproject/resample *src* onto the grid (CRS, transform, shape) of *ref*.

    The ``align_rasters`` step shared by the SWE / heatwave / missing-file scripts.
    """
    import rasterio
    from rasterio.warp import Resampling, reproject

    rs = getattr(Resampling, resampling)
    with rasterio.open(ref) as r:
        dst_crs, dst_transform = r.crs, r.transform
        dst_h, dst_w = r.height, r.width
    with rasterio.open(src) as s:
        profile = s.profile.copy()
        profile.update(crs=dst_crs, transform=dst_transform, height=dst_h,
                       width=dst_w, nodata=nodata)
        with rasterio.open(out, "w", **profile) as dst:
            for i in range(1, s.count + 1):
                reproject(
                    source=rasterio.band(s, i),
                    destination=rasterio.band(dst, i),
                    src_transform=s.transform,
                    src_crs=s.crs,
                    dst_transform=dst_transform,
                    dst_crs=dst_crs,
                    resampling=rs,
                )
    return out


# Backwards-friendly alias matching the most common source name.
align_raster = resample_to_grid


# --------------------------------------------------------------------------- #
# Stacking / temporal reduction
# --------------------------------------------------------------------------- #
def _resolve_files(files):
    if isinstance(files, str):
        return sorted(_glob.glob(files))
    return list(files)


def accumulate_rasters(files, op="sum", band=1, nodata_to_nan=True):
    """Reduce a stack of same-grid rasters element-wise.

    *op* is one of ``'sum' 'mean' 'min' 'max'``.  *files* may be a glob string
    or an iterable of paths.  Replaces the ``np.zeros(...); for f: arr += ...``
    accumulation loops (and fixes the ``np.zeros`` flat-array bug in one copy).
    """
    paths = _resolve_files(files)
    if not paths:
        raise ValueError("no input rasters")
    stack = np.stack(
        [read_band(p, band=band, nodata_to_nan=nodata_to_nan) for p in paths], axis=0
    )
    reducer = {
        "sum": np.nansum,
        "mean": np.nanmean,
        "min": np.nanmin,
        "max": np.nanmax,
    }[op]
    return reducer(stack, axis=0)


def temporal_stats(files, stats=("min", "mean", "max"), band=1, nodata_to_nan=True):
    """Return a dict of per-pixel reductions over a raster stack (single read)."""
    paths = _resolve_files(files)
    stack = np.stack(
        [read_band(p, band=band, nodata_to_nan=nodata_to_nan) for p in paths], axis=0
    )
    reducers = {
        "min": np.nanmin, "mean": np.nanmean, "max": np.nanmax,
        "sum": np.nansum, "std": np.nanstd, "median": np.nanmedian,
    }
    return {s: reducers[s](stack, axis=0) for s in stats}


# --------------------------------------------------------------------------- #
# Point sampling (with optional snap-to-best-pixel search)
# --------------------------------------------------------------------------- #
def sample_at_points(src, points, band=1, search_radius=0, prefer="max"):
    """Sample raster values at geographic ``points=[(x, y), ...]``.

    With ``search_radius > 0`` (in pixels), each point snaps to the "best" pixel
    in a square window -- the gem from ``extract_streamflow_from_geotiffs.py``
    that nudges a gauge onto a flowing cell.  *prefer* is ``'max'`` or ``'min'``.
    """
    import rasterio
    from rasterio.windows import Window

    close = False
    if not hasattr(src, "read"):
        src = rasterio.open(src)
        close = True
    try:
        values = []
        for x, y in points:
            row, col = src.index(x, y)
            if search_radius <= 0:
                val = _safe_pixel(src, band, row, col)
            else:
                r = search_radius
                win = Window(col - r, row - r, 2 * r + 1, 2 * r + 1)
                block = src.read(band, window=win, boundless=True,
                                 fill_value=src.nodata if src.nodata is not None else np.nan)
                block = block.astype("float64")
                if src.nodata is not None:
                    block[block == src.nodata] = np.nan
                if np.all(np.isnan(block)):
                    val = np.nan
                else:
                    val = np.nanmax(block) if prefer == "max" else np.nanmin(block)
            values.append(val)
        return values
    finally:
        if close:
            src.close()


def _safe_pixel(src, band, row, col):
    import numpy as _np

    if 0 <= row < src.height and 0 <= col < src.width:
        from rasterio.windows import Window

        v = src.read(band, window=Window(col, row, 1, 1)).astype("float64")
        v = v.ravel()[0]
        if src.nodata is not None and v == src.nodata:
            return _np.nan
        return v
    return _np.nan


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _to_geometry_list(shapes, raster_crs):
    """Normalize GeoDataFrame / geometry / iterable into a list of mappings, reprojecting."""
    # GeoDataFrame
    if hasattr(shapes, "geometry") and hasattr(shapes, "to_crs"):
        if raster_crs is not None and shapes.crs is not None and shapes.crs != raster_crs:
            shapes = shapes.to_crs(raster_crs)
        return [geom.__geo_interface__ for geom in shapes.geometry]
    # single shapely geometry
    if hasattr(shapes, "__geo_interface__"):
        return [shapes.__geo_interface__]
    # iterable of geometries / mappings
    out = []
    for g in shapes:
        out.append(g.__geo_interface__ if hasattr(g, "__geo_interface__") else g)
    return out
