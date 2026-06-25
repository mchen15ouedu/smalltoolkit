"""smalltoolkit -- small reusable tools for hydrology / climate workflows.

This package distills the recurring patterns found across ~140 Python scripts and
~80 notebooks into one deduplicated, documented, bug-fixed API.

Submodules (imported lazily -- ``import smalltoolkit`` is cheap and works even
when heavy geo/sci dependencies are missing; each submodule pulls in only what
it needs the first time you touch it):

    constants    NODATA, default CRS, unit factors, named region bounding boxes
    units        unit conversions and nodata/NaN masking helpers
    raster       GeoTIFF read/write, clip/reproject/resample/align, stack stats,
                 point sampling  (rasterio)
    netcdf       NetCDF variable/coordinate readers, time decoding,
                 de-accumulation, NetCDF->GeoTIFF  (netCDF4)
    zonal        polygon zonal statistics, zonal time series, flow-length
                 (rasterstats / rasterio.mask)
    timeseries   date-range file iteration, filename<->date parsing, missing-file
                 detection, series alignment / CSV loading / resampling
    stats        skill scores (RMSE/bias/NSE/KGE/CC), trend tests, bootstrap
    tc           triple collocation error/correlation estimation
    drought      SPI, climatology, drought-area fraction, spell duration
    hydro        Lyne-Hollick baseflow separation, BFI, low-flow days,
                 recession / falling-limb analysis
    gauges       USGS streamflow retrieval (dataretrieval)
    plotting     scale bar, north arrow, colormaps, hydrograph + raster-map
                 helpers  (matplotlib)
    files        batch rename, file-list writing, time-stamped URL generation

Typical use::

    import smalltoolkit as st
    st.raster.array_to_geotiff("out.tif", arr, lon=lon, lat=lat)
    scores = st.stats.skill_scores(sim, obs)
    df = st.zonal.zonal_stats_df("basins.shp", "precip.tif", stats="mean")
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

__version__ = "0.1.0"

# Submodules exposed via lazy loading (PEP 562). Keeps top-level import light and
# lets `import smalltoolkit; smalltoolkit.raster.foo()` work without forcing every
# heavy dependency to be installed.
_SUBMODULES = (
    "constants",
    "units",
    "raster",
    "netcdf",
    "zonal",
    "timeseries",
    "stats",
    "tc",
    "drought",
    "hydro",
    "gauges",
    "plotting",
    "files",
)

__all__ = ["__version__", *_SUBMODULES]


def __getattr__(name: str):
    if name in _SUBMODULES:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(__all__)


if TYPE_CHECKING:  # pragma: no cover - for type checkers / IDEs only
    from . import (  # noqa: F401
        constants,
        units,
        raster,
        netcdf,
        zonal,
        timeseries,
        stats,
        tc,
        drought,
        hydro,
        gauges,
        plotting,
        files,
    )
