"""Shared constants: nodata values, default CRS, unit factors, region boxes, colors.

These literals were copy-pasted (and occasionally mistyped) across dozens of
scripts -- ``-9999``, ``1e20``, ``EPSG:4326``, the cfs->cms factor ``0.0283``,
the Arequipa/Peru bounding box, the basin color triplet, and so on.  Centralizing
them here is both a single source of truth and self-documentation.
"""

from __future__ import annotations

# --------------------------------------------------------------------------- #
# Nodata / fill
# --------------------------------------------------------------------------- #
NODATA = -9999.0
#: Some older NetCDF-derived GeoTIFFs used this large positive fill value.
NODATA_BIG = 1e20

# --------------------------------------------------------------------------- #
# Coordinate reference systems
# --------------------------------------------------------------------------- #
DEFAULT_CRS = "EPSG:4326"          # WGS84 lat/lon -- the default for every writer
WGS84 = "EPSG:4326"
WEB_MERCATOR = "EPSG:3857"

# --------------------------------------------------------------------------- #
# Unit-conversion factors (see smalltoolkit.units for the functions)
# --------------------------------------------------------------------------- #
KELVIN_OFFSET = 273.15             # K -> degC : subtract this
CFS_TO_CMS = 0.0283168466          # cubic feet/s -> cubic m/s (USGS discharge)
KM_PER_DEG = 111.0                 # rough km per degree latitude (scale bars)
SECONDS_PER_HOUR = 3600.0
SECONDS_PER_DAY = 86400.0
MM_TO_M = 1e-3
M3_TO_KM3 = 1e-9

# --------------------------------------------------------------------------- #
# Named region bounding boxes  (xmin, ymin, xmax, ymax) in EPSG:4326.
# These exact numbers recurred verbatim across the WRF/GLDAS/NLDAS scripts.
# --------------------------------------------------------------------------- #
REGIONS = {
    # Arequipa, Peru study domain (PeruProject)
    "arequipa": (-72.791667, -16.854167, -70.808333, -14.929167),
    # Continental US (approximate, MRMS-style)
    "conus": (-130.0, 20.0, -60.0, 55.0),
}

# --------------------------------------------------------------------------- #
# Plotting palettes
# --------------------------------------------------------------------------- #
#: matplotlib default tab10 triplet used for the 3-basin comparison figures.
BASIN_COLORS = ("#1f77b4", "#ff7f0e", "#2ca02c")

#: NWS-style precipitation ramp (cyan -> green -> yellow -> orange -> red -> pink).
NWS_PRECIP_HEX = (
    "#04e9e7", "#019ff4", "#0300f4", "#02fd02", "#01c501", "#008e00",
    "#fdf802", "#e5bc00", "#fd9500", "#fd0000", "#d40000", "#bc0000",
    "#f800fd", "#9854c6",
)

#: Green->white terrain ramp used in the basin DEM maps.
TERRAIN_HEX = (
    "#1a9850", "#66bd63", "#a6d96a", "#d9ef8b", "#ffffbf",
    "#fee08b", "#fdae61", "#f46d43", "#d73027", "#ffffff",
)
