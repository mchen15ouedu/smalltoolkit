# smalltoolkit

Small, reusable tools for hydrology / climate workflows — the deduplicated,
documented, bug-fixed distillation of ~140 Python scripts and ~80 notebooks in
this folder.

The scripts had grown a lot of copy-paste: a `array2raster` writer pasted ~20
times (each with a slightly different array flip and a different band-indexing
bug), skill scores (RMSE / bias / NSE / CC) reimplemented a dozen times (several
carrying a real `m[i] == np.nan` bug that silently never matched), triple
collocation duplicated across 5 scripts + 3 notebooks, and the same
date-range-file-iteration / zonal-stats / hydrograph-plot blocks everywhere.
`smalltoolkit` collapses each of those into one tested function.

## Install (editable, into the env you run scripts from)

```bash
# e.g. the `rasters` conda env
conda activate rasters
pip install -e "C:/Users/chenm/OneDrive - University of Oklahoma/pythonscripts/smalltoolkit"
```

Only `numpy` and `pandas` are hard dependencies. Everything heavy
(`rasterio`, `geopandas`, `rasterstats`, `netCDF4`, `scipy`, `statsmodels`,
`pymannkendall`, `matplotlib`, `dataretrieval`) is **imported lazily** inside the
functions that need it, so `import smalltoolkit` works in any environment and you
only need the libraries for the submodules you actually call. Install extras as
needed: `pip install -e ".[all]"`.

## Layout

| Submodule | What it covers |
|-----------|----------------|
| `constants` | `NODATA`, default CRS, unit factors, named region bounding boxes, color palettes |
| `units` | K↔°C, cfs→cms, flux→depth, mm→km³, nodata↔NaN masking |
| `raster` | GeoTIFF read/write, clip/reproject/resample/align, stack stats, point sampling (rasterio) |
| `netcdf` | NetCDF var/coord readers, CF time decode, de-accumulation, NetCDF→GeoTIFF |
| `zonal` | polygon zonal stats, zonal time series, wet/dry mask, flowing-length |
| `timeseries` | date-range file iteration, filename↔date parsing, missing-file detection, series align/load/resample |
| `stats` | skill scores (RMSE/bias/NSE/KGE/CC), OLS & Mann-Kendall trends, LOWESS, bootstrap |
| `tc` | triple collocation (single series + per-pixel grid) |
| `drought` | SPI, monthly climatology, drought-area fraction, spell/heatwave durations |
| `hydro` | Lyne-Hollick baseflow, BFI, low-flow days, seasonal aggregation, recession/falling-limb |
| `gauges` | USGS streamflow retrieval (dataretrieval), resampling |
| `plotting` | scale bar, north arrow, colormaps, hydrograph (inverted-precip axis), raster map, save |
| `files` | batch rename, file-list dump, time-stamped URL generation |

## Quick examples

```python
import smalltoolkit as st
import numpy as np

# NetCDF -> GeoTIFF in one call (orientation handled automatically)
st.netcdf.nc_to_geotiff("GLDAS.nc4", "Tair_f_inst", "tair.tif", scale=1, offset=-273.15)

# or write an array directly; ascending-lat arrays are auto-flipped north-up
st.raster.array_to_geotiff("precip.tif", arr, lon=lon, lat=lat, nodata=-9999)

# skill scores (NaN-safe)
scores = st.stats.skill_scores(sim, obs)        # {'cc','rbias','nbias','rmse','mae','nse','kge','n'}

# zonal stats over a shapefile
df = st.zonal.zonal_stats_df("basins.shp", "precip.tif", stats="mean max", id_field="ARCID")

# flowing stream length at a timestep (DOE drought logic)
L = st.zonal.flow_length("reaches.shp", "q.tif", threshold=3e-4, length_field="Length")

# baseflow separation + BFI
base = st.hydro.lh_baseflow(q, beta=0.925, passes=3)
print(st.hydro.bfi(q))

# triple collocation of 3 collocated products
out = st.tc.triple_collocation(np.column_stack([x, y, z]), n_boot=500)

# hydrograph figure with inverted precip axis + stats box
ax = st.plotting.plot_hydrograph(obs=obs_s, sim=sim_s, precip=p_s, metrics=scores)
```

## Where the old scripts went

A few representative mappings (one function now backs all the listed scripts):

- `array2raster` / `array2raster2` / `write_geotif` in *GLDAS_convert, IMERG_convert,
  daymet_convert, NLDAS_analysis, nldas_headwave/heatwave24, resampleforTC_gpcc,
  P7_zonalStat, aggre_CREST_output, all 5 mtc/tc scripts, ...* →
  `raster.array_to_geotiff` (+ `raster.write_like` for the copy-from-template form).
- `rmse/nbias/rbias/nsce` in *CREST_param_stats, CREST_season_stats(_1), CREST_stats,
  Areq_stats, compare_discharge_baseflow, plot_streamflow_comparison*\*\* → `stats.skill_scores`.
- `mtc/bootstrap_resample/preprocess/singleProc` in *tc, mtccorse, mtcforPeru,
  mtcforPeru2010(L), triple colocation.ipynb* → `tc.*`.
- `calculate_zonal_stats` (×7) in the *doe_length / doe_occurance / paralell_doe_** scripts →
  `zonal.zonal_binary_mask` + `zonal.flow_length`.
- `missing_mrms / missing_nldas / missing_mrms_copy` → `timeseries.find_missing`.
- `align_rasters` in *addingSWE(_daymet/_usf), daymetmrms_missing, check_missing_timesteps* →
  `raster.resample_to_grid` (alias `raster.align_raster`).
- `deaccumulate` blocks in *NoahMP_inputProc, NoahOut_proc, NoahMP_outputProc* →
  `netcdf.deaccumulate`.
- `add_scale_bar` / `add_north_arrow` (verbatim in *p6Plot_fig2*, *plot_basin_details*,
  *plotFig1*) → `plotting.add_scale_bar` / `plotting.add_north_arrow`.

The active `gldas_storage` package and the standalone `reverseKW/inverse_kw_routing.py`
were left untouched — they are coherent project code, not the scattered one-offs
this package consolidates.

## Tests

```bash
pip install pytest
pytest "C:/Users/chenm/OneDrive - University of Oklahoma/pythonscripts/smalltoolkit/tests" -q
```
