"""Smoke / correctness tests for smalltoolkit.

Pure-numpy tests always run; raster/zonal tests skip if rasterio/geopandas/
rasterstats are not installed.
"""
import os
import tempfile

import numpy as np
import pytest

import smalltoolkit as st


def test_submodules_import():
    for m in ("constants", "units", "raster", "netcdf", "zonal", "timeseries",
              "stats", "tc", "drought", "hydro", "gauges", "plotting", "files"):
        assert getattr(st, m) is not None


def test_skill_scores():
    rng = np.random.default_rng(0)
    obs = rng.gamma(2, 1, 500)
    sim = obs.copy()
    s = st.stats.skill_scores(sim, obs)
    assert s["nse"] == pytest.approx(1.0)
    assert s["rmse"] == pytest.approx(0.0)
    assert s["n"] == 500


def test_skill_scores_nan_safe():
    obs = np.array([1.0, 2.0, np.nan, 4.0])
    sim = np.array([1.0, np.nan, 3.0, 4.0])
    s = st.stats.skill_scores(sim, obs)
    assert s["n"] == 2  # only the (1,1) and (4,4) pairs are valid


def test_units_roundtrip():
    assert st.units.kelvin_to_celsius(273.15) == pytest.approx(0.0)
    assert float(st.units.cfs_to_cms(1.0)) == pytest.approx(0.0283168, abs=1e-5)


def test_tc_recovers_error_structure():
    rng = np.random.default_rng(1)
    truth = rng.normal(0, 1, 4000)
    X = np.column_stack([
        truth + rng.normal(0, 0.3, 4000),
        truth * 0.9 + rng.normal(0, 0.5, 4000),
        truth * 1.1 + rng.normal(0, 0.7, 4000),
    ])
    out = st.tc.triple_collocation(X)
    assert out["rmse"][0] < out["rmse"][1] < out["rmse"][2]
    assert np.all(out["corr"] > 0.5)


def test_baseflow_bounds():
    rng = np.random.default_rng(2)
    q = np.abs(np.sin(np.linspace(0, 20, 365)) * 5 + 3 + rng.normal(0, 0.5, 365))
    base = st.hydro.lh_baseflow(q)
    assert np.all(base <= q + 1e-9)
    assert np.all(base >= -1e-9)
    assert 0 < st.hydro.bfi(q) < 1


def test_spells():
    mask = np.array([0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0], dtype=bool)
    assert st.drought.consecutive_run_length(mask) == 6
    assert st.drought.count_spells(mask, min_run=5) == 2


def test_spi_zscore():
    spi = st.drought.compute_spi(np.array([1.0, 2, 3]),
                                 np.array([2.0, 2, 2]), np.array([1.0, 1, 1]))
    assert np.allclose(spi, [-1, 0, 1])


def test_date_from_filename():
    import pandas as pd

    t = st.timeseries.date_from_filename("mrms_corr_2020031512.tif", fmt="%Y%m%d%H")
    assert t == pd.Timestamp("2020-03-15 12:00")


def test_trend():
    rng = np.random.default_rng(3)
    y = np.arange(80) * 0.5 + rng.normal(0, 1, 80)
    tr = st.stats.linear_trend(y)
    assert tr["slope"] == pytest.approx(0.5, abs=0.1)
    assert tr["p_value"] < 0.01


# ----------------------------- raster / zonal ----------------------------- #
rasterio = pytest.importorskip("rasterio")


@pytest.fixture
def grid(tmp_path):
    lon = np.linspace(-100, -98, 30)
    lat = np.linspace(34, 36, 20)  # ascending -> writer must auto-flip
    arr = np.arange(20 * 30, dtype="float64").reshape(20, 30)
    p = os.path.join(tmp_path, "a.tif")
    st.raster.array_to_geotiff(p, arr, lon=lon, lat=lat)
    return p, arr, lon, lat


def test_array_to_geotiff_autoflip(grid):
    p, arr, lon, lat = grid
    back = st.raster.read_band(p)
    assert np.allclose(back, np.flipud(arr))  # ascending lat flipped north-up


def test_accumulate(grid, tmp_path):
    p, arr, lon, lat = grid
    p2 = os.path.join(tmp_path, "b.tif")
    st.raster.array_to_geotiff(p2, arr * 2, lon=lon, lat=lat)
    acc = st.raster.accumulate_rasters([p, p2], op="sum")
    assert np.allclose(np.flipud(acc), arr * 3)


def test_zonal_and_flowlength(grid, tmp_path):
    gpd = pytest.importorskip("geopandas")
    pytest.importorskip("rasterstats")
    from shapely.geometry import box

    p, arr, lon, lat = grid
    gdf = gpd.GeoDataFrame(
        {"id": [1, 2], "Length": [10.0, 20.0]},
        geometry=[box(-100, 34, -99, 35), box(-99, 35, -98, 36)],
        crs="EPSG:4326",
    )
    df = st.zonal.zonal_stats_df(gdf, p, stats="mean max", id_field="id")
    assert list(df.columns) == ["mean", "max"]
    L = st.zonal.flow_length(gdf, p, threshold=300, stat="max", length_field="Length")
    assert L == 20.0  # only the second polygon exceeds 300
