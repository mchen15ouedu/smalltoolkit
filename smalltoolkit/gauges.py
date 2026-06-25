"""USGS streamflow retrieval.

The original scripts used ``climata`` (now unmaintained and frequently
uninstallable).  This standardizes on the maintained ``dataretrieval`` package
(USGS NWIS).  Discharge is returned in m^3/s by default.
"""

from __future__ import annotations

from .constants import CFS_TO_CMS

__all__ = ["download_usgs_discharge", "usgs_to_period"]

DISCHARGE = "00060"  # NWIS parameter code for discharge (cfs)


def download_usgs_discharge(station_id, start, end, param=DISCHARGE,
                            service="iv", to_cms=True):
    """Download a USGS gauge series as a datetime-indexed DataFrame.

    Parameters
    ----------
    station_id : str
        USGS site number (keep leading zeros, e.g. ``'07301500'``).
    service : {'iv', 'dv'}
        Instantaneous (15-min) or daily values.
    to_cms : bool
        Convert discharge from cfs to m^3/s (the ``* 0.0283`` the scripts did
        by hand).

    Requires ``dataretrieval`` (``pip install dataretrieval``).
    """
    try:
        from dataretrieval import nwis
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "download_usgs_discharge needs the 'dataretrieval' package: "
            "pip install dataretrieval"
        ) from exc

    df, _ = nwis.get_record(sites=station_id, service=service,
                            start=start, end=end, parameterCd=param)
    value_cols = [c for c in df.columns if param in str(c) and "cd" not in str(c).lower()]
    col = value_cols[0] if value_cols else df.columns[0]
    out = df[[col]].rename(columns={col: "discharge"})
    if to_cms:
        out["discharge"] = out["discharge"] * CFS_TO_CMS
    out.index.name = "datetime"
    return out


def usgs_to_period(df, freq="ME", how="mean", col="discharge", dropna=True):
    """Resample a discharge DataFrame to a coarser period, cleaning bad rows."""
    s = df[col].copy()
    if dropna:
        s = s.dropna()
        s = s[s >= 0]
    return getattr(s.resample(freq), how)()
