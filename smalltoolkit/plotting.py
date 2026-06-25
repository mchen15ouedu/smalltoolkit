"""Matplotlib helpers for the recurring figure idioms.

The scale-bar and north-arrow blocks were copy-pasted verbatim across the P6 /
basin-map scripts; the hydrograph-with-inverted-precip-axis and the
raster-over-map-with-overlay layouts appeared in a dozen plotting scripts.
matplotlib is imported lazily so importing smalltoolkit never requires it.
"""

from __future__ import annotations

import numpy as np

from .constants import (
    BASIN_COLORS,
    KM_PER_DEG,
    NWS_PRECIP_HEX,
    TERRAIN_HEX,
)

__all__ = [
    "make_colormap",
    "nws_precip_cmap",
    "terrain_cmap",
    "add_scale_bar",
    "add_north_arrow",
    "stats_textbox",
    "plot_hydrograph",
    "plot_raster_map",
    "save_figure",
]


def make_colormap(hex_list, name="custom", n_bins=256):
    """Build a :class:`~matplotlib.colors.LinearSegmentedColormap` from hex colors."""
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(name, list(hex_list), N=n_bins)


def nws_precip_cmap():
    """NWS-style precipitation colormap (cyan -> green -> yellow -> red -> pink)."""
    return make_colormap(NWS_PRECIP_HEX, name="nws_precip")


def terrain_cmap():
    """Green->white terrain colormap used in the basin DEM maps."""
    return make_colormap(TERRAIN_HEX, name="terrain")


def add_scale_bar(ax, length_km, location=(0.1, 0.05), lat=None, color="black",
                  linewidth=3, fontsize=8):
    """Draw a horizontal scale bar on a lon/lat map axis.

    *length_km* is converted to degrees of longitude (``/111`` and, if *lat* is
    given, ``/cos(lat)``).  *location* is in axes fraction.
    """
    x0, y0 = ax.transAxes.transform(location)
    x0, y0 = ax.transData.inverted().transform((x0, y0))
    deg = length_km / KM_PER_DEG
    if lat is not None:
        deg /= np.cos(np.radians(lat))
    ax.plot([x0, x0 + deg], [y0, y0], color=color, linewidth=linewidth,
            solid_capstyle="butt")
    ax.text(x0 + deg / 2, y0, f"{length_km:g} km", ha="center", va="bottom",
            fontsize=fontsize, color=color)
    return ax


def add_north_arrow(ax, location=(0.95, 0.95), size=0.06, fontsize=12):
    """Draw a simple north arrow ('N' + arrow) at *location* (axes fraction)."""
    x, y = location
    ax.annotate(
        "N",
        xy=(x, y - size), xytext=(x, y), xycoords="axes fraction",
        ha="center", va="center", fontsize=fontsize, fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color="black", linewidth=1.5),
    )
    return ax


def stats_textbox(ax, text, loc=(0.02, 0.98), fontsize=8, alpha=0.8):
    """Annotate an axis with a rounded white text box (skill scores, etc.)."""
    ax.text(loc[0], loc[1], text, transform=ax.transAxes, fontsize=fontsize,
            va="top", ha="left",
            bbox=dict(boxstyle="round", facecolor="white", alpha=alpha))
    return ax


def plot_hydrograph(obs=None, sim=None, precip=None, ax=None, metrics=None,
                    obs_label="Observed", sim_label="Simulated",
                    precip_label="Precip", precip_scale=1.0, title=None):
    """Observed-vs-simulated hydrograph with an inverted precipitation axis.

    *obs*, *sim*, *precip* are datetime-indexed Series (any may be omitted).  If
    *metrics* (a dict from :func:`smalltoolkit.stats.skill_scores`) is given it is
    rendered in a corner text box.  Returns the primary axis.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4))
    if obs is not None:
        ax.plot(obs.index, obs.values, color="black", lw=1.2, label=obs_label)
    if sim is not None:
        ax.plot(sim.index, sim.values, color="tab:red", lw=1.0, label=sim_label)
    ax.set_ylabel("Discharge")
    if precip is not None:
        ax2 = ax.twinx()
        ax2.bar(precip.index, precip.values * precip_scale, color="tab:blue",
                alpha=0.4, width=1.0, label=precip_label)
        ax2.invert_yaxis()
        ax2.set_ylabel(precip_label)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)
    else:
        ax.legend(loc="upper right", fontsize=8)
    if metrics:
        txt = "\n".join(f"{k.upper()}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                        for k, v in metrics.items())
        stats_textbox(ax, txt)
    if title:
        ax.set_title(title, fontsize=9)
    return ax


def plot_raster_map(array, extent=None, ax=None, cmap=None, overlays=None,
                    clip_percentile=(2, 98), cbar_label=None, title=None):
    """Show a raster array with optional vector overlays and a colorbar.

    *extent* is ``(xmin, xmax, ymin, ymax)``; *overlays* is a list of
    GeoDataFrames drawn as boundaries.  Color limits default to the 2nd/98th
    percentile of finite values.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6))
    arr = np.asarray(array, dtype="float64")
    finite = arr[np.isfinite(arr)]
    vmin, vmax = (np.nanpercentile(finite, clip_percentile) if finite.size
                  else (None, None))
    im = ax.imshow(arr, extent=extent, cmap=cmap, vmin=vmin, vmax=vmax,
                   origin="upper")
    for ov in (overlays or []):
        try:
            ov.boundary.plot(ax=ax, edgecolor="black", linewidth=0.6)
        except Exception:
            ov.plot(ax=ax, facecolor="none", edgecolor="black", linewidth=0.6)
    cbar = ax.figure.colorbar(im, ax=ax, shrink=0.8)
    if cbar_label:
        cbar.set_label(cbar_label)
    if title:
        ax.set_title(title, fontsize=9)
    return ax


def save_figure(fig, path, dpi=300, tiff_lzw=False, **kwargs):
    """Save a figure with sensible publication defaults (dpi, tight bbox)."""
    kwargs.setdefault("bbox_inches", "tight")
    if tiff_lzw:
        kwargs.setdefault("pil_kwargs", {"compression": "tiff_lzw"})
    fig.savefig(path, dpi=dpi, **kwargs)
    return path
