"""File-management helpers: batch rename, file-list dumps, time-stamped URLs.

Thin but recurring: renaming by parsing a timestamp out of one pattern and
formatting it into another (DOY->date for MSWEP, IMERG slicing, etc.), writing a
sorted directory listing to a text file (with the ``'%s#n'`` -> ``'\\n'`` typo
fixed), and generating wget/download lists over a date range.
"""

from __future__ import annotations

import os
import shutil

import pandas as pd

from .timeseries import daterange, date_from_filename

__all__ = ["batch_rename", "write_filelist", "generate_time_urls"]


def batch_rename(directory, parse, template, out_directory=None, copy=False,
                 dry_run=False):
    """Rename (or copy) files in *directory* by re-stamping their timestamp.

    Parameters
    ----------
    parse : callable
        ``filename -> pandas.Timestamp``.  Use e.g.
        ``lambda f: smalltoolkit.timeseries.date_from_filename(f, pattern=...)``.
    template : str
        strftime pattern for the new name.
    copy : bool
        Copy instead of rename.
    dry_run : bool
        Return the planned ``[(src, dst), ...]`` without touching the disk.
    """
    out_directory = out_directory or directory
    os.makedirs(out_directory, exist_ok=True)
    planned = []
    for name in sorted(os.listdir(directory)):
        src = os.path.join(directory, name)
        if not os.path.isfile(src):
            continue
        try:
            ts = parse(name)
        except Exception:
            continue
        dst = os.path.join(out_directory, pd.Timestamp(ts).strftime(template))
        planned.append((src, dst))
        if dry_run:
            continue
        (shutil.copy2 if copy else os.replace)(src, dst)
    return planned


def write_filelist(directory, out_txt, pattern="*", absolute=False, sort=True):
    """Write a (sorted) listing of *directory* matching *pattern* to a text file."""
    import glob

    paths = glob.glob(os.path.join(directory, pattern))
    if sort:
        paths = sorted(paths)
    names = paths if absolute else [os.path.basename(p) for p in paths]
    with open(out_txt, "w") as fh:
        fh.write("\n".join(names) + ("\n" if names else ""))
    return out_txt


def generate_time_urls(base, template, start, end, freq="1D", out_txt=None):
    """Build a list of time-stamped URLs/paths over a date range.

    ``template`` is a strftime pattern appended to *base*.  Optionally dumps the
    list to *out_txt* (one per line) for wget ``-i``.
    """
    urls = [base + t.strftime(template) for t in daterange(start, end, freq=freq)]
    if out_txt:
        with open(out_txt, "w") as fh:
            fh.write("\n".join(urls) + "\n")
    return urls
