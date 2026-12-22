"""Grid helpers shared by the models."""
from __future__ import annotations

import eccodes as ec
import numpy as np
import xarray as xr


def values(g):
    """Field of an open GRIB message as (ny, nx)."""
    ec.codes_set(g, "missingValue", 1e20)
    arr = ec.codes_get_values(g).astype(np.float32)
    arr[arr > 1e19] = np.nan
    return arr.reshape(ec.codes_get(g, "Nj"), ec.codes_get(g, "Ni"))


def read_grid(path):
    """The one field in a file. Straight eccodes: going through xarray for
    thousands of small files is several times slower."""
    with open(path, "rb") as fh:
        g = ec.codes_grib_new_from_file(fh)
    try:
        return values(g)
    finally:
        ec.codes_release(g)


def locate(path, lats, lons, **filter_keys):
    """Nearest grid point for each station, and how far the grid is turned there.

    Returns (iys, ixs, angle). angle is the direction of the grid's x axis,
    in radians counterclockwise from true east."""
    ds = xr.open_dataset(path, engine="cfgrib",
                         backend_kwargs={"indexpath": "", "filter_by_keys": filter_keys})
    glat, glon = ds.latitude.values, ds.longitude.values
    ds.close()
    iys, ixs, ang = [], [], []
    for lat0, lon0 in zip(lats, lons):
        d2 = (glat - lat0) ** 2 + (((glon - lon0 % 360 + 180) % 360) - 180) ** 2
        iy, ix = (int(k) for k in np.unravel_index(np.argmin(d2), glat.shape))
        a, b = max(ix - 1, 0), min(ix + 1, glat.shape[1] - 1)
        east = ((glon[iy, b] - glon[iy, a] + 180) % 360 - 180) * np.cos(np.radians(glat[iy, ix]))
        iys.append(iy)
        ixs.append(ix)
        ang.append(np.arctan2(glat[iy, b] - glat[iy, a], east))
    return np.array(iys), np.array(ixs), np.array(ang)


def to_true_north(u, v, angle):
    """Turn winds along the grid axes into true eastward/northward winds. Both
    RGEM and WNAM ship grid-relative winds; skipping this puts wind directions
    10 to 20 degrees off in the Northeast."""
    c, s = np.cos(angle), np.sin(angle)
    return u * c - v * s, u * s + v * c
