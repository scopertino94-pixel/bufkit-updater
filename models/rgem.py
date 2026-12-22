"""Build rgem_<station>.buf for every station from one RGEM run.

Each grid is downloaded once and every station is read out of it, so adding
stations costs almost nothing.
"""
from __future__ import annotations

import multiprocessing
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

warnings.filterwarnings("ignore")

import eccodes as ec
import numpy as np
import pandas as pd
import xarray as xr

from bufkit.parser import BufkitFile
from bufkit.writer import write_buf
from models.rgem_source import (ISBL_VARS, LEVELS, SURFACE_FIELDS, fetch,
                                fields_for, fname, url_for)
from models.sounding import SFC_PARAMS, SNPARM, STNPRM, build_sounding


def _read_grid(path):
    """The one field in a file, as (ny, nx). Straight eccodes: going through xarray
    for thousands of small files is several times slower."""
    with open(path, "rb") as fh:
        g = ec.codes_grib_new_from_file(fh)
    try:
        ec.codes_set(g, "missingValue", 1e20)
        arr = ec.codes_get_values(g).astype(np.float32)
        arr[arr > 1e19] = np.nan
        return arr.reshape(ec.codes_get(g, "Nj"), ec.codes_get(g, "Ni"))
    finally:
        ec.codes_release(g)


def station_indices(ref_path, lats, lons):
    """Nearest grid point (iy, ix) for each station."""
    ds = xr.open_dataset(ref_path, engine="cfgrib", backend_kwargs={"indexpath": ""})
    glat, glon = ds.latitude.values, ds.longitude.values
    ds.close()
    iys, ixs = [], []
    for lat0, lon0 in zip(lats, lons):
        d2 = (glat - lat0) ** 2 + (((glon - lon0 % 360 + 180) % 360) - 180) ** 2
        iy, ix = np.unravel_index(np.argmin(d2), glat.shape)
        iys.append(int(iy))
        ixs.append(int(ix))
    return np.array(iys), np.array(ixs)


# eccodes is not thread-safe, so grids are read in separate processes, started fresh
# (copying a process that has used threads can lock up on Linux)
_SPAWN = multiprocessing.get_context("spawn")
_IYS = _IXS = None


def _init(iys, ixs):
    global _IYS, _IXS
    _IYS, _IXS = iys, ixs


def _read_points(job):
    key, path = job
    return key, _read_grid(path)[_IYS, _IXS].astype(float)


def download(date_ymd, hh, hours, cache):
    """Fetch every grid. Raises if any are still missing after a second pass, so a
    half-finished run is never published."""
    os.makedirs(cache, exist_ok=True)
    for f in os.listdir(cache):                   # drop earlier runs
        if not f.startswith(f"{date_ymd}T{hh:02d}Z_MSC_RDPS"):
            os.remove(os.path.join(cache, f))
    jobs = [(url_for(date_ymd, hh, v, l, f), os.path.join(cache, fname(date_ymd, hh, v, l, f)))
            for f in hours for v, l in fields_for(f)]
    t0 = time.time()
    print(f"downloading {len(jobs)} grids...", flush=True)
    for attempt in (1, 2):
        with ThreadPoolExecutor(max_workers=8) as ex:
            bad = [(job, err) for job, (_, err) in zip(jobs, ex.map(fetch, jobs)) if err]
        if not bad:
            break
        print(f"  pass {attempt}: {len(bad)} failed, first: "
              f"{os.path.basename(bad[0][0][1])}: {bad[0][1]}", flush=True)
        if attempt == 1:
            time.sleep(30)
    if bad:
        raise RuntimeError(f"{len(bad)} grids could not be downloaded")
    size = sum(os.path.getsize(p) for _, p in jobs)
    print(f"downloaded {size/1e9:.1f} GB in {time.time()-t0:.0f}s", flush=True)


def build(date_ymd, hh, stations, hours, outdir, cache, workers):
    """stations: {id: {stid, lat, lon, stnm}}. Returns the list of ids written."""
    download(date_ymd, hh, hours, cache)

    def path(var, lvl, fff):
        return os.path.join(cache, fname(date_ymd, hh, var, lvl, fff))

    sids = list(stations)
    lats = [stations[s]["lat"] for s in sids]
    lons = [stations[s]["lon"] for s in sids]
    cycle_dt = pd.Timestamp(f"{date_ymd} {hh:02d}:00")
    iys, ixs = station_indices(path("AirTemp", "IsbL-0500", 0), lats, lons)
    selv_all = _read_grid(path("GeopotentialHeight", "Sfc", 0))[iys, ixs].astype(float)

    # read every grid once; fields that are never published stay missing
    t0 = time.time()
    data = {}
    jobs = [((f, v, l), path(v, l, f)) for f in hours for v, l in fields_for(f)]
    with ProcessPoolExecutor(max_workers=workers, mp_context=_SPAWN, initializer=_init,
                             initargs=(iys, ixs)) as ex:
        for key, vals in ex.map(_read_points, jobs, chunksize=8):
            data[key] = vals
    print(f"read {len(jobs)} grids in {time.time()-t0:.0f}s", flush=True)

    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    written = []
    jobs = [(i, sid, stations[sid], float(selv_all[i])) for i, sid in enumerate(sids)]
    with ProcessPoolExecutor(max_workers=workers, mp_context=_SPAWN, initializer=_init_write,
                             initargs=(data, hours, cycle_dt, outdir)) as ex:
        for sid, err in ex.map(_write_job, jobs):
            if err:
                print(f"  !! {sid} failed: {err}", flush=True)
            else:
                written.append(sid)
    print(f"wrote {len(written)}/{len(sids)} stations in {time.time()-t0:.0f}s", flush=True)
    return written


_WRITE = None


def _init_write(*args):
    global _WRITE
    _WRITE = args


def _write_job(job):
    i, sid, st, selv = job
    try:
        _write_station(i, sid, st, selv, *_WRITE)
        return sid, None
    except Exception as e:
        return sid, f"{type(e).__name__}: {e}"


def _write_station(i, sid, st, selv, data, hours, cycle_dt, outdir):
    def get(fff, var, lvl):
        """This station's value, missing if the field is never published."""
        vals = data.get((fff, var, lvl))
        return np.nan if vals is None else vals[i]

    # BUFKIT needs the same number of levels at every forecast hour, so keep only
    # levels that stay above ground for the whole run
    psfc_min = min(get(f, "Pressure", "Sfc") for f in hours) / 100.0
    keep = [l for l in LEVELS if l < psfc_min - 0.1]

    soundings, rows = [], []
    for fff in hours:
        pts = {role: {l: get(fff, var, f"IsbL-{l:04d}") for l in LEVELS}
               for var, role in ISBL_VARS.items()}
        s = {(v, l): get(fff, v, l) for v, l in SURFACE_FIELDS}
        psfc = s["Pressure", "Sfc"] / 100.0
        t2, td2 = s["AirTemp", "AGL-2m"], s["DewPoint", "AGL-2m"]
        u10, v10 = s["WindU", "AGL-10m"], s["WindV", "AGL-10m"]
        prate = s["PrecipRate", "Sfc"]

        def falling(kind):
            return 1.0 if s[f"{kind}-Accum3h", "Sfc"] > 1e-6 else 0.0

        row = {p: np.nan for p in SFC_PARAMS}
        row["STN"] = st["stnm"]
        row["TIME"] = (cycle_dt + pd.Timedelta(hours=fff)).to_pydatetime()
        row["T2MS"] = t2 - 273.15
        row["TD2M"] = td2 - 273.15
        row["UWND"], row["VWND"] = u10, v10
        row["PMSL"] = s["Pressure", "MSL"] / 100.0
        row["PRES"] = psfc
        row["P01M"] = prate * 10800.0 if np.isfinite(prate) else 0.0
        row["WXTR"], row["WXTS"] = falling("Rain"), falling("Snow")
        row["WXTZ"], row["WXTP"] = falling("FreezingRain"), falling("IcePellets")
        # present weather symbol (999 = none); BUFKIT shows an error if it is missing
        row["WSYM"] = (66.0 if row["WXTZ"] else 79.0 if row["WXTP"]
                       else 70.0 if row["WXTS"] else 60.0 if row["WXTR"] else 999.0)
        rows.append(row)
        soundings.append(build_sounding(
            pts, fff, cycle_dt, st["stid"], st["stnm"], st["lat"], st["lon"],
            {"psfc": psfc, "t2k": t2, "td2k": td2, "u10": u10, "v10": v10, "hgt": selv},
            keep))

    bf = BufkitFile(snparm=SNPARM, stnprm=STNPRM, soundings=soundings,
                    surface=pd.DataFrame(rows, columns=["STN", "TIME"] + SFC_PARAMS))
    write_buf(bf, os.path.join(outdir, f"rgem_{sid}.buf"), surface_param_order=SFC_PARAMS)
