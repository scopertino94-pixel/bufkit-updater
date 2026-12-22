"""Build wnam_<station>.buf for every station from one WNAM run.

One GRIB2 file per forecast hour holds everything, so each file is opened once and
every station is read out of it.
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
from metpy.calc import dewpoint_from_relative_humidity
from metpy.units import units

from bufkit.parser import BufkitFile
from bufkit.writer import write_buf
from models.grid import locate, to_true_north, values
from models.sounding import SFC_PARAMS, SNPARM, STNPRM, build_sounding
from models.wnam_source import LEVELS, fetch

# start worker processes fresh (copying one that has used threads can lock up on Linux)
_SPAWN = multiprocessing.get_context("spawn")

ISO = {"t": "T", "r": "RH", "u": "U", "v": "V", "gh": "GH", "w": "W"}
SFC = ("2t", "2d", "10u", "10v", "sp", "orog", "prmsl",
       "crain", "csnow", "cfrzr", "cicep")


def _read_hour(job):
    """One forecast hour -> ({role: (nlev, nsta)}, {field: (nsta,)}, (start, rain))."""
    fff, path, iys, ixs, angle = job
    iso = {r: np.full((len(LEVELS), len(iys)), np.nan) for r in ISO.values()}
    sfc, rain = {}, None
    with open(path, "rb") as fh:
        while (g := ec.codes_grib_new_from_file(fh)) is not None:
            try:
                name = ec.codes_get(g, "shortName")
                if ec.codes_get(g, "typeOfLevel") == "isobaricInhPa":
                    iso[ISO[name]][LEVELS.index(ec.codes_get(g, "level"))] = values(g)[iys, ixs]
                elif name == "tp":
                    # some hours carry a second, shorter total; keep the longest
                    start = ec.codes_get(g, "startStep", int)
                    if rain is None or start < rain[0]:
                        rain = (start, values(g)[iys, ixs].astype(float))
                elif name in SFC:
                    sfc[name] = values(g)[iys, ixs].astype(float)
            finally:
                ec.codes_release(g)
    missing = [k for k in SFC if k not in sfc] + [
        f"{r} {LEVELS[k]}" for r, a in iso.items() for k in np.where(np.isnan(a).all(axis=1))[0]]
    if missing or rain is None:
        raise RuntimeError(f"hour {fff}: missing {missing or 'precip'}")
    iso["U"], iso["V"] = to_true_north(iso["U"], iso["V"], angle)
    sfc["10u"], sfc["10v"] = to_true_north(sfc["10u"], sfc["10v"], angle)
    return iso, sfc, rain


def hourly_rain(totals):
    """Rain (mm) in each hour. totals: [(start hour, total since then)] for hours
    0, 1, 2... The model's running total starts over every 12 hours, so subtract the
    previous hour only when both count from the same start."""
    out = [np.zeros_like(totals[0][1])]
    for f in range(1, len(totals)):
        start, total = totals[f]
        if start == f - 1:
            amount = total
        elif totals[f - 1][0] == start:
            amount = total - totals[f - 1][1]
        else:
            raise RuntimeError(f"can't get hourly rain at hour {f}: total starts at {start}")
        out.append(np.maximum(amount, 0.0))
    return out


def build(date_ymd, hh, stations, hours, outdir, cache, workers):
    """stations: {id: {stid, lat, lon, stnm}}. Returns the list of ids written."""
    os.makedirs(cache, exist_ok=True)
    tag = f"{date_ymd}{hh:02d}_"
    for f in os.listdir(cache):                   # drop earlier runs
        if not f.startswith(tag):
            os.remove(os.path.join(cache, f))
    paths = [os.path.join(cache, f"{tag}{f:03d}.grib2") for f in hours]

    t0 = time.time()
    print(f"downloading {len(hours)} forecast hours...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(lambda job: fetch(date_ymd, hh, *job), zip(hours, paths)))
    print(f"downloaded {sum(map(os.path.getsize, paths))/1e9:.1f} GB "
          f"in {time.time()-t0:.0f}s", flush=True)

    sids = list(stations)
    t0 = time.time()
    iys, ixs, angle = locate(paths[0], [stations[s]["lat"] for s in sids],
                             [stations[s]["lon"] for s in sids], shortName="sp")
    with ProcessPoolExecutor(max_workers=workers, mp_context=_SPAWN) as ex:
        data = list(ex.map(_read_hour, [(f, p, iys, ixs, angle)
                                        for f, p in zip(hours, paths)]))
        rain = np.array(hourly_rain([d[2] for d in data]))
        iso = {r: np.array([d[0][r] for d in data]) for r in ISO.values()}
        sfc = {k: np.array([d[1][k] for d in data]) for k in SFC}
        print(f"read {len(hours)} hours in {time.time()-t0:.0f}s", flush=True)

        os.makedirs(outdir, exist_ok=True)
        t0 = time.time()
        cycle_dt = pd.Timestamp(f"{date_ymd} {hh:02d}:00")
        jobs = [(sid, stations[sid], hours, cycle_dt, {r: a[:, :, i] for r, a in iso.items()},
                 {k: a[:, i] for k, a in sfc.items()}, rain[:, i], outdir)
                for i, sid in enumerate(sids)]
        written = []
        for sid, err in ex.map(_write_job, jobs):
            if err:
                print(f"  !! {sid} failed: {err}", flush=True)
            else:
                written.append(sid)
    print(f"wrote {len(written)}/{len(sids)} stations in {time.time()-t0:.0f}s", flush=True)
    return written


def _write_job(job):
    try:
        _write_station(*job)
        return job[0], None
    except Exception as e:
        return job[0], f"{type(e).__name__}: {e}"


def _write_station(sid, st, hours, cycle_dt, iso, sfc, rain, outdir):
    # BUFKIT needs the same number of levels at every forecast hour, so keep only
    # levels that stay above ground for the whole run
    keep = [l for l in LEVELS if l < sfc["sp"].min() / 100.0 - 0.1]
    selv = float(sfc["orog"][0])
    td = dewpoint_from_relative_humidity(
        iso["T"] * units.kelvin, np.maximum(iso["RH"], 1.0) * units.percent).m_as("kelvin")
    iso = {**iso, "DPD": np.maximum(iso["T"] - td, 0.0)}

    soundings, rows = [], []
    for k, fff in enumerate(hours):
        s = {n: a[k] for n, a in sfc.items()}
        psfc = s["sp"] / 100.0
        pts = {r: dict(zip(LEVELS, iso[r][k])) for r in ("T", "DPD", "U", "V", "GH", "W")}
        soundings.append(build_sounding(
            pts, fff, cycle_dt, st["stid"], st["stnm"], st["lat"], st["lon"],
            {"psfc": psfc, "t2k": s["2t"], "td2k": s["2d"], "u10": s["10u"],
             "v10": s["10v"], "hgt": selv}, keep))

        row = {p: np.nan for p in SFC_PARAMS}
        row["STN"] = st["stnm"]
        row["TIME"] = (cycle_dt + pd.Timedelta(hours=fff)).to_pydatetime()
        row["T2MS"], row["TD2M"] = s["2t"] - 273.15, s["2d"] - 273.15
        row["UWND"], row["VWND"] = s["10u"], s["10v"]
        row["PMSL"], row["PRES"] = s["prmsl"] / 100.0, psfc
        row["P01M"] = rain[k]
        for col, name in (("WXTR", "crain"), ("WXTS", "csnow"),
                          ("WXTZ", "cfrzr"), ("WXTP", "cicep")):
            row[col] = 1.0 if s[name] >= 0.5 else 0.0
        # present weather symbol (999 = none); BUFKIT shows an error if it is missing
        row["WSYM"] = (66.0 if row["WXTZ"] else 79.0 if row["WXTP"]
                       else 70.0 if row["WXTS"] else 60.0 if row["WXTR"] else 999.0)
        rows.append(row)

    bf = BufkitFile(snparm=SNPARM, stnprm=STNPRM, soundings=soundings,
                    surface=pd.DataFrame(rows, columns=["STN", "TIME"] + SFC_PARAMS))
    write_buf(bf, os.path.join(outdir, f"wnam_{sid}.buf"), surface_param_order=SFC_PARAMS)
