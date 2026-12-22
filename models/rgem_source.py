"""Where RGEM lives on the Canadian datamart and how to download it.

Standard library only, so the scheduled "anything new?" check can run without
installing anything.
"""
from __future__ import annotations

import http.client
import os
import re
import threading
from datetime import datetime, timedelta, timezone

MAIN = "dd.weather.gc.ca"
BACKUP = "hpfx.collab.science.gc.ca"      # same files, separate server
DDROOT = f"https://{MAIN}"
GRID = "RLatLon0.09"
LAST_HOUR = 84

# isobaric levels (hPa) to pull. RDPS publishes 33 levels (1..1015); we take the
# 28 from 50 hPa down, which matches HRDPS and fills the jet/tropopause gaps that
# the original 24-level set skipped (175/225/275). Above 50 hPa is deep strat, of
# no sounding value. T/Td/wind/height exist at all of these; omega only at 4 (filled).
LEVELS = [1015, 1000, 985, 970, 950, 925, 900, 875, 850, 800, 750, 700, 650,
          600, 550, 500, 450, 400, 350, 300, 275, 250, 225, 200, 175, 150, 100, 50]

# isobaric filename-var -> role key
ISBL_VARS = {"AirTemp": "T", "DewPointDepression": "DPD", "WindU": "U",
             "WindV": "V", "GeopotentialHeight": "GH", "VerticalVelocity": "W"}

# vertical velocity is only published at these levels
OMEGA_LEVELS = (850, 700, 500, 250)

SURFACE_FIELDS = [("AirTemp", "AGL-2m"), ("DewPoint", "AGL-2m"),
                  ("WindU", "AGL-10m"), ("WindV", "AGL-10m"),
                  ("Pressure", "MSL"), ("Pressure", "Sfc"),
                  ("GeopotentialHeight", "Sfc"), ("PrecipRate", "Sfc"),
                  ("Rain-Accum3h", "Sfc"), ("Snow-Accum3h", "Sfc"),
                  ("FreezingRain-Accum3h", "Sfc"), ("IcePellets-Accum3h", "Sfc")]


def fname(date_ymd, hh, var, lvl, fff):
    return f"{date_ymd}T{hh:02d}Z_MSC_RDPS_{var}_{lvl}_{GRID}_PT{fff:03d}H.grib2"


def hour_dir(date_ymd, hh, fff):
    return f"{DDROOT}/{date_ymd}/WXO-DD/model_rdps/10km/{hh:02d}/{fff:03d}/"


def url_for(date_ymd, hh, var, lvl, fff):
    return hour_dir(date_ymd, hh, fff) + fname(date_ymd, hh, var, lvl, fff)


def fields_for(fff):
    """(var, level) of every grid that should exist at this forecast hour."""
    out = [(var, f"IsbL-{l:04d}") for var in ISBL_VARS for l in LEVELS
           if var != "VerticalVelocity" or l in OMEGA_LEVELS]
    for var, lvl in SURFACE_FIELDS:
        if var == "GeopotentialHeight" and fff != 0:      # terrain: hour 0 only
            continue
        if ("Accum" in var or var == "PrecipRate") and fff == 0:
            continue
        out.append((var, lvl))
    return out


def _listing(url):
    """Directory page, or "" if the directory isn't there."""
    path = url.removeprefix(DDROOT)
    last = None
    for host in (MAIN, BACKUP) * 3:
        try:
            status, body = _get(host, path)
        except Exception as e:
            last = f"{host}: {type(e).__name__}: {e}"
            continue
        if status == 200:
            return body.decode("latin1")
        if status == 404:
            return ""
        last = f"{host}: HTTP {status}"
    raise RuntimeError(f"can't reach the datamart ({last})")


def latest_cycle(runs=(0, 6, 12, 18)):
    """Newest run, out of the wanted run hours, whose last forecast hour is fully
    posted. The last hour takes about 10 minutes to fill in, so every file is
    checked, not just one. Returns (YYYYMMDD, HH) or None."""
    now = datetime.now(timezone.utc)
    for back in (0, 1):
        d = (now - timedelta(days=back)).strftime("%Y%m%d")
        for hh in sorted(runs, reverse=True):
            if back == 0 and hh > now.hour:
                continue
            have = set(re.findall(r'href="([^"]+\.grib2)"', _listing(hour_dir(d, hh, LAST_HOUR))))
            if have and all(fname(d, hh, v, l, LAST_HOUR) in have
                            for v, l in fields_for(LAST_HOUR)):
                return d, hh
    return None


def _grib_ok(path):
    """A complete GRIB2 message starts with 'GRIB' and ends with '7777'. A dropped
    connection leaves a nonzero-but-truncated file that fails this check."""
    try:
        if os.path.getsize(path) < 8:
            return False
        with open(path, "rb") as fh:
            if fh.read(4) != b"GRIB":
                return False
            fh.seek(-4, 2)
            return fh.read(4) == b"7777"
    except OSError:
        return False


_local = threading.local()


def _get(host, path):
    """One GET over this thread's open connection. The servers throttle new
    connections, so opening one per file is about 10x slower."""
    conns = _local.__dict__.setdefault("conns", {})
    try:
        c = conns.get(host)
        if c is None:
            c = conns[host] = http.client.HTTPSConnection(host, timeout=20)
        c.request("GET", path)
        r = c.getresponse()
        return r.status, r.read()
    except Exception:
        conns.pop(host).close()
        raise


def fetch(args):
    """Download one grid, unless a good copy is already there. args = (url, dest).
    Only complete files are kept. Returns (dest, error or None)."""
    url, dest = args
    if os.path.exists(dest):
        if _grib_ok(dest):
            return dest, None
        os.remove(dest)
    path = url.removeprefix(DDROOT)
    last = None
    for host in (MAIN, BACKUP, MAIN, BACKUP):
        try:
            status, body = _get(host, path)
        except Exception as e:                    # timeout, reset, cut short
            last = f"{type(e).__name__}: {e}"
            continue
        if status == 200 and body[:4] == b"GRIB" and body[-4:] == b"7777":
            with open(dest + ".part", "wb") as fh:
                fh.write(body)
            os.replace(dest + ".part", dest)
            return dest, None
        last = f"HTTP {status}, {len(body)} bytes"
    return dest, last
