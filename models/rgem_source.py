"""Where RGEM lives on the Canadian datamart and how to download it.

Standard library only, so the scheduled "anything new?" check can run without
installing anything.
"""
from __future__ import annotations

import os
import re
import socket
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

# urlretrieve has no timeout of its own; a stalled connection would hang the run
socket.setdefaulttimeout(60)

DDROOT = "https://dd.weather.gc.ca"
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
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            return r.read().decode("latin1")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return ""
        raise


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


def fetch(args):
    """Download one file to cache (skip if a *valid* copy is present). args=(url, dest).
    Downloads to a temp file and validates the GRIB trailer before renaming into place,
    so an interrupted download can never be cached as a good grid. A pre-existing but
    corrupt cache file is dropped and re-fetched (self-heals truncated downloads)."""
    u, dest = args
    if os.path.exists(dest):
        if _grib_ok(dest):
            return dest, None
        try:
            os.remove(dest)  # truncated/garbage — re-download
        except OSError:
            pass
    tmp = dest + ".part"
    last = "fail"
    for _ in range(3):  # retry timeouts and truncated downloads
        try:
            urllib.request.urlretrieve(u, tmp)
            if _grib_ok(tmp):
                os.replace(tmp, dest)  # atomic
                return dest, None
            last = "TruncatedDownload: GRIB trailer missing"
        except urllib.error.HTTPError as e:  # 404 etc. - retrying won't help
            _drop(tmp)
            return dest, f"HTTPError: {e}"
        except Exception as e:  # timeout, reset connection
            last = f"{type(e).__name__}: {e}"
        _drop(tmp)
    return dest, last


def _drop(path):
    try:
        os.remove(path)
    except OSError:
        pass
