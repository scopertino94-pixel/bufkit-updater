"""Where WNAM (WOOF-NAM, the NAM 12 km re-run by Recast Systems) lives and how to
download it. Standard library only, so the scheduled check needs no installs.
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

from models.net import get

HOST = "woof-nam.recastsystems.com"
LAST_HOUR = 84
STEP = 1                                  # hours between forecast times

LEVELS = list(range(1000, 49, -25))       # hPa
_ISO = {"TMP", "RH", "HGT", "UGRD", "VGRD", "VVEL"}
_ISO_LEVELS = {f"{l} mb" for l in LEVELS}
_SFC = {("TMP", "2 m above ground"), ("DPT", "2 m above ground"),
        ("UGRD", "10 m above ground"), ("VGRD", "10 m above ground"),
        ("PRES", "surface"), ("HGT", "surface"), ("PRMSL", "mean sea level"),
        ("APCP", "surface"), ("CSNOW", "surface"), ("CICEP", "surface"),
        ("CFRZR", "surface"), ("CRAIN", "surface")}


def path_for(date_ymd, hh, fff):
    return (f"/woof-nam/12km/{date_ymd}/{hh:02d}z/"
            f"woof-nam.t{hh:02d}z.awphys{fff:02d}.tm00.grib2")


def _try(path, method="GET", headers=None, ok=(200,), timeout=60):
    """Request with retries. Returns the body, or None for a 404."""
    last = None
    for _ in range(4):
        try:
            status, body = get(HOST, path, method, headers, timeout)
        except Exception as e:                    # timeout, reset, cut short
            last = f"{type(e).__name__}: {e}"
            continue
        if status in ok:
            return body
        if status == 404:
            return None
        last = f"HTTP {status}"
    raise RuntimeError(f"{path}: {last}")


def latest_cycle(runs=(0, 6, 12, 18)):
    """Newest run, out of the wanted run hours, with its last forecast hour posted.
    Returns (YYYYMMDD, HH) or None."""
    now = datetime.now(timezone.utc)
    for back in (0, 1):
        d = (now - timedelta(days=back)).strftime("%Y%m%d")
        for hh in sorted(runs, reverse=True):
            if back == 0 and hh > now.hour:
                continue
            last = path_for(d, hh, LAST_HOUR)
            if all(_try(p, "HEAD") is not None for p in (last, last + ".idx")):
                return d, hh
    return None


def _wanted_ranges(idx):
    """Byte ranges of the fields we use, neighbours joined. The end is None for the
    last record in the file."""
    recs = [line.split(":") for line in idx.strip().splitlines()]
    starts = [int(r[1]) for r in recs] + [None]
    out = []
    for i, r in enumerate(recs):
        var, lvl = r[3], r[4]
        if not ((var in _ISO and lvl in _ISO_LEVELS) or (var, lvl) in _SFC):
            continue
        a, b = starts[i], starts[i + 1]
        if out and out[-1][1] == a:
            out[-1][1] = b
        else:
            out.append([a, b])
    return out


def fetch(date_ymd, hh, fff, dest):
    """Download just the needed fields of one forecast hour (about 45 MB of 77)."""
    if os.path.exists(dest):
        return
    path = path_for(date_ymd, hh, fff)
    idx = _try(path + ".idx")
    if idx is None:
        raise RuntimeError(f"{path}.idx is not there")
    with open(dest + ".part", "wb") as fh:
        for a, b in _wanted_ranges(idx.decode()):
            want = f"bytes={a}-{'' if b is None else b - 1}"
            body = _try(path, headers={"Range": want}, ok=(206,))
            if (body is None or body[:4] != b"GRIB" or body[-4:] != b"7777"
                    or (b is not None and len(body) != b - a)):
                raise RuntimeError(f"{path}: bad download for {want}")
            fh.write(body)
    os.replace(dest + ".part", dest)
