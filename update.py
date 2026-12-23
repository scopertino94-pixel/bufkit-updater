"""Build one model run, check the files, and publish them.

    python update.py rgem 2026122212 [--publish] [--limit 5]
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import sys
from datetime import datetime, timezone

import numpy as np

from bufkit.parser import parse
from check import ROOT, load_settings, load_stations


def problems(path, nhours, cycle):
    """Reasons BUFKIT would choke on this file (empty list = good)."""
    with open(path, "rb") as fh:
        raw = fh.read()
    out = []
    if raw.count(b"\n") != raw.count(b"\r\n"):
        out.append("line endings are not CRLF")
    bf = parse(path)
    if len(bf.soundings) != nhours:
        return out + [f"{len(bf.soundings)} forecast hours, expected {nhours}"]
    if bf.soundings[0].valid_time.strftime("%Y%m%d%H") != cycle:
        out.append(f"starts at {bf.soundings[0].valid_time}, expected {cycle}")
    if len({len(s.levels) for s in bf.soundings}) != 1:
        out.append("level count changes between hours")
    for s in bf.soundings:
        lv = s.levels
        if not np.isfinite(lv.to_numpy(dtype=float)).all():
            out.append(f"missing values at {s.valid_time}")
        elif (lv.DWPC > lv.TMWC + 0.02).any() or (lv.TMWC > lv.TMPC + 0.02).any():
            out.append(f"dewpoint/wet bulb above temperature at {s.valid_time}")
        elif not (np.diff(lv.PRES) < 0).all():
            out.append(f"pressure out of order at {s.valid_time}")
        if out:
            break
    if not np.isfinite([s.derived.get("CAPE", np.nan) for s in bf.soundings]).any():
        out.append("no CAPE at any hour")
    return out


def publish(model, cfg, outdir, stations, cycle):
    from huggingface_hub import HfApi
    api = HfApi()                                   # reads HF_TOKEN
    repo, kind = cfg["dataset"], "dataset"
    private = cfg["access"] == "private"
    if not api.repo_exists(repo, repo_type=kind):
        api.create_repo(repo, repo_type=kind, private=private)
    elif api.repo_info(repo, repo_type=kind).private != private:
        api.update_repo_settings(repo, repo_type=kind, private=private)
        print(f"{repo} is now {cfg['access']}", flush=True)

    # stations taken out of settings.toml also come off the download site
    wanted = {f"{model}_{s}.buf" for s in stations}
    old = [f for f in api.list_repo_files(repo, repo_type=kind)
           if f.startswith(f"{model}_") and f.endswith(".buf") and f not in wanted]
    print(f"uploading {cycle}Z to Hugging Face ({repo})...", flush=True)
    api.upload_folder(folder_path=outdir, repo_id=repo, repo_type=kind,
                      allow_patterns=[f"{model}_*.buf", "status.json"],
                      delete_patterns=old or None,
                      commit_message=f"{model.upper()} {cycle}Z")
    # keep one copy only; old runs have no value and would pile up
    api.super_squash_history(repo_id=repo, repo_type=kind)
    print(f"published {cycle}Z to {repo}", flush=True)


def copy_to(folder, outdir):
    """Put the .buf files in a BUFKIT Data folder, each swapped in whole so BUFKIT
    never reads a half-copied file."""
    failed = []
    names = [f for f in os.listdir(outdir) if f.endswith(".buf")]
    for name in names:
        dst = os.path.join(folder, name)
        try:
            shutil.copyfile(os.path.join(outdir, name), dst + ".tmp")
            os.replace(dst + ".tmp", dst)
        except OSError as e:                      # open in BUFKIT, most likely
            failed.append(f"{name} ({e.strerror})")
    print(f"copied {len(names) - len(failed)}/{len(names)} files to {folder}", flush=True)
    if failed:
        print("  not copied:", ", ".join(failed), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("cycle", help="YYYYMMDDHH")
    ap.add_argument("--publish", action="store_true")
    ap.add_argument("--copy-to", help="also copy the files into this BUFKIT Data folder")
    ap.add_argument("--limit", type=int, help="first N stations only (testing)")
    ap.add_argument("--last-hour", type=int, help="override settings.toml (testing)")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    if a.publish and (a.limit or a.last_hour):
        sys.exit("test runs (--limit / --last-hour) can't be published")

    cfg = load_settings(a.model)
    stations = load_stations(cfg)
    if a.limit:
        stations = dict(list(stations.items())[:a.limit])
    step = importlib.import_module(f"models.{a.model}_source").STEP
    hours = list(range(0, (a.last_hour or cfg["last_hour"]) + 1, step))
    outdir = os.path.join(ROOT, "out", a.model)
    os.makedirs(outdir, exist_ok=True)
    for f in os.listdir(outdir):
        os.remove(os.path.join(outdir, f))

    print(f"{a.model.upper()} {a.cycle}Z: {len(stations)} stations, "
          f"hours 0-{hours[-1]}", flush=True)
    model = importlib.import_module(f"models.{a.model}")
    written = model.build(a.cycle[:8], int(a.cycle[8:]), stations, hours, outdir,
                          os.path.join(ROOT, "cache", a.model), a.workers)

    bad = [s for s in stations if s not in written]
    for sid in written:
        path = os.path.join(outdir, f"{a.model}_{sid}.buf")
        why = problems(path, len(hours), a.cycle)
        if why:
            print(f"  !! {sid} rejected: {'; '.join(why)}", flush=True)
            os.remove(path)
            bad.append(sid)
    good = len(stations) - len(bad)
    print(f"{good}/{len(stations)} files passed the checks", flush=True)
    if good < 0.95 * len(stations):
        sys.exit("too many bad files, nothing published; the last good run stays up")

    with open(os.path.join(outdir, "status.json"), "w") as fh:
        json.dump({"model": a.model.upper(), "run": a.cycle, "stations": good,
                   "failed": bad, "last_hour": hours[-1],
                   "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")},
                  fh, indent=2)
    if a.copy_to:
        copy_to(a.copy_to, outdir)
    if a.publish:
        publish(a.model, cfg, outdir, stations, a.cycle)


if __name__ == "__main__":
    main()
