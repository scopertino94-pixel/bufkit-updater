"""Is there a new model run to build? Standard library only, takes a few seconds.

    python check.py rgem [--force]

Compares the newest complete run on the datamart with the run already published.
The published run is read out of one of the .buf files, so runs done by hand from
a PC count too. Writes needed= and cycle= for the GitHub workflow.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import sys
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))


def load_settings(model):
    with open(os.path.join(ROOT, "settings.toml"), "rb") as fh:
        cfg = tomllib.load(fh)[model]
    if not cfg["runs"] or not set(cfg["runs"]) <= {0, 6, 12, 18}:
        sys.exit("settings.toml: runs must be picked from 0, 6, 12, 18")
    if cfg["last_hour"] not in range(24, 85, 3):
        sys.exit("settings.toml: last_hour must be a multiple of 3 from 24 to 84")
    if cfg["access"] not in ("public", "private"):
        sys.exit('settings.toml: access must be "public" or "private"')
    return cfg


def load_stations(cfg):
    with open(os.path.join(ROOT, "stations.json"), encoding="utf-8") as fh:
        everything = json.load(fh)
    if cfg["stations"] == "all":
        return everything
    unknown = [s for s in cfg["stations"] if s not in everything]
    if unknown or not cfg["stations"]:
        sys.exit(f"settings.toml: stations not in stations.json: {unknown or 'empty list'}")
    return {s: everything[s] for s in cfg["stations"]}


def published_cycle(model, dataset, station):
    """YYYYMMDDHH of the file people are downloading now, or None if there isn't one."""
    name = urllib.parse.quote(f"{model}_{station}.buf")
    req = urllib.request.Request(
        f"https://huggingface.co/datasets/{dataset}/resolve/main/{name}")
    if os.environ.get("HF_TOKEN"):
        # unredirected: the token must not follow the redirect to the file server
        req.add_unredirected_header("Authorization", f"Bearer {os.environ['HF_TOKEN']}")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                head = r.read(2000).decode("latin1")
            break
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code in (401, 403) or attempt == 3:
                raise
        except OSError:
            if attempt == 3:
                raise
        time.sleep(5)
    m = re.search(r"TIME = (\d{6})/(\d\d)", head)
    return f"20{m[1]}{m[2]}" if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--force", action="store_true", help="build even if already published")
    a = ap.parse_args()
    cfg = load_settings(a.model)
    stations = load_stations(cfg)

    needed, cycle = False, ""
    if not cfg["enabled"] and not a.force:
        print(f"{a.model} is paused in settings.toml")
    else:
        source = importlib.import_module(f"models.{a.model}_source")
        found = source.latest_cycle(cfg["runs"])
        if found is None:
            print("no complete run on the datamart")
        else:
            cycle = f"{found[0]}{found[1]:02d}"
            have = published_cycle(a.model, cfg["dataset"], next(iter(stations)))
            needed = a.force or have is None or cycle > have
            print(f"newest run {cycle}Z, published {have}Z -> "
                  f"{'build' if needed else 'nothing to do'}")
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as fh:
            fh.write(f"needed={str(needed).lower()}\ncycle={cycle}\n")


if __name__ == "__main__":
    main()
