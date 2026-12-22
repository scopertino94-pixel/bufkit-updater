"""Run a model from a PC instead of waiting for GitHub.

    python by_hand.py rgem --bufkit "C:\\Program Files (x86)\\BUFKIT\\Data"

Builds the newest run if it isn't online yet, copies the files into BUFKIT and
publishes them. Same code and settings.toml as the scheduled runs, except it also
works while a model is paused.
"""
from __future__ import annotations

import argparse
import importlib
import os
import subprocess
import sys

from check import ROOT, load_settings, load_stations, published_cycle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--bufkit", help="BUFKIT Data folder to copy the files into")
    ap.add_argument("--force", action="store_true", help="rebuild a run that is already online")
    ap.add_argument("--no-publish", action="store_true", help="this PC only")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()

    cfg = load_settings(a.model)
    found = importlib.import_module(f"models.{a.model}_source").latest_cycle(cfg["runs"])
    if found is None:
        sys.exit("No complete run is available yet. Try again later.")
    cycle = f"{found[0]}{found[1]:02d}"
    have = published_cycle(a.model, cfg["dataset"], next(iter(load_stations(cfg))))
    if have and cycle <= have and not a.force:
        print(f"The newest run ({cycle}Z) is already online, so there is nothing to build.\n"
              f"Run \"WW Bufkit {a.model.upper()}.pl\" to download it.")
        return

    cmd = [sys.executable, "-u", os.path.join(ROOT, "update.py"), a.model, cycle,
           "--workers", str(a.workers)]
    if a.bufkit:
        cmd += ["--copy-to", a.bufkit]
    if not a.no_publish:
        cmd.append("--publish")
    sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
