"""Run a model from a PC instead of waiting for GitHub.

    python by_hand.py rgem --bufkit "C:\\Program Files (x86)\\BUFKIT\\Data"

Builds the newest run if it isn't online yet, copies the files into BUFKIT and
publishes them. If it is already online, those files are downloaded into BUFKIT
instead of being built again. Same code and settings.toml as the scheduled runs, except it also
works while a model is paused.
"""
from __future__ import annotations

import argparse
import filecmp
import importlib
import os
import subprocess
import sys
import tempfile
import time

from check import ROOT, load_settings, load_stations, published_cycle


def banner(*lines):
    print("\n" + "=" * 70, *("  " + s for s in lines), "=" * 70, sep="\n", flush=True)


def confirm(model, dataset, station, cycle):
    """Read a file back from Hugging Face to be sure the run is really up."""
    for _ in range(6):
        try:
            have = published_cycle(model, dataset, station)
        except Exception:                          # no answer, try again
            have = None
        if have and have >= cycle:
            return True
        time.sleep(5)
    return False


def fill_bufkit(model, dataset, folder):
    """Download the published files into BUFKIT. Returns (files in place, files online)."""
    from huggingface_hub import snapshot_download
    from update import copy_to
    print("Already online, downloading those files into BUFKIT...", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        snapshot_download(dataset, repo_type="dataset", local_dir=tmp,
                          allow_patterns=f"{model}_*.buf")
        names = [f for f in os.listdir(tmp) if f.endswith(".buf")]
        copy_to(folder, tmp)
        good, _, _ = filecmp.cmpfiles(tmp, folder, names, shallow=False)
        return len(good), len(names)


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
    name, station = a.model.upper(), next(iter(load_stations(cfg)))
    link = f"https://huggingface.co/datasets/{cfg['dataset']}"
    have = published_cycle(a.model, cfg["dataset"], station)
    if have and cycle <= have and not a.force:
        lines = [f"ALREADY PUBLISHED: {name} {have}Z is on Hugging Face.",
                 "That is the newest run, so there was nothing to build."]
        good = total = 0
        if a.bufkit:
            try:
                good, total = fill_bufkit(a.model, cfg["dataset"], a.bufkit)
            except Exception as e:
                print(f"download failed: {e}", flush=True)
            lines.append(f"BUFKIT FOLDER: {good} of {total} files are in place."
                         if total else "BUFKIT FOLDER: NOT UPDATED, the download failed.")
        if not a.bufkit or not total or good < total:
            lines.append(f"Run \"WW Bufkit {name}.pl\" to download it.")
        banner(*lines, link)
        sys.exit(1 if a.bufkit and (not total or good < total) else 0)

    cmd = [sys.executable, "-u", os.path.join(ROOT, "update.py"), a.model, cycle,
           "--workers", str(a.workers)]
    if a.bufkit:
        cmd += ["--copy-to", a.bufkit]
    if not a.no_publish:
        cmd.append("--publish")
    code = subprocess.call(cmd)
    if code:
        banner(f"NOT PUBLISHED: {name} {cycle}Z failed. See the messages above.",
               f"Hugging Face still has {have or 'no'}{'Z' if have else ' run'}.")
    elif a.no_publish:
        banner(f"NOT PUBLISHED: {name} {cycle}Z was built for this PC only.")
    elif confirm(a.model, cfg["dataset"], station, cycle):
        banner(f"PUBLISHED: {name} {cycle}Z is live on Hugging Face.", link)
    else:
        banner(f"CHECK THIS: {name} {cycle}Z was uploaded, but Hugging Face isn't",
               "showing it yet. Look at the page in a few minutes.", link)
        code = 1
    sys.exit(code)


if __name__ == "__main__":
    main()
