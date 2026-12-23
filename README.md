# BUFKIT updater

Builds BUFKIT `.buf` profiles from model data on a schedule and publishes them to
Hugging Face, where the BUFKIT download scripts pick them up. Runs on GitHub, so no
PC has to be on.

| Model | Runs | Forecast | Files |
|---|---|---|---|
| RGEM (Canadian 10 km) | 00/06/12/18Z | 0-84 h, every 3 h | [rgem-bufkit](https://huggingface.co/datasets/scopertino/rgem-bufkit) |
| WNAM (WOOF-NAM 12 km) | 00/06/12/18Z | 0-84 h, hourly | [wnam-bufkit](https://huggingface.co/datasets/scopertino/wnam-bufkit) |

RGEM finishes posting about 3h10m after the run time, WNAM about 4h15m. Files follow
shortly after.

## Changing things

| To change | Edit |
|---|---|
| Which runs, how far out, which stations, pause it, public/private files | `settings.toml` |
| Add a station (`stid`, `lat`, `lon`, WMO number) | `stations.json` |
| What time it checks for new data | `cron` lines in `.github/workflows/rgem.yml` or `wnam.yml` |

Open the file on GitHub, click the pencil, edit, commit. The next run uses it.

## Running it by hand

Actions tab > RGEM or WNAM > Run workflow. Tick **force** to rebuild a run that is already
up. Untick **publish** for a test; the files are attached to the run page instead.

On a PC:

    pip install -r requirements.txt
    python by_hand.py rgem --bufkit "C:\Program Files (x86)\BUFKIT\Data"

Builds the newest run if it isn't online yet, copies it into BUFKIT and publishes it.
If it is already online, those files are downloaded into BUFKIT instead.
Same for `wnam`. Leave off `--bufkit` to skip the copy, add `--no-publish` to keep it
on the PC. Files also land in `out/rgem`.

## Setup

Each model needs a repository secret holding a Hugging Face token with write access
to its dataset: `HF_TOKEN` for RGEM, `HF_TOKEN_WNAM` for WNAM. Settings > Secrets and
variables > Actions. A model without its secret is skipped.

## If it breaks

GitHub emails the repo owner when a run fails. Nothing is published unless every
grid downloaded and at least 95% of stations pass the checks in `update.py`, so the
last good run stays up. GitHub also pauses the schedule after 60 days with no
changes to the repo; it emails first, and one click on the Actions tab turns it
back on.

## BUFKIT file rules

BUFKIT crashes or refuses the file if any of these are broken:

- Windows line endings
- `STIM` counts up 0, 1, 2...
- first level is the surface, same number of levels at every hour
- dewpoint <= wet bulb <= temperature at every level
- winds are true-north relative (RGEM and WNAM ship grid-relative winds)
- cloud, omega and `WSYM` columns are never left missing
- `LCLT` in Kelvin; `LFCT` and `EQLV` both present or both missing
- the model can't be named `RDPS` (reserved in BUFKIT)

Data: Environment and Climate Change Canada, MSC Datamart; WOOF-NAM by Recast Systems
(CC BY 4.0).
