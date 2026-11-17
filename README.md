# River ice vs open water from USGS webcams

Connor's ISEF 2027 project (Earth & Environmental Sciences). AI-assisted code is marked in each file and
logged in `ai_log.md`; the lab notebook is `notebook.md`; the plan is `docs/plan.md`.

## Setup (Windows, PowerShell)
```
py install 3.12-64
py -V:3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```
Put the USGS key in a git-ignored `.env` file (`USGS_API_KEY=...`, see `.env.example`), then check it:
`.venv\Scripts\python.exe src\check_api_key.py --ping`

## Run order (from the `src` folder, with `..\.venv\Scripts\python.exe`)
Every download is cached in `data/raw/cache/`, so re-running costs no requests.

| # | Script | Reads | Writes |
|---|---|---|---|
| 1 | `fetch_cameras.py` | NIMS `/cameras` | `data/interim/cameras_cold.csv` |
| 2 | `fetch_field_measurements.py` | OGC field-measurements | `data/interim/field_measurements_raw.csv` |
| 3 | `fetch_site_records.py` | OGC field-measurements (camera gages, all conditions) | `data/interim/site_records.csv` (needed for the conflict check) |
| 4 | `build_visits.py` | 1–3 | `data/interim/visits.csv`, `visits_at_cameras.csv` (Gate G1a count) |
| 5 | `pair_images.py --download` | 4, S3 | `data/processed/manifest.csv`, `data/raw/images/` |
| 6 | `qc_images.py --manifest manifest.csv` | 5 | `manifest_qc.csv`, `data/processed/images_crop100/` |
| 7 | `check_overlay_crop.py --manifest manifest.csv --where top` and `--where bottom` | 6 | crop-check pages to inspect by eye (top and bottom overlays) |
| 8 | `make_splits.py` | 6, `results/locked_groups.csv` | `results/splits.csv` (the lock is read, never recomputed) |
| 9 | `fetch_weather.py` | 6, IEM | `data/interim/gage_stations.csv`, `weather_daily.csv` |
| 10 | `compute_fdd.py` | 6, 9 | `data/interim/visit_fdd.csv` |
| 11 | `baselines.py` | 8, 10 | `results/oof_baselines.csv`, `baselines_dev.csv` |
| 12 | `package_for_colab.py` | 8, 10, 11 | `data/processed/colab_phase2_small.zip` (dev rows only) |
| 13 | `build_colab_notebook.py` | — | `notebooks/phase2_colab.ipynb` → run on Colab (T4), unzip its download into `results/colab_phase2/` |
| 14 | `run_probes_local.py` (optional) | 12 | laptop CPU re-run of the frozen probes as a cross-check |
| 15 | `analyze_phase2.py` | 11, 13 | `results/phase2_comparison.csv`, `phase2_paired.csv`, `phase2_lpft_seeds.csv` |

Label check (Gate G1b): `make_contact_sheet.py --manifest <manifest> --seed <n>` then fill
`verdicts_<checker>.csv` and run `compare_check.py --checker <name> --dir <folder it printed>`.

## Locked test set
`results/locked_groups.csv` fixes which gage groups are the final test set and which dev fold each other
group is in. It is created once and must not be edited; the test groups are scored only once, at the end
(Phase 3). The Colab package contains dev rows only.
