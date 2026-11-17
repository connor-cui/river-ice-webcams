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
| 12 | `package_for_colab.py` | 8, 10, 11 | `data/processed/colab_phase2_small.zip` (tables + code, dev rows only; for Colab) and `colab_phase2.zip` (same + cropped dev images; for the laptop) |
| 13 | `run_probes_local.py` | `colab_phase2.zip` | frozen ResNet-18 / DINOv2 probes + image+FDD fusion on the laptop CPU → `results/oof_probe_local.csv` |
| 14 | `build_colab_notebook.py` | — | `notebooks/phase2_colab.ipynb`: upload it and `colab_phase2_small.zip` to Colab (T4); it trains LP-FT ResNet-18, one seed per cell; download each `oof_lpft_seed{0,1,2}.csv` (Files panel → right-click → Download) into `results/colab_phase2_v3/` |
| 15 | `analyze_phase2.py` | 11, 13, 14 | `results/phase2_comparison.csv`, `phase2_paired.csv`, `phase2_lpft_seeds.csv`, `phase2_per_month.csv`, `phase2_confusion.csv` |

**Phase 3** (protocol frozen first: `docs/phase3_protocol.md`; background: `reports/Phase 3 test design.md`)

| Step | Script | Needs | Makes |
|---|---|---|---|
| 16 | `phase3_dev_checks.py` | 13 | dev only: leakage demo, site-ID probe, across-winter checks → `results/phase3_leakage.csv`, `phase3_site_id.csv`, `phase3_temporal.csv` |
| 17 | `score_test.py predict` | 13 | every logistic-regression candidate refit on all dev → `results/phase3_test_predictions_lr.csv` (no metrics); `data/processed/colab_phase3_small.zip` (test keys **without labels**) |
| 18 | Colab: `notebooks/phase3_lpft_run.py` then `notebooks/phase3_shortcut_run.py` | 17 | upload both scripts + the zip via the Files panel; `exec(open('/content/phase3_lpft_run.py').read()); [run_seed(s) for s in (0,1,2)]`, then `exec(open('/content/phase3_shortcut_run.py').read())`; download the single `phase3_shortcut_outputs.zip` (also holds the LP-FT test predictions). The same steps as a notebook: `build_colab_phase3.py` → `notebooks/phase3_lpft_test.ipynb` |
| 19 | (eye check) | 18 | look at `results/phase3_shortcut/mask_sheet_*.jpg`; record accept/reject per camera in `results/phase3_mask_review.csv` |
| 20 | `analyze_shortcuts.py` | 18, 19 | shortcut tests + the protocol's decision rule → `results/phase3_shortcut_summary.csv`, `_swaps.csv`, `_gradcam.csv` |
| 21 | `score_test.py score` | 17, 18 | **runs once** (writes `results/phase3_test_SCORED.txt`; refuses afterwards) → `results/phase3_test_results.csv`, `_paired.csv`, `_lpft_seeds.csv`, `_per_month.csv`, `_per_site.csv`, `_predictions_all.csv` |
| 22 | `make_figures.py` | 16, 20, 21 | `figures/fig_leakage.png`, `fig_dev_vs_test.png`, `fig_shortcut.png`, `fig_examples.png` |

Checks: `verify_pipeline.py --stage all` tests every stage's outputs (49 checks: 35 for Phases 1–2, 14 for Phase 3) and should be run after any change.
`camera_overview.py` makes one-photo-per-camera sheets to confirm by eye that every camera shows the river.
Superseded first-round files kept for the record: `results/colab_phase2/`, `results/oof_fdd.csv`,
`results/fdd_baseline_dev.csv` (from `fdd_baseline.py`), `data/processed/archive_v1_nearest_frame/`.

Label check (Gate G1b): `make_contact_sheet.py --manifest <manifest> --seed <n>` then fill
`verdicts_<checker>.csv` and run `compare_check.py --checker <name> --dir <folder it printed>`.

## Locked test set
`results/locked_groups.csv` fixes which gage groups are the final test set and which dev fold each other
group is in. It is created once and must not be edited; the test groups are scored only once, at the end
(Phase 3). The Phase 2 Colab package contains dev rows only; the Phase 3 package adds the test image keys
without labels. The test set was scored once (`results/phase3_test_SCORED.txt`).
