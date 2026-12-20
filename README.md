# River ice vs open water from USGS webcams

A computer-vision model that looks at photos from U.S. Geological Survey river webcams and decides whether the river
is covered in ice or open water. By Connor Cui.

River ice can cause ice-jam floods and affects boating and safety, but it is usually checked by hand, one river at a
time. The webcams are already up, so a model like this could track ice on many rivers at once.

**Project site:** [river-ice-site.vercel.app](https://river-ice-site.vercel.app)

## Highlights

- **0.941 balanced accuracy on rivers it had never seen.** The final test used 39 river gages held out from all
  development and was scored exactly once.
- **Far ahead of the standard shortcuts.** It beat a month-of-year rule by 0.17 and a freezing-degree-days weather rule
  by 0.32 (both p < 0.001).
- **It holds up across years.** On the 2022-23 winter, which no model saw, it scored 0.916.
- **It reads the river, not the scenery.** Masking and swap tests show the prediction mainly follows the water.
- **It caught errors in the official labels.** A blind photo check found that about 8% of held-out USGS "ice cover"
  labels actually show open water.
- **Public project site** with a live USGS camera feed and an ice map.

## How it works

Each photo goes through DINOv2, a pretrained vision model that turns an image into features. A logistic regression
then makes the ice-or-open call. Labels come from USGS field visits that recorded ice cover on the day of the photo.

## Results

Balanced accuracy is the average of ice recall and open-water recall; brackets are 95% intervals. All numbers are in
`docs/results_summary.md`, each with its source file.

| Test | Photos | Model | Balanced accuracy |
|---|---|---|---|
| Locked test: 39 river gages never used in development, scored once | 209 | DINOv2-small probe (v1) | **0.941** [0.901, 0.975] |
| Same test, month-of-year rule | 209 | baseline | 0.768 [0.686, 0.844] |
| Same test, freezing-degree-days rule | 209 | baseline | 0.626 [0.542, 0.707] |
| Winter 2022-23, a winter no model saw | 256 | v1 | 0.916 [0.834, 0.981] |
| Cross-validation over all 1,815 labelled photos | 1,815 | v2 recipe | 0.932 [0.914, 0.950] |

Checks behind these numbers: a random split would inflate the score, so every split keeps whole rivers apart; the
model mainly reads the water, not the banks; and in a blind check of held-out photos, about 8% of USGS "ice cover" labels show open water.

It has only been tested on northern-US USGS cameras, in daylight, November to April, full ice cover versus clear water.
The next real test is the 2026-27 winter, scored once after 31 May 2027 (`docs/winter_2026_27_protocol.md`).

## AI use and ISEF status

Connor's ISEF 2027 project (Earth & Environmental Sciences). AI-assisted code is marked in each file and
logged in `ai_log.md`; the lab notebook is `notebook.md`; the plan is `docs/plan.md`.

**Read first: `docs/isef_compliance_check.md`** (2026-11-18). The forms are missing and an AI ran the experimentation; see that file before using any result for ISEF.

## Setup (Windows, PowerShell)
```
py install 3.12-64
py -V:3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```
The lock file pins CPU builds of PyTorch, so it points pip at PyTorch's own package index as well as PyPI.
DINOv2 is loaded with `torch.hub` from the `facebookresearch/dinov2` repository (cached after the first run).
Colab already has torch, torchvision and transformers; nothing needs installing there.
Put the USGS key in a git-ignored `.env` file (`USGS_API_KEY=...`, see `.env.example`), then check it:
`.venv\Scripts\python.exe src\check_api_key.py --ping`

## Try it yourself

`src/try_model.py` runs a model on any photos and opens the answers as a web page (`tryit/index.html`). Default
**v3**: DINOv2-base [CLS + mean patch] + logistic regression trained on **all 1,815 labelled photos** (dev + locked
test + 2022-23; built by `build_v3.py`). `--model v1` is the frozen DINOv2-small model scored in the results;
`--model v2` is v3's recipe trained on dev only:
```
.venv\Scripts\python.exe src\try_model.py --list-cameras WI
.venv\Scripts\python.exe src\try_model.py --camera ND_Souris_River_near_Westhope --date 2025-01-15 --days 3
.venv\Scripts\python.exe src\try_model.py --camera ND_Red_River_of_the_North_at_Fargo --latest
.venv\Scripts\python.exe src\try_model.py --image C:\path\to\photo.jpg
```
`--camera` downloads that camera's daylight photos from the public USGS bucket and crops the overlay text the same
way as the project; the page says whether the model ever trained on that river. The model file is
`models/dinov2_probe.joblib` for v1 (it reproduces the scored test predictions exactly),
`models/dinov2b_clsmean_probe.joblib` for v2, `models/v3_dinov2b_clsmean_all.joblib` for v3. v3 has no untouched test
data left: its river-grouped cross-validation over all 1,815 photos gives 0.932 [0.914, 0.950], vs 0.911 for v1's
recipe on the same folds (+0.022 [+0.011, +0.034]); an internal estimate, not a held-out test. It was only tested on northern-US
USGS cameras, in daylight, Nov–Apr, full ice cover vs clear water.

**Next real test (after 2027-05-31):** `src/confirm_winter.py` (plan: `docs/winter_2026_27_protocol.md`) scores v1 vs v2 once on the 2026-27 winter.

**All key numbers in one place:** `docs/results_summary.md`. **Label check for Connor:** run `src/make_label_check.py`, open `checks/label_check.html`, then `src/compare_label_check.py checks/label_check_connor.csv`. **Blind review of the 19 never-reviewed dev errors (with 19 margin-matched decoys):** run `src/make_error_review.py`, open `checks/error_review.html`, save the answers as `checks/error_review_connor.csv`, then `src/compare_error_review.py`. **Every metric, v1 vs v2 (exploratory):** `src/all_metrics.py` -> `results/v1_v2_all_metrics.csv`.

## Run order (from the `src` folder, with `..\.venv\Scripts\python.exe`)
Every download is cached in `data/raw/cache/`, so re-running **with that cache** costs no requests and gives
the same files (checked: a full rerun in a fresh clone that had only `data/raw/` reproduced every committed
result). `data/` is not in git; on a new machine without the cache, steps 1–5 fetch live data, which can differ.
If step 8 would then change `results/splits.csv`, it stops and writes `results/splits_NEW.csv` instead.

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
| 17 | `score_test.py predict` | 13 | every logistic-regression candidate refit on all dev → `results/phase3_test_predictions_lr.csv` (no metrics); `data/processed/colab_phase3_small.zip` (test keys **without labels**). After scoring, `predict` refuses; on a fresh clone rebuild just the package with `score_test.py package` |
| 18 | Colab (Runtime → Change runtime type → **T4 GPU**): `notebooks/phase3_lpft_run.py` then `notebooks/phase3_shortcut_run.py` | 17 | upload both scripts + `colab_phase3_small.zip` to `/content` via the Files panel; run `exec(open('/content/phase3_lpft_run.py').read()); [run_seed(s) for s in (0,1,2)]`, then `exec(open('/content/phase3_shortcut_run.py').read())` (~25 min in all). Download the single `/content/phase3_shortcut_outputs.zip` (Files panel → right-click → Download). Unzip it **twice**: the three `phase3_test_lpft_seed*.csv` files go to `results/`, everything else to `results/phase3_shortcut/`. (`build_colab_phase3.py` → `notebooks/phase3_lpft_test.ipynb` is the LP-FT part only, as a notebook.) |
| 19 | (eye check) | 18 | look at `results/phase3_shortcut/mask_sheet_*.jpg` (tile numbers → cameras in `mask_sheet_index.csv`); write `results/phase3_mask_review.csv` with columns `camera, accept` (1/0), plus optional `note, checked_by` |
| 20 | `analyze_shortcuts.py`, then `--all-masks` and `--drop-misaligned` | 18, 19 | shortcut tests + the protocol's decision rule → `results/phase3_shortcut_summary.csv`, `_swaps.csv`, `_gradcam.csv`; the two sensitivity runs add the suffixes `_allmasks` (no eye check) and `_nomisaligned` |
| 21 | `score_test.py score` | 17, 18 | **runs once** (writes `results/phase3_test_SCORED.txt`; afterwards both `score` and `predict` refuse; `score --deviation "<reason>"` writes to a separate dated folder with its own STAMP.txt) → `results/phase3_test_results.csv`, `_paired.csv`, `_lpft_seeds.csv`, `_per_month.csv`, `_per_site.csv`, `_predictions_all.csv` |
| 22 | `make_figures.py` | 6, 15, 16, 20, 21 | `figures/fig_leakage.png`, `fig_dev_vs_test.png`, `fig_shortcut.png`, `fig_examples.png`, `fig_per_site.png`; `results/phase3_test_confusion.csv` |

**Extra test on a new winter (2022-23)** (plan frozen first: `docs/external_winter_protocol.md`)

| Step | Script | Makes |
|---|---|---|
| 23 | `external_winter.py data` | 2022-23 visits paired, QC'd, cropped, AFDD → `data/external_2022_23/table.csv` |
| 24 | `external_winter.py cameras` + eye check | one photo per camera new to the project, no labels → write `results/external_2022_23_camera_review.csv` (`camera, keep`) |
| 25 | `external_winter.py score` | **once**: `results/external_2022_23_results.csv`, `_primary.csv`, `_per_month.csv`, `_predictions.csv` |

**Improvement experiments** (plan frozen first: `docs/improvement_protocol.md`; research: `reports/Ice classifier improvement methods.md`)

| Step | Script | Makes |
|---|---|---|
| 26 | `extra_frames.py` | up to 4 extra crew-free frames per labelled photo → `data/extra_frames/` |
| 27 | `improve_dev.py package --with-extra`, then Colab `notebooks/improve_embed_run.py` (`run_all()`) | embeddings → unzip into `data/improve/` |
| 28 | `improve_dev.py run` | dev-only selection with the frozen rule → `results/improve_dev_stage1.csv`, `_stage2.csv`, `_decision.txt` |
| 29 | `improve_confirm.py` | **once**: second look on the reused held-out sets → `results/improve_confirm_results.csv` |
| 30 | `build_v3.py` | v3 on all 1,815 labelled photos → `models/v3_dinov2b_clsmean_all.joblib`, `results/v3_cv.csv` |

**Error review and fresh validation** (plan frozen first: `docs/fresh_visits_protocol.md`)

| Step | Script | Makes |
|---|---|---|
| 31 | `error_analysis.py tables`, then `sheets` | error rates by factor; blind sheets of errors + random correct photos |
| 32 | (eye check) | photo verdicts I/O/P/U + crew flag → `results/photo_verdicts.csv` |
| 33 | `recover_visits.py` | visits the camera-date rule dropped, re-paired from the photo bucket → `data/recovered/table.csv` |
| 34 | `score_fresh.py sheets`, eye check, then `score_fresh.py score` (**once**) | `results/fresh_results.csv`, `_primary.csv`, `_label_vs_photo.csv`, `_predictions.csv` |

Unit tests (synthetic data, no project data): `.venv\Scripts\python.exe -m unittest discover -s tests -v` (32 tests). Redoing the project yourself: `docs/run_it_yourself.md`.
Checks: `verify_pipeline.py --stage all` tests every stage's outputs (62 checks: 35 for Phases 1–2, 15 for Phase 3, 4 for the 2022-23 test, 5 for the improvement round, 3 for the fresh set) and should be run after any change.
`camera_overview.py` makes one-photo-per-camera sheets to confirm by eye that every camera shows the river.
Superseded first-round files kept for the record: `results/colab_phase2/`, `results/oof_fdd.csv`,
`results/fdd_baseline_dev.csv` (from `fdd_baseline.py`, which now refuses to run without `--rerun` so it
cannot overwrite them), `data/processed/archive_v1_nearest_frame/`.
Every script runs from `src/` as shown, from the project root, or with `python -I`.

Label check (Gate G1b): `make_contact_sheet.py --manifest <manifest> --seed <n>` then fill
`verdicts_<checker>.csv` and run `compare_check.py --checker <name> --dir <folder it printed>`.

## Locked test set
`results/locked_groups.csv` fixes which gage groups are the final test set and which dev fold each other
group is in. It is created once and must not be edited; the test groups are scored only once, at the end
(Phase 3). The Phase 2 Colab package contains dev rows only; the Phase 3 package adds the test image keys
without labels. The test set was scored once (`results/phase3_test_SCORED.txt`).
