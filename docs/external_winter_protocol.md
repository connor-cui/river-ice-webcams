# External test on a new winter (2022-23): plan frozen before the new data is scored

<!-- AI-assisted (Claude), 2026-11-17, see ai_log.md -->

**Written 2026-11-17 by Claude, at Connor's request** ("how is its performance on new camera data? maybe load in a
bit more image data so that you can test"). Written and committed **before any 2022-23 field record or photo was
downloaded**. Changes after scoring are deviations: dated, explained, and reported next to the planned result.

## Why
The locked test (Phase 3) used rivers the model never saw, but the same three winters (2023-24 to 2025-26). This
test uses a **whole winter the models never saw, 2022-23**, so it checks new rivers *and* a new year. It is also
larger than the locked test if enough cameras were running.

## Data (same rules as the project, nothing tuned on this winter)
- USGS field visits 2022-11-01 to 2023-04-30, same query (conditions, regions, API) as `fetch_field_measurements.py`;
  site records for the conflict check as `fetch_site_records.py`.
- Same camera list (`data/interim/cameras_cold.csv`), same visit rules (`build_visits.py`: dedup, conflicts,
  spans > 120 min, midnight placeholders, camera must exist at the visit), same crew-free pairing windows
  (`pair_images.py`), same QC thresholds and crop rules (`qc_images.py`), labels ice ("Ice - Cover") vs open
  ("Clear") only, one frame per gage per day (`make_splits.one_per_gage_day`), same AFDD rules (`compute_fdd.py`).
- Everything goes to separate files (`data/external_2022_23/`, `results/external_2022_23_*`); no existing data or
  result file is changed.
- **Camera eye check, label-blind:** cameras that were never part of the project have not had their overlay crop or
  river view checked. Before scoring, one photo per such camera is looked at **without labels or predictions**;
  cameras that don't show the river are dropped, and the number dropped is reported. No other filtering.

## Models (frozen; nothing refit on 2022-23)
Each model is fitted on all 1,350 dev images exactly as `score_test.py predict` did (FDD and fusion: the 1,276 with
AFDD), threshold 0.5:
**DINOv2 probe (primary)**, ResNet-18 probe, DINOv2 + FDD fusion, month only, FDD net. LP-FT is left out (it would
need another Colab run; the locked test already covered it).

## Slices (fixed now)
- **A. All** 2022-23 images.
- **B. New rivers (primary slice):** gages that are not dev gages and are more than 10 km from every dev gage
  (the same rule that made the locked test).
- **C. Seen rivers, new winter:** dev gages.
- Also: month-matched subset of B (equal ice/open per month, seed 20261116), and per-month tables.

## Analysis
- Metric: balanced accuracy at 0.5; also macro-F1, ROC-AUC, PR-AUC, recall per class.
- 95% CIs: bootstrap over gage groups (gages within 10 km merged), B = 2,000, seed 1.
- **Primary comparison:** DINOv2 probe minus month only, on slice B, paired group bootstrap (one comparison, no
  multiplicity correction). It "holds" if its 95% CI is above 0. Everything else is descriptive.
- Scored **once** by `src/external_winter.py score`, which writes `results/external_2022_23_SCORED.txt` and refuses to
  run again.
- If slice B has fewer than 20 ice images, the result is reported as too small to conclude anything, with its CI.

## Reading the result (fixed now)
A DINOv2 score on slice B within the locked-test CI [0.901, 0.975] would be "consistent with the locked test"; a
lower score with a CI that excludes 0.90 would be "worse on an earlier winter", to be reported as such, not
explained away.
