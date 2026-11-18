# Confirmation on winter 2026-27: plan frozen before the winter's data exists

<!-- AI-assisted (Claude), 2026-11-18, see ai_log.md -->

**Written 2026-11-18 by Claude** (Connor: "always do what's best"). The 2026-27 winter (Nov 2026 to Apr 2027) has
barely started, so no model, person or script has seen its labelled data. It is the only clean way left to test
whether v2 really beats v1: the locked test and winter 2022-23 have been looked at more than once, and the fresh
recovered set had only 9 clear ice photos.

## When
Run **after 2027-05-31** (USGS field records need weeks to be entered). `src/confirm_winter.py` refuses to collect
data earlier.

## Data (same rules as the 2022-23 test, `docs/external_winter_protocol.md`)
- Field visits 2026-11-01 to 2027-04-30, ice cover vs clear, same pairing, QC, crops, one frame per gage per day.
- A **fresh camera list** (same filters, end date 2027-04-30) so cameras' newest-photo dates are current; the project's
  own `cameras_cold.csv` is not changed.
- Label-blind camera check of cameras new to the project, as for 2022-23.
- Optional but recommended: Connor's **blind photo check** of every photo (I / O / P / U), done before scoring.

## Models (all frozen now; none is changed before scoring)
| | Model | File |
|---|---|---|
| v1 | DINOv2-S CLS probe, trained on dev (the model in the results) | `models/dinov2_probe.joblib` |
| v2 | DINOv2-B [CLS + mean patch] probe, trained on dev | `models/dinov2b_clsmean_probe.joblib` |
| v3 | v2's recipe trained on all 1,815 labelled photos | `models/v3_dinov2b_clsmean_all.joblib` |

## Analysis (fixed now)
- **Primary:** v2 − v1 balanced accuracy at 0.5 on all 2026-27 photos, USGS label as truth; paired bootstrap over gage
  groups (10 km), B = 2,000, seed 1, 95% CI. **"v2 is better" only if the CI is above 0.** Too small to conclude if
  there are fewer than 30 ice photos.
- **Key secondary:** the same with Connor's photo verdict as truth (clear I/O photos only), if he did the photo check.
- Descriptive: v3; each model by river type (dev rivers / locked-test rivers / rivers new to the project) and by month.
- v3 trained on many of these rivers, so it is never used in the primary comparison.
- Scored **once** (`results/external_2026_27_SCORED.txt`); the script refuses to run again.

## What happens with each outcome (fixed now)
- v2 better (CI above 0): v2 becomes the recommended model; v1's locked-test score stays the reported Phase 3 result.
- Not better: v1 stays; v2's earlier dev gain is reported as not confirmed.
