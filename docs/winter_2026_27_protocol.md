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

## Amendment 1 (2026-11-18, before any 2026-27 data was collected; by Claude)
Code fixes found in review; the primary analysis and the decision rules above are unchanged.
- The camera list (`cameras` step) is also refused before 2027-05-31 and records when it was fetched; `data` refuses a
  list fetched before 2027-04-30.
- River type uses four groups, not three: dev rivers, locked-test rivers, rivers new to the project (> 10 km from
  every dev gage), and rivers near a dev gage (< 10 km) that are not dev gages. Descriptive only.
- Per-month results go to `results/external_2026_27_per_month.csv`. Descriptive only.
- Freezing degree days (AFDD) are not part of this analysis; the table may leave them blank.

## Amendment 2 (2026-11-18, before any 2026-27 data was collected; by Claude)
An exploratory look at other metrics on the already-scored sets (`src/all_metrics.py`,
`results/v1_v2_all_metrics.csv`) suggested v2's gain is mainly **fewer false "ice" calls on open water** (pooled
held-out open-water recall +0.022 [+0.007, +0.043]) with no clear change in ice recall. That idea came from data
already looked at, so it is tested here, on data nobody has seen:
- **Key secondary:** v2 − v1 open-water recall on all 2026-27 photos (USGS label), same paired gage-group bootstrap
  (B = 2,000, seed 1). Supported only if the CI is above 0; too small if fewer than 30 open photos.
- Shown beside it (descriptive): v2 − v1 ice recall, so any trade-off is visible.
- The primary (balanced accuracy) and the decision rules are unchanged. If the primary is not met, a supported key
  secondary is reported as "v2 makes fewer false ice calls", not as "v2 is better".

## Amendment 3 (2026-11-18, before any 2026-27 data was collected; by Claude)
**Why:** a power check on the existing held-out sets (`src/ceiling_power.py`, `results/ceiling_power.csv`), plus
three independent reviews and a literature review (`reports/Why ice classifier gains stall.md`), showed that the
original rule cannot work. At the size of a winter like 2022-23 (256 photos, 37 ice), the smallest v2 − v1 difference
detectable with 80% power is about 0.04-0.05. The realistic true gain is about 0.01-0.03, and the USGS-label ceiling
leaves only about 0.01-0.03 of room above v1. So "CI above 0" would fail almost whatever the truth, and the
original "not better → not confirmed" outcome would say nothing. The changes:
1. **Three outcomes instead of two.** "v2 better" if the 95% CI is above 0; "no gain of 0.02 or more" if the upper
   end is below +0.02; otherwise **"inconclusive"**, which is reported as such, not as "not better".
2. **Primary truth.** If Connor's blind photo check of the 2026-27 photos exists before scoring (`check/verdicts.csv`),
   the primary is v2 − v1 balanced accuracy on the clear photos (I/O) against his verdicts. Otherwise it stays the
   USGS label on all photos. The other one is reported as secondary.
3. **Reported with every comparison:** the smallest detectable difference (80% power, from the set's own
   discordant-photo rates, design effect 1.1); the discordant-photo counts with an exact McNemar test and a gage-group
   sign test (used instead of the bootstrap when there are 10 or fewer discordant photos); and the label ceiling
   if photo verdicts exist.
4. **Key secondary added:** a class-balanced paired log-loss difference (v2 − v1, gage-group bootstrap; negative =
   v2 better). It uses every photo's probability, so it is more sensitive than a 0.5-threshold metric.
5. **Pooling.** If 2026-27 has fewer than 250 ice photos, its result is reported as stage 1. Later winters, run with
   the same frozen models and code, are added until the pooled set reaches about 250 ice photos (enough to detect
   about +0.02). Only that final pooled analysis is confirmatory; the per-winter results are descriptive.
6. The models, the open-recall key secondary (Amendment 2) and the "scored once" rule are unchanged.
