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

## Amendment 4 (2026-11-19, before any 2026-27 data was collected; by Claude)
**Why:** on dev (development only; already looked at), v2's least-confident 8% of photos held 31 of its 70 errors
(44% [32%, 57%]; `results/review_flag_dev.csv`), and adding neighbouring-day frames caught the same number (MN − M =
0.000 [−0.17, +0.16]). A "review" flag is the project's most practical output, so it is tested once on 2026-27.
Wording as proposed by the experiment-critic agent (`docs/weather_and_review_flag_protocol.md`, Part B). Amendments 1–3
are unchanged.
**Timing, disclosed:** written after the dev review-flag numbers and a first dry run on 2022-23 were seen. The Part B
plan fixed only the rules and the 8% budget; the thresholds below (2× chance, 40 errors, +0.10), the pooling rule, the
frozen margin threshold and `amendment4()` were added afterwards (no 2026-27 data exists, so they cannot be tuned to it).
The dev margin threshold moves from "secondary" (Part B plan) to descriptive. A stats-critic review then tightened the
pooling rule and item 6 before commit.
1. **Scores.** v2 (`models/dinov2b_clsmean_probe.joblib`), unchanged; P(ice) p for each photo. QC-passing noon frames
   (closest to 12:00 local, ±30 min, known crew windows of this winter's visits removed, QC as in
   `docs/temporal_protocol.md`) on d−1 and d+1, predicted by v2 (`confirm_winter.py neighbours`,
   `src/neighbour_frames.py`). Rules M, MN and MN-pre exactly as in `src/review_flag.py` as committed with this
   amendment (commit f04d411).
2. **Budget.** Each rule flags ceil(8%) of the photos scored, ranked by its score only, never by labels.
3. **Error.** v2's call at 0.5 differs from the USGS label.
4. **Primary.** Share of errors flagged by M (capture), 95% CI from a gage-group bootstrap (10 km groups, B = 2,000,
   seed 1). "The flag works" if the lower bound is above the share of photos flagged (chance) and the point estimate
   is at least twice chance. "No useful flag" if the upper bound is below twice chance. Otherwise "inconclusive".
   A winter with fewer than 40 errors is stage 1 (descriptive). Later winters (same frozen model and code) are added
   until the pooled set has at least 40 errors. Each winter keeps its own flags (ceil 8% of that winter's photos,
   ranked within the winter). The pooled bootstrap resamples 10-km gage groups across winters, so a gage seen in two
   winters is one group (`python src/review_flag.py --pool <each winter's *_review_flag_photos.csv>`). Items 4 and 5
   are decided only on a set with at least 40 errors. The exact Clopper–Pearson interval is reported beside the
   bootstrap one.
5. **Key secondary (do neighbours add beyond margin?).** MN − M capture at the same budget: paired gage-group
   bootstrap, and exact McNemar on errors flagged by only one rule. "Neighbours add" only if the CI is above 0. "No
   gain of 0.10 or more" if the upper end is below +0.10. Otherwise "inconclusive". The smallest detectable difference
   is reported. With fewer than 40 pooled errors MN − M is descriptive. Reaching "no gain of 0.10 or more" needs
   roughly 190 errors, so "inconclusive" is the expected result (dev: no difference, CI ±0.17). Pooled as in item 4.
6. **Label noise.** Claims are worded "flags disagreements with the USGS record". If Connor's blind check exists before
   scoring: capture of verdict errors on clear (I/O) photos by the M and MN flags **as deployed** (ranked on all
   photos) is a second key secondary (the only basis for "flags its own mistakes"; exact CI, no outcome label), together with the I/O/P/U make-up of flagged and unflagged photos, errors and correct
   photos alike.
7. **Descriptive.** MN-pre (d−1 only, usable in real time). M at the dev-frozen margin threshold (|p − 0.5| ≤ 0.19411730766296387, 108 of 1,350 dev photos;
   from dev out-of-fold scores, `results/review_flag_threshold.txt`): realised coverage and capture. Failure-AUROC and
   AUGRC. Error rate among unflagged photos. Share of photos with a neighbour frame. Results by river type.
8. **Real time.** Ranking within a winter needs the whole winter's scores, so the 8% rules are retrospective (MN also
   needs d+1). Only M and MN-pre at the frozen threshold can run on the same day.
9. Frame-fetch and scoring code are committed and were dry-run on winter 2022-23 (an already-used set; output kept out
   of `results/`; the full `score` path was run on 2022-23 with photo verdicts and river types) before any 2026-27 data
   is collected. Scored once with the main analysis
   (`results/external_2026_27_review_flag.csv`); the code refuses to collect data before 2027-05-31.

## Amendment 5 (2026-12-08, before any 2026-27 data was collected; by Claude): method-round candidates
**Why:** the method round (docs/methods_plan.md, docs/methods_diagnosis.md) was evaluated on development data only
(amendment 3 there forbids further locked-test looks). Two candidates were named before this amendment, on dev
evidence: **M4-a calibrated** (anchored attention network on frozen DINOv2-S patch tokens with each camera-winter's
October anchor; dev BA 0.916 vs v1 0.905, ΔBA +0.011 [−0.002, +0.039]) and **M2-f** (3-state temporal witness model,
image head; dev BA 0.906, best calibrated). Amendments 1–4 are unchanged.
1. **Frozen models.** Both are trained on all 1,350 development photos and saved, with file hashes recorded, by
   `src/freeze_candidates.py` before any 2026-27 data exists. No retraining after this commit.
2. **Inputs.** M4-a needs each 2026-27 camera-winter's October 15–31 noon frames (anchors) and patch tokens; M2-f's
   scored output is its image head alone. Fetching follows `src/unlab_frames.py` rules; no labels are used.
3. **Comparisons.** Each candidate vs v1 on the same 2026-27 photos: paired gage-group bootstrap of ΔBA (B = 2,000,
   seed 1), Holm-corrected across the two. "Better than v1" only if the Holm-adjusted lower bound is above 0;
   "non-inferior" if it is above −0.01 (secondary). Also reported: AUROC, precision, recall, Brier, log loss, ECE.
4. These are exploratory secondaries beside the existing primary (v1 vs v2) and do not change it.

## Amendment 6 (2026-12-08, drafted by Claude; Connor to sign before regular use): the shadow-mode live monitor
**Why:** `src/live_monitor.py` scores unlabelled 2026-27 frames during the winter reserved as the clean test. Scoring
frames is harmless; tuning anything on them, or comparing them with 2026-27 labels or USGS qualifiers, would spend the
test. Disclosure: before this amendment the monitor was run twice on 2026-12-08 (once at night: all "no call"; once as
of 18:00 UTC: six calls), only to test the code; no label, qualifier or threshold was looked at or changed.
1. **Frozen settings:** model v1 and `models/v1_uncertainty.json` as committed; gates exactly as in
   `src/live_monitor.py` at commit 2781900 (season November–April, sun ≥ 10°, QC darkness / blank / unreadable skip,
   blur logged only). Any change to a gate or threshold may be tuned only on frames from winters before 2026-27.
2. **No peeking:** no monitor output from 2026-27 is compared with 2026-27 crew labels, photo labels or USGS
   qualifiers until the confirmation analysis (this protocol) has been scored and stamped.
3. **Camera-move alarm and drift checks:** thresholds are set from pre-2026-27 frames (e.g. October anchors and the
   method round's daily frames), not from 2026-27 output.
4. **Afterwards:** the season's monitor log is scored against USGS's later ice decisions as a separate, descriptive
   operational check, after item 2 is lifted.

**Amendment 5, item 1 record:** Frozen 2026-12-08, before any 2026-27 data: trained by src/freeze_candidates.py (branch method/combo, commit 6b88ff5); model files committed on branch methods-base (commits 102ca33 and c7e2d0a): cand_m4a_calibrated.pt sha256
   a6fb7dc2954076ba33589c2d081c6d8142b81b55358c156320bf6becc4cbd1db; cand_m4a_fallback_v1.joblib sha256
   faff27f43fb15a1ff9d416bb76605b9c29a72082a4f1165ec75e461397835f7d; cand_m2f_head.joblib sha256
   72aaa9d4b91af3b2a7847b675bfebc51ab90fa7d93bf00bc778db19b26187216 (results/frozen_candidates.txt).
