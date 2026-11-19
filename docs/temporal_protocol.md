# Temporal context: use the days around each photo (plan, frozen before any frame is fetched)

<!-- AI-assisted (Claude), 2026-11-18, see ai_log.md -->

**Written 2026-11-18 by Claude** (Connor: "Yes, start that"). A first draft was reviewed by the experiment-critic
agent before anything was fetched (verdict: run with changes). This version adopts its changes. Background:
`reports/Why ice classifier gains stall.md`. The earlier multi-frame test (`docs/improvement_protocol.md`, stage 2:
−0.002 [−0.007, +0.001]) used only frames from the same 45–80-minute window, so it never tested time.

## Question
Does combining a model's predictions on the labelled photo with photos from the days before and after beat the single
labelled photo, on gages the model never trained on?

## Expected effect, written down before the run
The review computed these from the existing dev predictions (`results/error_analysis_predictions.csv`):
- v2 makes 70 dev errors. About 19 of them are label errors that look the same on every day, so time cannot fix them.
- If T1 fixed every error on an unusable photo (U) and broke nothing, the gain would be about **+0.0095** balanced
  accuracy.
- The smallest difference this design can detect at 80% power is about **+0.013 to +0.016**.
- **The most likely outcome is therefore "inconclusive".** It is run anyway because it is cheap, it is the project's
  first real test of time context, and a clean null answers the question.

## Data (development photos only: no locked-test, 2022-23 or fresh photo is fetched or scored)
- **Photos:** the 1,350 dev photos in `results/splits.csv` (286 ice).
- **Frames:** for each photo, the frame closest to **12:00 local** (camera time zone, `data/interim/cameras_cold.csv`)
  on day d−1 and on day d+1, where d is the visit's local day, within ±30 min. Placebo frames come the same way from
  days d−7 and d+7.
  - **No day-d frame is used:** frames after the visit can show crew traces (footprints, drill holes, vehicles), which
    happen only on ice visits.
  - Frames inside any known visit's crew window at that gage are removed first; the closest frame is chosen after
    that. Limitation: the crew windows come from `visits_at_cameras.csv`, which lacks visits with an uninformative
    control condition.
- **QC:** each frame is cropped and checked with the project's rules (`qc_images.measure`, `crop_px_for`,
  `bottom_px_for`, `flag`). Failing frames are dropped.
- **Features:** DINOv2-B/14 [CLS, mean patch], 224 × 448, no flip, laptop CPU (`src/temporal_embed.py`). Checked
  first: re-embedding 4 dev photos this way matches the stored embeddings (cosine 1.0000).

## Model
v2's recipe, unchanged: `lr_cv`, trained **only on the labelled frames** of the training folds. Window frames get
predictions from the same fitted scaler and classifier. No label is ever attached to a window frame.

## Candidates (fixed now)
| | Rule | Prediction for a photo | Role |
|---|---|---|---|
| S | single frame (current v2) | P(ice) of the labelled frame | reference |
| T1 | d−1 and d+1 | median of P(ice) over {labelled frame, QC-passing d−1 and d+1 frames}; with 2 values, their mean | **the only candidate** |
| T-pre | d−1 only | mean of {labelled frame, d−1 frame} | descriptive: rules out post-visit crew traces |
| P7 | placebo d±7 | as T1 with d−7 and d+7 | descriptive: is any gain just averaging? |

Photos with no QC-passing window frame keep S's prediction. Threshold 0.5.

## Analysis (fixed now; `src/temporal_dev.py`, committed with this plan)
- **Folds:** the 5 site-grouped dev folds (`fold`), plus the two repeats from `improve_lib.repeat_folds` (seeds 1, 2).
- **Primary:** T1 − S balanced accuracy on the main folds, paired gage-group bootstrap (B = 2,000, seed 1), 95% CI
  (one candidate, so no Bonferroni).
- **Exact tests:** McNemar on the discordant photos, and an exact sign test over gage groups (a group counts for T1
  if T1 fixes more of its photos than it breaks).
- **Key secondary:** class-balanced log loss, T1 − S. It cannot support a claim on its own, because averaging pulls
  extreme probabilities inward; P7 shows how much of it is just that.
- **Descriptive:**
  - T-pre and P7, the same way;
  - fixed and broken photos by photo verdict (U / P / O / I / none) and by month;
  - frames available per photo;
  - photos whose window frames disagree (P(ice) on opposite sides of 0.5).

## Decision rule (fixed now)
**Adopt T1** only if all four hold:
1. the 95% CI of T1 − S balanced accuracy is above 0 on the main folds;
2. the observed gain is at least +0.005;
3. the exact gage-group sign test has p < 0.05;
4. the mean gain is positive in all three fold runs.

Otherwise adopt nothing, and report the result as "no gain" if the CI's upper end is below +0.01, and
"inconclusive" otherwise.

An adopted T1 is a **dev-only** result. Confirmation would need a dated amendment to a later winter's plan, written
before any of that winter's data is collected. The locked test and the other used sets are not rescored.
