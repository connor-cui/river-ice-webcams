# Depth round: results (2026-11-30)

<!-- AI-assisted (Claude), 2026-11-30, see ai_log.md. Plan: docs/depth_protocol.md (committed a4e9ed0 before any run).
Numbers: results/depth_verify.csv, results/depth_results.csv, results/depth_summary.txt. Facts only; conclusions are Connor's. -->

Scope: v1 (DINOv2-S CLS probe), dev out-of-fold scores and held-out scores (locked test 209 + winter 2022-23 256 =
465 photos; 39 + 68 gage groups, 98 distinct; 230 of the 2022-23 photos are from gages (USGS site) that are also in dev,
so only the locked test is on fully unseen gages). Bootstraps resample gage groups (2,000). "Verdict" = Claude's blind photo verdict,
**not yet checked by a person**.

## 0. Independent re-check of the 0.941 (`depth_verify.py`)
| Check | Result |
|---|---|
| Recomputed locked-test BA | 0.9405 [0.903, 0.974] |
| Refit of v1 from cached embeddings | max probability difference 0.00001, 0 call flips |
| Shared image / site / group / camera / visit between dev and test | 0 / 0 / 0 / 0 / 0 |
| Nearest dev gage to a test gage | 10.25 km (median 40.7 km) |
| Label permutation control (dev labels shuffled by whole gage, 20 runs) | mean 0.496 (max 0.715) |
| Most similar dev photo per test photo (cosine) | 6 test photos above dev's 99th percentile; all are look-alike scenes on different rivers (e.g. Redwood R. vs Clearwater R., MN). BA without them 0.939 |
| BA dropping AI-"unusable" photos / clear photos where the photo agrees with the label | 0.955 (n 184) / 0.996 (n 162) |

## A. Calibration and a certified review flag
| Item | Result | Frozen rule |
|---|---|---|
| Platt scaling (fit on dev OOF) | slope 1.19, intercept −0.97. Held-out Brier 0.0520 → 0.0436 (−0.0084 [−0.0150, −0.0013]); ECE 0.075 → 0.026; log loss 0.211 → 0.171 | **helps** (CI < 0) |
| Class-conditional conformal, α = 0.05 | held-out coverage ice 0.970 [0.935, 1.000], open 0.945 [0.914, 0.972]; 93.5% single-label sets, 6.5% "both" | **transfers** |
| Class-conditional conformal, α = 0.10 | ice 0.949 [0.894, 0.990], open 0.921 [0.879, 0.953]; 99.8% single-label | **transfers** |
| Learn-then-Test threshold (dev): accept if \|p − 0.5\| ≥ 0.19 | dev coverage 0.884, dev selective error 0.041 (90% upper bound ≤ 5%, photos treated as independent) | — |
| Same threshold, held-out pooled | coverage 0.923; selective error 0.035 [0.015, 0.061] vs 0.062 on all photos; the 36 flagged photos (7.7%) hold 14 of 29 errors | **transfers** (≤ 5%) |
| Locked test / winter 2022-23 | 0.035 at 95% coverage / 0.035 at 90% coverage | — |
| Gage-level guarantee | Hoeffding half-width 0.081 with 177 dev groups: too loose to certify per gage | stated as a limit |
| What the flagged errors are (AI verdicts) | 5 model errors, 4 partial, 4 unusable, 1 label-contradicted. Unflagged errors: 7 label-contradicted, 5 partial, 2 model errors, 1 unusable | descriptive |

Notes. Calibrated probabilities lower BA at 0.5 (0.931 → 0.911) because they move toward the true 21% ice share;
the decision rule stays the raw 0.5 cut, which is the balanced-accuracy cut. AURC / AUGRC: raw 0.031 / 0.016,
Platt 0.017 / 0.011 (not comparable as "the same classifier": the Platt cut at 0.5 makes different calls). The flag
mostly catches the model's own mistakes and ambiguous photos; among the 15 confidently-wrong cases the largest group
(7) is photos whose USGS label disagrees with the photo, which no confidence score can find.

## B. Label noise
| Item | Result | Frozen rule |
|---|---|---|
| α = P(photo open \| label ice), held-out usable photos | 0.127 (8/63), Wilson [0.066, 0.231], gage bootstrap [0.030, 0.259] | — |
| β = P(photo ice \| label open) | 0.015 (5/323), Wilson [0.007, 0.036] | — |
| Confident learning, dev OOF (no verdicts) | α 0.035, β 0.018; 29 dev photos flagged, 12 of the 191 verdict-checked dev photos are flagged and contradict the label, 13 contradicting photos are missed. On held-out: α 0.020 vs 0.127 from verdicts | descriptive: CL **underestimates** α about 4–6× |
| Breakup effect (Mar–Apr vs Nov–Feb wrong-label rate, ice-labelled) | 0.286 (2/7) vs 0.107 (6/56); +0.179 [−0.154, +0.497] | **not shown** (only 7 Mar–Apr photos) |
| Noise-corrected BA | vs USGS label 0.931 (all held-out); on clear photos 0.951 vs label and 0.975 vs the photo verdict. Model-based (Menon) correction: **not reported** (see note) | design-based only |
| Forward-corrected LR (ablation) | BA vs label +0.005 [+0.000, +0.019]; vs verdict +0.000 (no call changed on clear photos) | ablation only |
| Confident-learning-pruned LR (ablation) | vs label −0.009 [−0.029, +0.012]; vs verdict +0.002 [−0.004, +0.007] | ablation only |

Notes. α here (8/63) counts only photos judged clearly ice or open; the earlier 10 of 120 (8.3%) counted every
ice-labelled photo including partial and unusable ones. **Correction (2026-12-01 audit):** the first version
reported a Menon-corrected BA of 0.983, but the code plugged in P(label | true class) where the Menon et al. affine
formula needs P(true class | label), i.e. B1's α 0.127 and β 0.015. With the right rates the formula gives 1.002,
outside [0, 1]: so either its assumption (label noise independent of the photo within a class) fails here or α (8/63) is
too uncertain to use (its interval alone spans corrected values 0.97–1.07); either way no
model-based number is reported; the design-based numbers stand. Confident learning misses most wrong ice labels:
of the 8 wrong ice labels the model calls 4 ice (agreeing with the wrong label; p_v1 0.59–0.88) and only 3 are
confidently open (p_v1 < 0.1), so the errors are spread across the score range, not concentrated where CL looks. **Human check:** `checks/noise_audit.html` (311 photos, 12 strata of label × v1 call ×
season; no labels, scores or verdicts shown; answers saved as `checks/noise_audit_connor.csv`, key in
`checks/noise_audit_key.csv`). The design-based clean accuracy and the breakup test both wait for those labels.

## C. Usability gate (exploratory)
AUROC 0.855 [0.732, 0.946] (51 unusable of 465, grouped 5-fold CV), vs 0.411 for a logistic model on grey-level /
sharpness / hour statistics (difference +0.445 [+0.309, +0.569]; that baseline is below chance, so the margin is
overstated: the best single statistic, mean grey level, reaches 0.602). Rule (lower bound > 0.75 **and** beats the baseline): **not met**,
narrowly, on the lower bound. Dropping the 10% most-likely-unusable photos removes 28 unusable photos of 47 and
raises v1's BA against the label from 0.931 to 0.942 (descriptive; same photos used to fit the gate).

## D. Sequence layer: daily ice state and season dates (`depth_phenology_run.py`)
Data: the 39 locked-test cameras, winters 2023-24 to 2025-26 (15 Oct to 15 May), one noon frame per day: 74
camera-winters on 35 cameras, 14,074 frames, 13,882 pass QC. Re-embedding check: cosine with stored embeddings
1.000000 (min of 20). v1 refit on all dev + Platt; HMM settings frozen before scoring (protocol D). Reference 1 is
the USGS daily qualifier proxy of amendment 1; 69 camera-winters on 33 gages have > 100 reference days.

| Item | Result | Frozen rule |
|---|---|---|
| Daily BA vs USGS proxy (mean over 59 camera-winters on 30 gages with both classes) | threshold 0.797, 3-day persistence 0.800, PELT 0.793, **HMM 0.828** (κ on the same 59: 0.589 / 0.595 / 0.586 / 0.647) | — |
| Paired daily BA, HMM − threshold | **+0.031 [+0.014, +0.047]** | **HMM agrees better day to day** (CI > 0); **but** mostly a baseline-cut effect, see G |
| Ice runs per winter | threshold 4.3, persistence 1.6, PELT 0.8, HMM 1.1 (USGS: 88% of winters have an ice period) | descriptive |
| Date error vs USGS, ice-on / ice-off (MAE days) | threshold 10.0 / 12.6; HMM 11.1 / 11.5; PELT 10.6 / 10.3 | — |
| Paired date MAE, HMM − threshold (pooled, n 92) | −1.3 [−3.4, +1.3] | **not shown** |
| Pre-stated sign: USGS ice-off − camera ice-off | −2.3 d [−8.3, +2.8] (predicted positive) | **prediction not supported** |
| USGS ice-on − camera ice-on | −4.6 d [−10.9, +0.6] | descriptive |
| Both or neither find a sustained ice period | 0.78 | descriptive |
| Crew visit days (reference 2, 183 visits) | single noon frame BA 0.946, HMM posterior 0.950 (same 182 days: 0.950) | descriptive |
| Sensitivity (stay 0.95–0.995, temper 0.25–1, k 3–14) | mean ice-on day moves 53.5–57.1, ice-off 145.3–148.2, runs per winter 0.9–1.4 | descriptive (no rule frozen); dates move < 4 days |

Notes. Section G shows most of the +0.031 is a baseline effect (the threshold cut the calibrated score); against an
uncalibrated cut the HMM matches day-to-day accuracy (+0.007, n.s.) and its real gain is removing flicker (5.5 → 1.1
ice runs per winter). It does not help the season dates, where all four methods sit about 10–12 days from the USGS proxy and none is clearly best. The
USGS proxy is loose (amendment 1: "estimated" flow, not seen ice), so a ~10-day date error is partly the reference.
The predicted "USGS ice-off is later" did not show; the point estimate has the opposite sign. On crew visit days the
noon-frame model matches the crew label about as well as the photo-level test (0.946). These are the same visit
days as the locked test (a different frame of the same day), so this is not new evidence; the HMM adds nothing there.
The other ~13,700 days have no crew label: their only check is the loose USGS proxy above.

## G. Robustness of the season tracker (plan frozen 9f2b9f7 before running; `depth_robustness.py`)
59 camera-winters on 30 gages (the D set with both classes in the reference); reproduces D's +0.031 [+0.014, +0.047].

| Check | Result | Frozen rule |
|---|---|---|
| G1 vs a 7-day moving median (same calibrated 0.5 cut) | BA 0.828 vs 0.800; HMM − smoother +0.027 [+0.008, +0.046] | met as written, **but see the post-hoc check below** |
| G2 placebo: score against other gages' records, same winter | own gage 0.828 vs other gages 0.749; +0.079 [+0.047, +0.105] | met: **matches its own gage better than other gages in the network** (tighter placebos below) |
| G3 strict reference (ICE code only) | 4 camera-winters on 3 gages: HMM 0.724 vs threshold 0.664 | descriptive (too few) |
| G4 leave-one-gage-out gain | min +0.028, max +0.035 | not driven by one gage |
| G5 where the gain is | Dec–Feb −0.013 [−0.059, +0.027]; Oct–Nov + Mar–May +0.038 [+0.015, +0.060] | descriptive: freeze-up and breakup |

**Post-hoc checks (not in the frozen plan; they change the reading of D and G2; `depth_posthoc.py` →
`results/depth_posthoc.csv`, `results/depth_posthoc_summary.txt`; checked by a second independent audit).**
The D "threshold" baseline cut the *calibrated* probability at 0.5. Platt calibration moves scores toward the 21%
ice share, so that cut leans toward "open" (sensitivity 0.656, specificity 0.938). The HMM's emissions divide by the
prior, which undoes most of that shift: on a single day it is neutral where calibrated p equals the prior, 0.212
(raw p 0.43). Fairer baselines cut lower (59 camera-winters on 30 gages):

| Daily state | BA vs USGS proxy | Ice runs per winter |
|---|---|---|
| Threshold, calibrated 0.5 (D baseline) | 0.797 | 4.5 |
| Threshold, uncalibrated 0.5 (calibrated 0.275) | 0.821 | 5.5 |
| Threshold at the HMM's neutral point (calibrated 0.212) | 0.830 | 6.0 |
| 7-day median, uncalibrated 0.5 | 0.821 | 1.9 |
| **HMM** | **0.828** | **1.1** |

HMM − uncalibrated threshold +0.007 [−0.005, +0.017]; HMM − neutral-point threshold −0.003 [−0.022, +0.014];
HMM − uncalibrated 7-day median +0.006 [−0.005, +0.018]; ice runs HMM − 7-day median −0.8 [−1.2, −0.5].
**Reading:** D's +0.031 came from where the baseline drew its cut, not from the HMM. The HMM's day-to-day accuracy
equals the fair baselines; what it adds is a steadier record: fewer switches than a 7-day median (1.1 vs 1.9 ice
periods per winter) and far fewer than an unsmoothed cut (5.5–6.0); whether the extra switches are wrong was not
checked against the reference. Lesson for the paper: a calibrated score must not be cut at 0.5 when the goal is
balanced accuracy.

**Tighter placebos for G2** (own-gage BA minus placebo BA, HMM state): all other gages +0.079 [+0.047, +0.105];
same-state gages +0.047 [+0.011, +0.076] (n 57); nearest other gage (median 102 km) +0.038 [−0.001, +0.077];
same camera in a different winter +0.045 [+0.014, +0.075] (n 51; this winter's state vs another winter's record)
or +0.019 [−0.005, +0.041] (n 44; the audit's version: another winter's state vs this winter's record, same-length
winters only). **Reading:** the camera matches its own gage better than gages elsewhere in the network and in its
own state; beating its nearest neighbour or its own usual calendar is borderline. Restricting to days where both
references are known leaves the network margin unchanged (+0.078, audit).

## H. Does accuracy differ between rivers? (plan frozen 6f17372 before running; `depth_sites.py`)
All 1,815 out-of-sample v1 predictions (dev out-of-fold + locked test + winter 2022-23; 223 gage groups; 131 errors).

| Check | Result | Frozen rule |
|---|---|---|
| H1 between-gage variation (125 gages with ≥ 5 photos) | variance of gage error rate 1.51× what chance gives; permutation p = 0.004; between-gage SD of the error rate about 0.066 around a 0.068 mean | **accuracy differs between rivers more than chance** |
| H2 what goes with errors (odds ratios, gage-clustered CIs; exploratory) | Mar–Apr vs Jan–Feb 0.44 [0.26, 0.76]; ice label vs open 1.74 [0.96, 3.14]; hour, set and state: CIs include 1 | no rule |
| H3 BA by state (≥ 50 photos) | MN 0.940 [0.910, 0.968]; ND 0.922; WI 0.892 [0.860, 0.921]; SD 0.870; NY 0.872 (6 ice photos); MI 0.736 (8 ice photos) | descriptive |
| H4 worst gages | 9 gages with ≥ 3 errors hold 45 of 131 errors (34%) in 21% of photos; Duck Creek (WI) 11/110 and Wurches Creek (WI) 11/56 lead | descriptive |

Notes. Errors are not spread evenly: a few rivers account for a third of them, which matters for two earlier
results. (1) The conformal and Learn-then-Test guarantees hold on average over photos, not for every river; the
gage-level Hoeffding bound in A3 was already too loose to certify single gages. (2) Per-camera fixes (calibration
or adaptation on a camera's own unlabelled stream) now have a measured reason to exist; they were rated low value
earlier and are not tested here. Against expectation, March–April photos have *fewer* errors than mid-winter ones
(the breakup-noise idea in B3 was not shown either). At the worst gages the errors are a mix: wrong ice labels on
open-looking photos, partial ice, unusable photos and plain model mistakes (per-gage counts in
`results/depth_sites_summary.txt`; verdicts are AI-made). MI and NY rest on 8 and 6 ice photos.

## Figures (`src/depth_figures.py`, from the verified result files)
- `figures/fig_depth_reliability.{png,pdf}`: held-out reliability, raw v1 vs Platt (A1).
- `figures/fig_depth_risk_coverage.{png,pdf}`: error on accepted photos vs coverage, with the frozen Learn-then-Test point (A3).
- `figures/fig_depth_season.{png,pdf}`: three camera-winters picked by rule (HMM daily BA at the 90th / 50th / 10th
  percentile of 59): Pine R. WI 2024-25 (0.97), White Earth R. ND 2025-26 (0.90), Minnehaha Cr. MN 2024-25 (0.52;
  USGS marks two ice periods the camera never shows). Daily calibrated P(ice), HMM posterior, and bands for HMM
  state, uncalibrated cut and USGS proxy.
- `figures/fig_depth_gages.{png,pdf}`: per-gage error rate vs photos per gage with a binomial 95% funnel around the
  overall 6.8% (H1); 4 of 125 gages sit above it.

## What was adopted (2026-11-30, after the results)
Rule for adopting: the method passed its frozen rule **and** there is a clear reason it should work (not a single
lucky number). Adopted ones are in `src/v1_uncertainty.py` (fitted on dev out-of-fold v1 scores only;
`models/v1_uncertainty.json`) and shown by `src/try_model.py --model v1` (and `--season`).

| Method | Adopted? | Why |
|---|---|---|
| Platt calibration | **yes** | passed (Brier CI < 0); a linear probe is expected to need only a small monotone fix |
| 95% class-conditional conformal set | **yes** | coverage held on held-out photos at both α, including the 235 photos on 44 gages never in dev (α 0.05: ice 0.971, open 0.946; post-hoc); the method guarantees coverage only if new gages resemble dev, which is why it was checked |
| Learn-then-Test review flag (0.19) | **yes**, replaces 0.194 for v1 | passed (3.5% held-out error); about half the errors (14 of 29) sit in the flag band |
| Sticky HMM daily ice state | **yes**, for stability | D rule met, but G post-hoc: accuracy equals an uncalibrated-cut baseline (+0.007, n.s.); it is kept because it gives the same accuracy with a steadier record (1.1 ice periods per winter vs 1.9 for a 7-day median and 5.5 unsmoothed) |
| HMM ice-on / ice-off dates | shown with a warning only | not better than a plain threshold (rule not met) |
| Label-noise rates (α, β) | reported, not used in the model | a measurement; waits for Connor's noise audit |
| Noise-robust / pruned retraining | **no** | no gain (ablation) |
| Usability gate | **no** | rule narrowly not met; same photos used to fit it |
| Breakup-noise claim, USGS-later sign | **no** | not shown / opposite sign |
| Patch maps, SigLIP zero-shot | not built | untested; patch maps have no region labels to check them against |

## E. Not run
Patch maps (linear-probe CAM) and the zero-shot SigLIP baseline need a Colab re-embedding.
