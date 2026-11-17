# Phase 3 protocol: frozen before the locked test set is touched

<!-- AI-assisted (Claude), 2026-11-17, see ai_log.md -->

**Written 2026-11-17 by Claude, under Connor's delegation ("you choose. do the best option").**
**Written before any locked-test image was downloaded, embedded or scored.** The evidence behind each
choice is in `reports/Phase 3 test design.md`. Changing anything below after the test is scored is a
*deviation*: it must be dated, explained and reported next to the pre-specified result, never in place of it.

## 0. Frozen inputs

| Item | Value |
|---|---|
| Splits | `results/splits.csv`, MD5 `cccf191b02c536682cfbaa8f6bf4253d` |
| Locked test groups | `results/locked_groups.csv`, MD5 `55e68f944de96e59ed49eb4ea2175154` |
| Test set | 39 gages = 39 groups, 209 images (62 ice, 147 open); 20 of the 39 gages have any ice image; 199 have an FDD value; 80 are in the month-matched subset |
| Dev set | 246 gages, 1,350 images (286 ice) |
| Code | the git commit that adds this file |

## 1. Candidates and how each is trained for the test

All candidates are trained on **all 1,350 dev images**, using exactly the procedure that dev
cross-validation evaluated inside each training fold:

- **Logistic-regression candidates** (month-only, FDD net, FDD cumulative, ResNet-18 probe, ResNet-18 +
  FDD fusion, DINOv2 probe, DINOv2 + FDD fusion): `lr_cv.choose_C` (inner 3-fold GroupKFold on gage
  group, C from {0.001, 0.01, 0.1, 1, 10}), scaler (and PCA-32 for fusion) refit on all dev,
  class-balanced weights, **threshold fixed at 0.5**. Frozen backbones are the same weights as dev.
- **LP-FT ResNet-18**: seeds 0, 1, 2, each trained on all dev with the same inner group split for early
  stopping that every dev fold used. Seed 0 enters the paired comparisons (as on dev); the 3-seed mean
  and range are reported. No seed is chosen by score; no probability ensemble (dev never evaluated one).
- Nothing is tuned on test: no threshold, C, epoch count, crop, feature or model choice.

## 2. Primary analysis (pre-specified)

- **Primary model:** DINOv2-small probe (best on dev under the rule fixed in Phase 2).
- **Primary metric:** balanced accuracy at threshold 0.5, on all 209 test images.
- **Two primary comparisons** (paired, same images):
  1. DINOv2 probe minus month-only baseline (all 209 images).
  2. DINOv2 probe minus FDD-net baseline (the 199 images with an FDD value).
- **Uncertainty:** paired bootstrap resampling whole gage groups, B = 2,000, seed 1, percentile 95% CI.
  The two-sided bootstrap p-value is 2 × the smaller share of resampled differences on either side of 0,
  and the two p-values get a **Holm correction** (family of 2, α = 0.05). A resample containing only
  one class is dropped, and the number dropped is reported.
- **Wording:** report "difference [95% CI]". A primary comparison "holds on new rivers" only if its
  Holm-adjusted p < 0.05 **and** its difference is positive. Call it held-out-site testing within the
  USGS camera network, not "validation".

## 3. Secondary analyses (descriptive only, no significance claims)

- Every other candidate and pair: DINOv2 vs LP-FT, fusion vs probe, ResNet-18 probe vs LP-FT, etc.
- Subsets: month-matched (80 images) and Jan–Feb; per-month table; per-site dot plot.
- Metrics: macro-F1, ROC-AUC, PR-AUC, recall per class, confusion matrices.
- Dev cross-validation and test results are always shown **side by side**.

What the test can and cannot show (stated in advance): with 62 ice images in 20 sites, balanced-accuracy
CIs will be about ±0.06–0.08. The test can confirm that images beat the season-only and physics baselines on
new rivers. It is **not expected to rank** DINOv2 against LP-FT (0.90 vs 0.87 on dev).

## 4. If test disagrees with dev

No re-tuning, re-selection or threshold change. Report dev and test side by side. Run descriptive
diagnostics only: month mix, ice share, per-site accuracy, a gallery of misclassified images. If a genuine
pipeline **bug** is found (wrong file, wrong crop, label join error), fix it, rerun once, and report both
numbers with a dated deviation note. A bad score is not a bug.

## 5. One-time scoring safeguard

`src/score_test.py` writes `results/phase3_test_SCORED.txt` (time stamp + input hashes) on its first run
and refuses to run again while that file exists, unless it is given `--deviation "<reason>"`. That flag
writes its outputs to a separate, dated folder and never replaces the first results.

## 6. Shortcut tests (dev images only; decision rule fixed now)

The question: does the model read the **water surface**, or the banks, trees and sky (which carry season)?

- **Masks without drawing:** each camera is fixed, so one water mask per site is made from one open-water
  image, using SegFormer-b0 (ADE20K: water, river, sea and lake classes merged). Per-image masks would fail
  because ADE20K has no ice or snow class. Each mask is accepted or rejected by eye from a thumbnail; the number
  rejected is reported. Images from rejected sites are left out of the shortcut tests only.
- **Variants** of each dev image, scored by the dev **fold model that never saw its site**:
  water-only and background-only, each with three fills (grey, heavy blur, tiled background), plus
  **same-site swaps**: the water region of an ice date pasted onto the banks of an open date and the
  reverse, with same-class swaps as the paste-artefact control.
- **Background-only classifier:** a probe trained on background-only embeddings, compared with the
  month-only baseline (if it is no better, the banks mostly carry season).
- **Decision rule:**
  - "Uses the water": for the DINOv2 probe, water-only balanced accuracy is higher than
    background-only under **all three fills**, **and** in the cross-class swaps the prediction
    follows the water in more than half of the images, with the same-class control above 0.80.
  - "Background shortcut": background-only beats water-only under all three fills, **and** swaps follow
    the water less than half the time.
  - Otherwise "inconclusive", with the numbers reported.
- **Attribution** (Grad-CAM energy inside the water mask divided by the mask's area share, per class) is
  supporting evidence only. Raw DINOv2 attention maps are not used (artefact tokens; Darcet et al. 2024).

## 7. Already-run dev checks (recorded before the test is touched)

`src/phase3_dev_checks.py` → `results/phase3_leakage.csv`, `phase3_site_id.csv`, `phase3_temporal.csv`.
These are dev-only and do not change any choice above.

## 8. Corrections and deviations (added 2026-11-17, after scoring; the text above is unchanged)

Found by an independent AI review after the test was scored. None changes a primary result.

- **Line 6 overstates the isolation of the test set.** The locked-test photos were downloaded, quality-checked
  and looked at (crop checks, camera overview) in Phase 1, together with the dev photos. Accurate wording: this
  protocol was committed **before any test image was embedded, predicted or scored**, and no test label was
  read until the single scoring run.
- **Section 6, masks:** the code makes each site mask by majority vote over **all** open-water dev frames of the
  camera, not from one open-water image. Frames of a different size are resized to the mask, which misaligns the
  mask on 3 frames of one accepted camera (WI Wolf River at New London). Dropping that camera leaves the verdict and
  numbers essentially unchanged (`analyze_shortcuts.py --drop-misaligned`).
- **Section 6, blur fill:** the removed region is replaced by a blur of itself, so it keeps that region's mean
  colour (for example the white of ice). The blur arm is therefore not a clean "background only" or "water only"
  test. The verdict does not depend on it, because the rule requires all three fills.
- **Section 6, eye check:** done by the AI after the variant predictions had been computed but before any summary
  of them existed, so it was not blind to the existence of results. The all-masks run (no eye check) gives the
  same verdict.
- **Section 5:** `phase3_test_per_month.csv` was rebuilt in place after scoring to add its missing month column.
  Every value is identical (checked by script, and reproduced from a clean checkout).

Added after a second, project-wide review (2026-11-17):
- **Section 1:** the FDD and fusion candidates train on the 1,276 dev images that have AFDD, not all 1,350
  (rows without AFDD are skipped, exactly as in dev CV).
- **Section 3:** the confusion matrices and the per-site dot plot promised here were first missing; they are now
  made from the committed test predictions (`results/phase3_test_confusion.csv`, `figures/fig_per_site.png`).
  No new scoring.
- **Section 3, April:** the test set has no ice in April, so April ice recall and macro-F1 are undefined. The
  scoring code first wrote 0 for them; `eval_utils.summary` now writes NaN, and the per-month file was rebuilt
  (only those 20 cells changed).
- **Section 6, probes on grey-fill variants:** they were trained on variants from all 244 masked cameras, including
  the 99 rejected by the eye check; only their evaluation rows are restricted to accepted sites.
- **Section 6, mask sizes:** besides Wolf River, four accepted cameras have one frame 2 px taller than the mask
  (negligible).
- **Section 0:** the frozen MD5s were taken on Windows (CRLF line endings) while git stores the files with LF;
  `score_test.md5` now hashes the content in CRLF form on any computer, so the check also works on Mac, Linux and
  Colab. The frozen values are unchanged.
