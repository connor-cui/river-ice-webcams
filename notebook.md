# Lab notebook — River ice from USGS webcams (ISEF 2027)

Rules for this notebook:
- One dated entry per working session (YYYY-MM-DD), written by Connor in his own words.
- Record decisions, the reason behind them, and anything surprising. Never delete old entries; add a correction under a new date instead.
- Log every data download (what, from where, when). The first data entry must come after Forms 1, 1A and 1B are signed.

## Decisions log

| Date | Decision | Why | Changed later? |
|---|---|---|---|
| | | | |

## Gate status

| Gate | Pass condition (from my research plan) | Status | Date |
|---|---|---|---|
| G0 | Forms 1, 1A, 1B signed; SRC chair asked; API key works | key works; forms deferred (not for ISEF yet) | 2026-11-16 |
| G1a | Paired-visit count above my threshold | pass (473 ice visits at camera gages) | 2026-11-16 |
| G1b | ≥60% visits paired; ≥75% labels agree on ~50 pairs | pass (82% paired after the final crew-free rules; 89% agree first, 93% on the redo with crew-free frames; AI-checked) | 2026-11-16 |
| G1 | ≥150 usable ice images + enough Nov–Apr open | pass (final data: 348 ice / 1,212 open pass QC; 348 / 1,211 after one frame per gage per day) | 2026-11-16 |
| G2 | Pipeline runs on Colab; beats majority class on site-grouped validation | pass (final dev run below) | 2026-11-17 |
| G3 | Comparison table with CIs; locked test sites scored once | pass (scored once 2026-11-17T17:34; both primary comparisons hold) | 2026-11-17 |

---

## 2026-11-16

**Did today:**
- (Connor: write what you did, e.g. read docs/plan.md, emailed SRC chair, requested API key)

**Project setup (with Claude, logged in ai_log.md):** created folders, .gitignore, .env.example.

**AI-recorded facts and results (Claude ran Phase 1 at my request; see ai_log.md). Check these and add your own interpretation:**
- G0: API key works (v1 field-measurements HTTP 200, 4,000 requests/hour). Forms skipped for now because I said the project isn't entered in ISEF yet.
- Surprise: the NIMS camera API stays limited to 2,000/hour per connection even with the key, so image lookups go through S3 instead.
- Labels: 21,046 Nov–Apr visits (lat ≥42 + Alaska, winters 2023-24 to 2025-26). The full `control_condition` vocabulary has 16 values, including "Unspecifed" (USGS's own spelling). Every visit uses one condition (0 conflicts in 14,698 records at camera gages).
- G1a: 501 Ice-Cover and 1,717 Clear visits at 160 / 322 camera gages, after each camera's install date. PASS (floor ~150).
- G1b pilot (MN 2024-25): 136/160 visits paired with a photo within 60 min = 85% (≥60% needed). Blind visual check of 25 ice + 25 open (seed 2026, by Claude): 42/44 clear calls agree = 95%; 84% if the 6 "unclear" count as misses. PASS. Every "Clear" looked open; the problems were all on the ice side, which fits "control section ≠ camera view".
- Decision: overlay crop changed from ~25 px to 45 px (measured on 10 cameras; text reaches ~42 px).
- Finding: a low Laplacian variance mostly means smooth snow-covered ice, not blur, so the blur filter (100) removes ice frames preferentially; the threshold isn't raised. Fogged lenses aren't caught: a known limitation.

**Refinement pass 2 (independent AI review) and final Phase 1 numbers:**
- The first blind check showed the burned-in date on each tile, and month predicts the label, so it wasn't truly blind. Redone on cropped tiles (seed 7): 41/46 = 89% (82% strict). The drop from 95% suggests the date had inflated the first check. Caveat: Claude had seen some of these images before.
- New rules: drop visits whose readings span > 120 min (2,080 visits, −5% ice, −12% open); keep only visits between camera install and its newest image; drop the duplicate records the API returns (284).
- Decision: overlay crop is now **100 px** for all cameras (120 px for two Alaska cameras). Checking all 324 cameras found text down to ~90 px on 25 of them, and overlays change format over time.
- Full pairing: 1,870/2,230 visits = 84% paired (1,742 within 30 min). After QC: **365 ice, 1,226 open** (+176 shore, 12 anchor) at 133 / 267 gages in 14 states. QC fail rate: ice 5.9%, open 4.7%.
- **Open question for me: the season shortcut.** Ice is mostly Dec–Feb; open is mostly Nov, Mar, Apr. In Dec–Feb alone: 289 ice vs 330 open. Options: (a) Dec–Feb only, (b) match months between classes, (c) keep everything + a month-only baseline + results by month.
- Leakage notes for Phase 3: 157 gages have only open visits and 21 only ice, so splits must be grouped by site; a few same-day duplicate visits need de-duplication.

**Decision (made by Claude at my request: "do the optimal method of your choice"; basis: reports/Season confound and class balance.md):**
- Class balance: keep every ice/open image at the natural ratio (~1:3.4); no undersampling. Use ONE correction per model: class weights recomputed in each training fold (or a threshold tuned on an inner site-grouped split, never both).
- Season shortcut: train on all months, but (1) every model must beat a month-only baseline on the same folds; (2) report results per month, with Jan–Feb as the fair test; (3) also score a month-matched evaluation subset (equal ice/open per month inside each test fold). Optional later arm: train on month-matched data and compare.
- Splits: one frame per gage per day; ~20% of gages locked as the final test set (StratifiedGroupKFold, 5 splits, fold 0, stratified by label × season bin, seed 20261116), scored ONCE at the end; the other gages are split into 5 site-grouped dev folds with the same seed. Main task = ice vs open; shore/anchor kept aside for a later secondary analysis.

**Splits and baselines (AI-run, 2026-11-16):**
- results/splits.csv (seed 20261116): locked test = 55 gages / 318 images (73 ice), NOT to be scored until the end. Dev = 235 gages in 5 folds of ~255 images (58–59 ice each). Month-matched eval subset: 534 dev / 130 test images.
- Dev baselines (out-of-fold, site-bootstrap 95% CI): majority 0.50. Month-only: bal. acc. 0.765 [0.73, 0.80], ROC-AUC 0.81 on all dev, but 0.50 on the month-matched subset and 0.50 in Jan–Feb.
- So: an image model must beat 0.765 on all dev images, and anything above 0.50 on the month-matched / Jan–Feb subsets is signal that doesn't come from the season.

**Phase 2 started (AI-run, 2026-11-16):**
- Weather: IEM ASOS daily max/min, 2022-10-01..2026-04-30; nearest station within 50 km with archive from ≤2022-10-01 (median 14 km). 32 of 298 gages have no station → 81 of 1,590 images (5%) lack AFDD (mostly NY); FDD comparisons use only images that have it.
- AFDD rules: Tmean = (max+min)/2; fill gaps ≤2 days; drop a station-winter if >5% missing (934/1012 valid) → next-nearest station; value from the day BEFORE the visit; two versions (cum, net).
- Within every month ice visits have higher AFDD_net than open (Jan median 325 vs 190, Feb 651 vs 203).
- FDD-only baseline (dev, out-of-fold): fdd_net bal. acc. 0.63 all / 0.675 month-matched / 0.73 Jan–Feb. Beats month-only by +0.18 [+0.11, +0.24] (matched) and +0.23 [+0.18, +0.27] (Jan–Feb), but loses on all data (−0.14), because a single threshold can't fit March–April thaw. Within-month ROC-AUC 0.80–0.99. fdd_net > fdd_cum on every subset.
- Idea for later (not started): a physics model that also uses recent warmth (thaw degree days) for breakup.
- Colab: notebooks/phase2_colab.ipynb + data/processed/colab_phase2.zip (dev images ONLY, 136 MB; locked test excluded). Input 224×448 instead of 224×224 (frames are ~2.4:1). Smoke-tested locally on 80 images (code runs; not results).

**Frozen-feature image models, run on the laptop CPU (AI-run, 2026-11-16; results/results_probe_local.csv):**
- Balanced accuracy, dev out-of-fold [site-bootstrap 95% CI], all / month-matched / Jan–Feb:
  - ResNet-18 probe 0.824 [0.79, 0.85] / 0.788 / 0.798
  - DINOv2-small probe 0.902 [0.88, 0.93] / 0.876 [0.84, 0.91] / 0.901 (ROC-AUC 0.955 / 0.931 / 0.950)
  - DINOv2 + FDD fusion 0.904 / 0.880 / 0.903 (fusion adds ~nothing over the image alone)
- **Gate G2: PASS** (the pipeline runs end to end; the image models beat majority and month-only on site-grouped validation). Beating month on the month-matched and Jan–Feb subsets means the model isn't just reading the season.
- The model is a ViT (DINOv2) rather than a CNN, so if it stays the best, say so honestly (plan.md). LP-FT ResNet-18 is running on Colab for the CNN comparison.

**Colab run (AI-run via Chrome on connor.cui9@gmail.com, 2026-11-16; Python 3.13.16, Tesla T4):**
- Google Drive mounting failed twice (the pop-up step), so the notebook was changed to need no Drive: package uploaded to session storage, images fetched from USGS S3 and cropped in Colab, results downloaded as phase2_results.zip → results/colab_phase2/.
- Colab reproduced the laptop probes (DINOv2 0.898 vs 0.902; ResNet-18 0.826 vs 0.824): an independent check on different hardware and Python versions.
- LP-FT ResNet-18 took 15 min for 5 folds (~10 s/epoch, early stopping after 8–19 FT epochs).
- Balanced accuracy, dev out-of-fold, all / month-matched / Jan–Feb:
  - month 0.765 / 0.50 / 0.50; FDD 0.63 / 0.68 / 0.73
  - ResNet-18 probe 0.826 / 0.798 / 0.806; ResNet-18 fusion 0.816 / 0.769 / 0.771
  - **LP-FT ResNet-18 0.851 [0.82, 0.88] / 0.820 / 0.856**
  - **DINOv2 probe 0.898 / 0.875 / 0.898; DINOv2 fusion 0.902 / 0.880 / 0.906**
- Gate G2: PASS (also confirmed by the notebook's own check).
- Reading: fine-tuning helps the CNN (+0.025 over its frozen probe), but the frozen ViT (DINOv2) is still best. Adding FDD helps DINOv2 by ~0 and hurts ResNet-18 slightly. Paired CIs in results/phase2_paired.csv.

---

## 2026-11-16 (later) — Corrections and refinement rounds 1–2 (recorded by Claude; see ai_log.md)

**Labelling AI-written lines above.** These lines in the entries above are Claude's interpretations, not my
conclusions: the "Decision (made by Claude…)" block; "So: an image model must beat…"; "…means the model isn't
just reading the season"; and "Reading: fine-tuning helps the CNN…". I'll write my own conclusions.

**Number corrections (version-1 data):** images without AFDD were 87 of 1,590 (not 81); 290 gages in the splits
(not 298); FDD month-matched balanced accuracy was 0.6745 → 0.67 (not 0.68). The G1a count is 501 Ice-Cover visits
before the 120-minute span rule, 473 after it. Two version-1 claims don't hold up under paired tests: "fine-tuning
helps" (+0.025, CI includes 0) and "FDD hurts ResNet-18" (−0.005 on the same images, CI includes 0).

**Everything from version 1 onward is superseded** by the corrected pipeline below (version-1 manifests in
data/processed/archive_v1_nearest_frame/, results in git history).

**Changes made after two independent AI reviews:**
- Photos are chosen **when the crew isn't there**: 45–80 min before the first reading, or 20–80 min after the last.
  The nearest-in-time photo often showed hydrographers on the ice ("people = ice" shortcut). Eye check of
  24 ice frames per window: crews in ~15% at 20–45 min before, ~0–4% in the windows now used (a known limitation).
- **Bottom-of-frame text** cropped on 23 cameras (+1 found later: AK Willow); top crop stays 100 px (120 px for 2 AK cameras).
- **4 "STANDPIPE" cameras** filmed an instrument, not the river; they're excluded (their gages have river-view cameras).
  One frame pointing at the sky (Yahara at Stoughton) is excluded. Every camera checked by eye (camera_overview.py).
- **Splits:** gages within **10 km** are one group. **The locked test set contains only the 39 round-0 test gages
  that no model has ever scored** (results/original_test_gages.csv), ≥10.3 km from any dev gage; 216 images
  (66 ice). The first redraw had moved 39 already-scored gages into test, so it was rejected
  (results/locked_groups_REJECTED_round1_test_had_seen_gages.csv). The lock is results/locked_groups.csv and is never recomputed.
- **FDD:** one weather station per gage-winter; Nov–Mar must be complete; day-before uses the local date; all states searched.
- **Statistics:** every logistic model (month, FDD, probes, fusion) is tuned the same way (C on an inner group-wise
  split, threshold 0.5 with class weights; a tuned threshold would stack two corrections). Bootstrap resamples
  gage groups; paired tests report the observed difference; comparisons are fixed in advance in analyze_phase2.py;
  LP-FT runs 3 seeds (paired tests use seed 0). PR-AUC and confusion matrices added.
- high_conf back to ≤30 min (plan.md).
- Deviation from plan.md: input 224×448 (frames are ~2.4:1); threshold fixed at 0.5 (see above).

**Label check on the corrected frames (Claude, blind, cropped tiles, 25 ice + 25 open dev images across states, seed 11):**
39/42 clear calls agree = 93% (78% if the 8 unclear count as misses). All 3 disagreements are Ice-Cover labels that
look open. (3 of the 8 unclear were standpipe images, since excluded.) Still AI-checked: my own check is the gold standard.

---

## 2026-11-17 — Final Phase 2 dev results on the corrected data (recorded by Claude; facts only)

**Data used:** 1,559 ice/open images (crew-free frames, crops, QC) → dev 1,350 images (286 ice) in 5 group-wise
folds; locked test 209 images (62 ice) at 39 never-scored gages, **not scored**. All 34 pipeline checks pass
(`src/verify_pipeline.py`).

**How the run happened:** frozen probes + fusion on the laptop CPU (`run_probes_local.py`); LP-FT ResNet-18 on
Colab (T4, Python 3.13.16), one seed per cell (~12 min each). A first Colab session died when the tab was reloaded
(probably Chrome memory saving), so results are now saved per seed. Seeds 0–1 were downloaded from Colab's Files
panel; seed 2's predictions were copied from the notebook output and checked against an image-order MD5,
the count, the sum and an order-sensitive hash (all matched; values rounded to 5 decimals).

**Balanced accuracy, dev out-of-fold (results/phase2_comparison.csv), all / month-matched / Jan–Feb:**

| Model | All dev | Month-matched | Jan–Feb |
|---|---|---|---|
| Month only | 0.760 | 0.500 | 0.500 |
| FDD net | 0.629 | 0.672 | 0.718 |
| FDD cumulative | 0.533 | 0.643 | 0.677 |
| ResNet-18 probe | 0.838 | 0.793 | 0.819 |
| ResNet-18 + FDD fusion | 0.836 | 0.789 | 0.815 |
| LP-FT ResNet-18, seed 0 | 0.862 | 0.841 | 0.869 |
| LP-FT, 3 seeds mean ± SD | 0.868 ± 0.008 | 0.840 ± 0.004 | 0.866 ± 0.005 |
| DINOv2 probe | 0.903 | 0.869 | 0.885 |
| DINOv2 + FDD fusion | 0.895 | 0.859 | 0.871 |

**Paired group-bootstrap differences (results/phase2_paired.csv; 36 intervals, so single borderline ones are weak):**
- Every image model minus month: positive on all three subsets; no CI includes 0.
- Fusion minus its own probe: −0.011 to +0.003; every CI includes 0.
- Fusion minus FDD alone: +0.10 to +0.27; no CI includes 0.
- LP-FT (seed 0) minus ResNet-18 probe: +0.024 all dev (CI includes 0); +0.048 month-matched and +0.050 Jan–Feb (CIs just exclude 0).
- DINOv2 probe minus LP-FT: +0.041 all dev (CI excludes 0); +0.028 and +0.016 on the other two (CIs include 0).

**Per month, DINOv2 probe (results/phase2_per_month.csv):** balanced accuracy 0.77 (Nov, only 7 ice), 0.87 (Dec),
0.90 (Jan), 0.87 (Feb), 0.86 (Mar), 0.98 (Apr, only 6 ice).

**Notes from the final independent review (recorded by Claude):**
- Sample sizes: month and image-only rows use all 1,350 dev images; FDD and fusion rows use the 1,276 with AFDD
  (month-matched 542 vs 512; Jan–Feb 372 vs 353). So "probe 0.903 vs fusion 0.895" isn't like-for-like; the paired
  difference on the same 1,276 images is −0.008 [−0.024, +0.007].
- **Deviation from plan:** the locked test set is 39 of 285 gages (13.7%) and 209 of 1,559 images (13.4%), not
  the planned ~20%, because only never-scored gages ≥10 km from any dev gage were allowed into it.
- The comparisons in analyze_phase2.py were fixed before the final run but after the first-round results had
  been seen, so they are not pre-registered. DINOv2 is printed per month only as an example; all models are in
  phase2_per_month.csv.
- Seed-2 check values (printed by Colab, matched by the rebuilt file): image-order MD5
  ed1a8e1defa1c05c4de079384c9b5336, n = 1350, sum = 506.07565, hash (h = (31h + round(1e5·p)) mod 1e9+7) = 424167426.
  Its predictions correlate 0.84 with seed 0 and 0.88 with seed 1; no value lies within 5e-6 of 0.5, so rounding
  can't flip a prediction.
- The pipeline check script has 35 checks (not 34 as written above).

**Not done yet / for me:** my own conclusions; fill in the Decisions log above; my own blind label check; Grad-CAM / masking shortcut tests,
the leakage demo and the single locked-test scoring (Phase 3).

**Questions / to check:**
- When does "experimentation" begin for my project? (asked SRC chair on ____; answer: ____)

**Next:**
-

## 2026-11-17 — Phase 3 dev-only checks and the frozen test protocol (recorded by Claude; facts only)

**Protocol:** `docs/phase3_protocol.md` was written and committed **before any locked-test image was embedded,
predicted or scored** (the test photos themselves were downloaded and QC-checked in Phase 1; see protocol section 8). It fixes the primary model (DINOv2 probe), metric (balanced accuracy at 0.5), two primary
comparisons (DINOv2 − month, DINOv2 − FDD net; Holm), the one-time scoring safeguard and the shortcut-test decision
rule. Background: `reports/Phase 3 test design.md` (deep research).

**Leakage demo (results/phase3_leakage.csv; same images and tuning, only the fold rule changes; 5 seeds each):**

| Model | Site-group folds (locked) | Site-winter folds | Random image folds |
|---|---|---|---|
| DINOv2 probe | 0.903 [0.880, 0.924] | 0.911 ± 0.003 | 0.917 ± 0.004 |
| ResNet-18 probe | 0.838 [0.804, 0.868] | 0.847 ± 0.004 | 0.865 ± 0.006 |
| 1-nearest-neighbour look-up (DINOv2) | 0.830 [0.801, 0.857] | 0.839 ± 0.006 | 0.860 ± 0.007 |
| Site memory (never looks at the image) | 0.500 | 0.706 ± 0.011 | 0.732 ± 0.008 |

- DINOv2 gap, random seed 0 minus site-group: +0.011 [−0.003, +0.026] (paired group bootstrap).
- Site-ID probe (results/phase3_site_id.csv): the DINOv2 embedding names the site for 95.4% of 945 images from 99
  sites (chance 2.1%), so the embeddings do recognise each camera.
- "Site-winter folds" = a site can be in training, but only from other winters.

**Across-winter checks (results/phase3_temporal.csv; DINOv2 probe):**

| Train → test | Images | Forward-in-time | Main site-group CV, same images |
|---|---|---|---|
| 2023-24 → 2024-25 | all 453 (117 ice) | 0.844 [0.797, 0.891], AUROC 0.938 | 0.896, AUROC 0.953 |
| 2023-24 → 2024-25 | 134 from unseen groups (35 ice) | 0.835 [0.743, 0.924] | 0.887 |
| 2023-25 → 2025-26 | all 568 (137 ice) | 0.915 [0.888, 0.940], AUROC 0.963 | 0.905, AUROC 0.958 |
| 2023-25 → 2025-26 | 65 from unseen groups (26 ice) | 0.910 [0.837, 0.980] | 0.872 |
| size-matched control: 329 random 2025-26 images (32 ice) → 2024-25 | all 453 | 0.862 (5 seeds 0.844–0.877), AUROC 0.944 | — |

- Ice share per dev winter: 2023-24 9.7% (32/329), 2024-25 25.8%, 2025-26 24.1%.
- The 2023-24-only model is trained on 329 images with 32 ice; the size-matched control trained on the same
  number of images from a *later* winter scores about the same on 2024-25.

## 2026-11-17 — Phase 3 results: shortcut tests (dev) and the locked test set, scored once (recorded by Claude; facts only)

**Shortcut tests on dev (results/phase3_shortcut_summary.csv; protocol section 6).** One SegFormer-b0 water mask per
camera from its open-water dates; 244 cameras had a mask. The masks were eye-checked **by Claude** from thumbnails
**before** the test set was scored: 145 accepted, 99 rejected (results/phase3_mask_review.csv). 828 dev images
(151 ice) at accepted sites. Each variant is scored by the dev fold model that never saw its site.

| DINOv2 probe | grey fill | blur fill | tiled fill |
|---|---|---|---|
| Original photo | 0.913 | | |
| Water only | 0.904 | 0.870 | 0.873 |
| Background only | 0.764 | 0.789 | 0.730 |

- Same-site swaps, DINOv2: the prediction follows the water in 69.4% [61.7, 77.8] of cross-class swaps (ice water on
  open banks 69.5%; open water on ice banks 69.3%); same-class control accuracy 0.931.
- ResNet-18 probe: water only 0.736–0.776 vs background only 0.652–0.710; follows water 61.7%; control 0.885.
- Probes trained on grey-fill variants (site-grouped CV): water-only DINOv2 0.904 (month-matched 0.896);
  background-only DINOv2 0.737 (month-matched 0.671); month only on the same images 0.757 (month-matched 0.498).
- Grad-CAM (supporting only): attribution share in the water / water area share, median: ice images 1.13 (DINOv2),
  1.09 (ResNet-18); open images 0.90 and 0.82.
- **Decision rule (fixed in advance): "uses the water" for both models.** Sensitivity with all 244 masks (no eye
  check): same verdict, smaller gaps (DINOv2 follows water 62.0%; results/phase3_shortcut_summary_allmasks.csv).
- Colab-recomputed fold models agree with the laptop ones (DINOv2 predictions agree on 99.6% of dev images).

**Locked test set (results/phase3_test_*.csv; scored once at 2026-11-17T17:34:07 by `score_test.py score`).**
209 images (62 ice) from 39 gages; 20 gages have any ice image. All models trained on all 1,350 dev images (FDD and fusion models: the 1,276 that have AFDD).

| Model | Dev (CV) | Test, all | Test, month-matched (80; FDD rows 78) | Test, Jan–Feb (58; FDD rows 56) |
|---|---|---|---|---|
| Month only | 0.760 | 0.768 [0.686, 0.844] | 0.500 | 0.500 |
| FDD net (199 images) | 0.629 | 0.626 [0.542, 0.707] | 0.628 | 0.700 |
| ResNet-18 probe | 0.838 | 0.857 [0.768, 0.924] | 0.862 | 0.869 |
| LP-FT ResNet-18, seed 0 | 0.862 | 0.867 [0.812, 0.916] | 0.837 | 0.839 |
| LP-FT, 3 seeds mean (range) | 0.868 | 0.885 (0.867–0.896) | 0.854 | 0.847 |
| DINOv2 + FDD fusion (199) | 0.895 | 0.957 [0.922, 0.987] | 0.936 | 0.931 |
| **DINOv2 probe (primary)** | 0.903 | **0.941 [0.901, 0.975]** | 0.913 | 0.919 |

**Primary comparisons (pre-registered, Holm over 2, paired group bootstrap B = 2,000):**
- DINOv2 − month only: **+0.172 [+0.085, +0.260]**, bootstrap p < 0.001 (0 of 2,000 resamples ≤ 0; smallest resampled difference +0.028), Holm p < 0.002 → holds.
- DINOv2 − FDD net (199 images): **+0.319 [+0.239, +0.405]**, bootstrap p < 0.001 (smallest resampled difference +0.178), Holm p < 0.002 → holds.

**Secondary (descriptive, CIs only):** DINOv2 − LP-FT seed 0 +0.073 [+0.023, +0.129]; DINOv2 − ResNet-18 probe
+0.084 [+0.038, +0.143]; fusion − DINOv2 probe +0.012 [−0.015, +0.045]; LP-FT − ResNet-18 probe +0.011 [−0.056, +0.094].

**Diagnostics (descriptive only, per protocol section 4):**
- Test is higher than dev for DINOv2 (0.941 vs 0.903); the test CI [0.901, 0.975] still overlaps the dev CI [0.880, 0.924].
- Per month (DINOv2): Nov 0.977, Dec 0.849, Jan 0.881, Feb 0.955, Mar 0.950; April has 57 test images and **no
  ice**, so only open-water recall applies there (0.965).
- Sites with DINOv2 accuracy < 0.75: two Alaska glacial rivers (1 open image each, both called ice) and one WI site
  (2 of 3 right).
- Example gallery (figures/fig_examples.png): the "miss" (labelled ice) shows open water with floating slush; the
  "false alarm" (labelled open) shows a partly frozen pool. This is an observation on two images, not a measured
  rate; it fits the known limit that the crew code describes the gage control, not the camera view.
- Fix after scoring (2026-11-17): `phase3_test_per_month.csv` was missing its month column (pandas index dropped).
  Rebuilt from the committed predictions; every number identical (checked by script). No metric changed.

**Not done / for Connor:** his own conclusions; Decisions log; his own blind label check; his own look at the
mask sheets (`results/phase3_shortcut/mask_sheet_*.jpg`) if he wants to replace the AI eye check;
`docs/limitations_draft.md` is an AI-drafted fact list for him to rewrite.

## 2026-11-17 — Independent review of Phase 3 and clean-checkout rerun (recorded by Claude; facts only)

**Clean-checkout rerun:** a fresh `git clone` in a scratch folder, given only the cached embeddings and
`visit_fdd.csv` (no images), reran `baselines.py`, `phase3_dev_checks.py`, `score_test.py predict`,
`analyze_phase2.py`, `analyze_shortcuts.py` (both modes) and the test scoring (into a separate throwaway folder).
**Every output was byte-identical to the committed files.** (`baselines.py` needed a path line to run under
`python -I`; fixed, and no output changed.)

**Independent AI review (read-only):** no defect changes a headline number or verdict. It re-implemented the paired
bootstrap and reproduced +0.172 [+0.085, +0.260], +0.319 [+0.239, +0.405] and +0.073 [+0.023, +0.129], reproduced the LR
test probabilities exactly, and confirmed that no test label entered any choice. Its findings and what was done:
- Protocol line 6 said "before any locked-test image was downloaded": wrong (the photos were downloaded in Phase 1).
  The correction is protocol section 8; the sentence in the Phase 3 entry above is corrected.
- p-values: with B = 2,000 the honest bound is p < 0.001 (Holm < 0.002), not p < 0.0005. Corrected above.
- Pre-specified reading of the background-only probe (protocol section 6), on all images: background-only DINOv2
  0.737 vs month only 0.757 on the same 828 images. By the protocol's rule, **the banks mostly carry season**. (On
  the month-matched subset the background-only probe still scores 0.671 vs 0.498, so the banks also carry some
  signal beyond month.)
- Masks: majority vote over all open frames (the protocol said one image); 3 frames of one accepted camera are
  misaligned. Dropping that camera: DINOv2 follows water 69.4%, water-only 0.871–0.905 vs background-only
  0.736–0.790, same verdict (`results/phase3_shortcut_summary_nomisaligned.csv`).
- The blur fill keeps the removed region's mean colour, so the blur arm overclaims "background only". The verdict
  needs all three fills, and the grey and tile arms don't have this problem.
- The mask eye check was done by the AI after the variant predictions existed (so not blind to them), and quickly.
  The all-masks run gives the same verdict.
- DINOv2 − LP-FT uses seed 0 (pre-specified), which is the lowest of the three LP-FT seeds on test (0.867; seeds 1–2:
  0.891, 0.896). Against the 3-seed mean (0.885) the gap is about +0.056. As stated in advance, the test was not
  expected to rank these two models.
- The LP-FT test files are full precision (taken from the Colab zip; their MD5s match the scoring stamp). The earlier
  rounding caveat in the limitations draft was wrong and has been corrected.

## 2026-11-17 — Project-wide review and full rerun (recorded by Claude; facts only)

**Full rerun:** README steps 1–22 run in a fresh `git clone` that had only `data/raw/` (download cache and images)
and the cached embeddings. Every step finished; `score_test.py score` refused as designed (already scored). **Every
tracked file came out byte-identical** — splits, baselines, probes, Phase 2 and Phase 3 results, the deviation
re-score and all figures. The only failing check was the line-ending issue fixed below.

**Three independent AI reviews (data pipeline; models and evaluation; Phase 3, run order and records).** No defect
changed a label, split, FDD value or reported number. Fixed:
- Setup: `requirements-lock.txt` pinned CPU PyTorch builds without PyTorch's package index, so a fresh install would
  fail; the index is now in the file (pip dry-run resolves every package). `requirements.txt` now lists torch.
- Portability: the frozen MD5s of `splits.csv` / `locked_groups.csv` depended on Windows line endings; hashes are now
  taken in CRLF form on any computer (values unchanged).
- Safety: `make_splits.py` stops (writes `splits_NEW.csv`) instead of overwriting a changed frozen split; a new gage
  near only test groups is left out instead of crashing; `score_test.py predict` refuses after scoring; deviation
  re-scores write their own stamp; `fdd_baseline.py` (superseded) can no longer overwrite the first-round files.
- Metrics: recall and macro-F1 for a class that is absent are now NaN, not 0. Only the April test row changed (no
  ice in April): 20 cells, from 0 to NaN. Every other result file is unchanged.
- Robustness: image downloads retry on dropped connections and skip one bad frame instead of aborting; cache files
  are written atomically; every script also runs with `python -I`.
- Missing outputs promised by the protocol: `results/phase3_test_confusion.csv` (DINOv2: 58/62 ice and 139/147 open
  right) and `figures/fig_per_site.png`.
- Records: gate table (G1 final counts 348 ice / 1,212 open; G1b 82% paired, 89% then 93%; G2 wording), limitations
  draft (shore ice 182; QC removes ice and open at the same rate on the final data, 4.4% vs 4.3%), README Phase 3
  steps (where the Colab zip's files go, the T4, flags, inputs), data/README, protocol section 8.
- A second full rerun on the fixed code (fresh clone) again reproduced every tracked file byte for byte; it showed
  that after scoring a fresh clone needs `score_test.py package` to rebuild the Colab package (added). All 50
  pipeline checks pass in the fresh clone and in the project folder.
- Noted, not changed: `high_conf` (|gap| ≤ 30 min) now only marks "after" frames, because the before-window starts at
  45 min; DINOv2 comes from the unpinned torch.hub repository; GPU training is repeatable but not bit-exact.

## 2026-11-17 — Extra test on a new winter, 2022-23 (recorded by Claude; facts only)

Asked by Connor ("how is its performance on new camera data? load in a bit more image data"). Plan
`docs/external_winter_protocol.md` committed (19:43) **before** any 2022-23 record or photo was downloaded. Same
rules as the project; frozen dev-trained models; scored once (`results/external_2022_23_SCORED.txt`).

**Data:** 18,000+ field records → 6,414 visits → 370 at camera gages (the rule "camera must exist at the visit" removes
most: many cameras were registered later) → 282 paired → **256 images (37 ice)** after QC and one frame per gage
per day, from 102 gages. Slices: seen rivers (dev gages) 230 images (30 ice); new rivers (>10 km from every dev gage)
**23 images (6 ice)**; 3 images near but not at dev gages. 5 cameras new to the project, all kept by the label-blind
eye check (Claude). 240 images have AFDD (gages new to the project have no weather station list).

| Model | All 2022-23 (256; FDD rows 240) | Seen rivers, new winter (230) | New rivers (23, 6 ice) |
|---|---|---|---|
| Month only | 0.725 [0.651, 0.806] | 0.732 | 0.686 |
| FDD net | 0.537 [0.426, 0.640] | 0.530 | 0.550 |
| ResNet-18 probe | 0.807 [0.705, 0.911] | 0.796 | 0.941 |
| DINOv2 + FDD fusion | 0.923 [0.863, 0.972] | 0.916 | 0.958 |
| **DINOv2 probe (primary)** | **0.916 [0.834, 0.981]**, ROC-AUC 0.968 | 0.920 [0.842, 0.982] | 0.971 [0.906, 1.000] |

- Primary comparison (pre-set): DINOv2 − month on new rivers +0.284 [+0.079, +0.533], but the slice has only 6 ice
  images (< 20), so **by the plan it is too small to conclude anything**.
- By the plan's reading rule, the all-images DINOv2 score 0.916 lies inside the locked-test CI [0.901, 0.975]:
  consistent with the locked test, on a winter the model never saw. The FDD baseline is much weaker this winter
  (0.537 vs 0.626 on the locked test).
- Ice is rarer this winter (14.5% of images vs 21% in dev).

**Try-it tool:** `src/try_model.py` + `models/dinov2_probe.joblib` (README "Try it yourself"). Checked: the saved model
reproduces the scored locked-test DINOv2 predictions exactly; Souris River (ND) on 2025-01-15/16 → ice, P = 0.98–0.99;
Red River at Fargo on 2026-11-17 → open, P = 0.16–0.33.

## 2026-11-17/18 — Improvement experiments (recorded by Claude; facts only)

Asked by Connor ("experiment improvement methods and don't stop until it's better"). Deep research first
(`reports/Ice classifier improvement methods.md`); plan `docs/improvement_protocol.md` committed (2026-11-17 22:33)
**before any candidate was computed**: 7 stage-1 candidates + 2 add-ons, dev-only selection on the locked folds plus 2
extra fold seeds, adopt only if Bonferroni lower bound > 0 (9 comparisons), mean gain >= +0.010 and positive in all 3
runs; ties within 0.005 go to the cheaper model; one stamped second look at the held-out sets.

Embeddings on a Colab T4 (connor.cui9@gmail.com), fp32; Colab DINOv2-S CLS matches the laptop's (cosine >= 0.9995).
SigLIP first failed from a bug in Claude's code (new `transformers` output object), fixed and rerun alone.

**Stage 1, dev balanced accuracy (locked folds), gain = mean over 3 fold runs vs the current model (0.903):**

| Candidate | Dev | Mean gain | Bonferroni LB | Pass |
|---|---|---|---|---|
| C1 DINOv2-S CLS + mean patch | 0.910 | +0.004 | −0.008 | no |
| C2 DINOv2-B CLS | 0.921 | +0.021 | −0.006 | no |
| **C3 DINOv2-B CLS + mean patch** | **0.931** | **+0.027** | +0.005 | **yes (adopted: within 0.005 of the best, cheapest)** |
| C4 DINOv2-L CLS | 0.932 | +0.025 | +0.005 | yes |
| C5 DINOv2-L CLS + mean patch | 0.930 | +0.024 | +0.004 | yes |
| C6 SigLIP So400m | 0.938 | +0.031 | +0.012 | yes |
| C7 ensemble C5 + C6 | 0.937 | +0.031 | +0.014 | yes |

C3 on the month-matched dev subset: 0.910 (current 0.869). Stage 2 on C3: flip test-time augmentation −0.003,
multi-frame median (original + up to 4 extra crew-free frames; 719 of 1,350 dev photos had a QC-passing extra; 732 had any) −0.000; neither
passes. **Adopted: C3.**

**One second look (`results/improve_confirm_results.csv`; both sets already scored once by the frozen model):**

| Set | Frozen DINOv2-S | C3 DINOv2-B CLS+mean | Difference [95% CI] |
|---|---|---|---|
| Locked test (209, 62 ice) | 0.941, AUROC 0.968 | 0.945, AUROC 0.971 | +0.005 [−0.022, +0.036] |
| Winter 2022-23 (256, 37 ice) | 0.916, AUROC 0.968 | 0.914, AUROC 0.976 | −0.002 [−0.037, +0.018] |

- On dev, C3 is better by the pre-set rule (+0.028 [+0.009, +0.047] on the locked folds, positive in all 3 runs).
- On the held-out sets there is **no measurable difference**. The winner's dev score is inflated by selection, and these
  sets are too small to resolve a 2–3 point gain (research: CIs about ±3–4 points). So: better on dev, *not shown*
  better on new rivers. The frozen model stays the one in the results; C3 is available as `try_model.py --model v2`.
- A real test of v2 needs new data: the 2026-27 winter, after April 2027.

## 2026-11-18 — v3: the adopted recipe trained on all labelled photos (recorded by Claude; facts only)

Asked by Connor ("Yes, build v3"). `build_v3.py`: DINOv2-B [CLS + mean patch] + logistic regression (lr_cv) on all
**1,815** labelled photos (385 ice; dev 1,350 + locked test 209 + 2022-23 256) from 290 gages in 220 river groups;
C = 0.001. Saved as `models/v3_dinov2b_clsmean_all.joblib`; the try-it tool's default.

**No untouched test data is left for v3.** Internal estimate only (river-grouped 5-fold cross-validation over all
1,815 photos, C chosen inside each training fold; `results/v3_cv.csv`, `results/v3_vs_v1_cv.csv`):

| Photos | v3 recipe | v1 recipe (DINOv2-S CLS), same folds |
|---|---|---|
| All 1,815 | 0.932 [0.914, 0.950], AUROC 0.969 | 0.911, AUROC 0.956 |
| Difference v3 − v1 | +0.022 [+0.011, +0.034] | |
| of which locked-test photos (209) | 0.945 | |
| of which 2022-23 photos (256) | 0.923 | |

The recipe was chosen after the held-out sets had been seen, so this is optimistic; it is evidence for *using* v3, not
a result to report in place of v1's locked-test score. Fit on its own training photos: 0.959 (mild overfit).

## 2026-11-18 — Error review, photo-verified labels, and a fresh validation set (recorded by Claude; facts only)

Asked by Connor: "look at errors first and identify any bugs or flaws in methodology; get validation data on the
existing ones and find new ones with labels if possible."

**1. Numbers check of all 131 v1 errors over 1,815 photos** (`src/error_analysis.py`, `results/error_analysis_*.csv`):
no dependence on photo-to-reading gap (0–30 / 30–50 / 50–80 min) or before vs after the crew → no pairing bug; errors
spread over 96 cameras (top 10 hold 21%) → no single broken camera. Missed ice peaks in Nov (23%) and Mar (21%); false
ice peaks in Jan–Feb (14%); missed ice is commonest in the darkest images, false ice in the brightest.

**2. Blind visual check** (Claude; no label or prediction shown; `results/photo_verdicts.csv`): all 131 errors + 131
random correct photos, then every remaining locked-test and 2022-23 photo (465 held-out photos in all), then all 108
fresh photos. Verdicts: I ice cover, O open, P partial/shore ice, U cannot tell.
- Correct predictions: the label matches the photo for 99% of clear photos.
- "Missed ice" errors: the photo clearly shows **open water** in 23 of 31 clear cases (74%) → mostly **label errors**.
- "False ice" errors: the photo shows open water in 34 of 44 clear cases → mostly genuine model errors (open water
  with snowy banks); 10 are label errors.
- Held-out sets (465): U 11% (river not visible, fog, night infrared, lens), P 6%, crew visible in 5 photos.
- Ice labels contradicted by a clear photo: locked test 3 of 62, 2022-23 5 of 37, fresh set 2 of 21.

**3. Held-out sets scored against the photo** (clear photos only, 386, 60 ice; a third look at these photos):
v1 0.975, v2 0.989 (USGS-label truth: 0.951 vs 0.946); v2 − v1 = +0.014 [+0.002, +0.036]; errors 12 vs 7.

**4. New labelled data** (`src/recover_visits.py`): the "camera registered before the visit" rule had dropped 891
ice/clear visits; only 112 of them had photos in the bucket (so the rule was mostly right but lost 12%). After QC and
dropping gage-days already used: **108 fresh photos (21 ice)** that no model had seen. Plan
`docs/fresh_visits_protocol.md` committed before they were labelled or scored; scored once (`results/fresh_*.csv`).

| Fresh photos | v1 | v2 | v3 |
|---|---|---|---|
| 90 clear photos, photo truth (9 ice) | 0.938 | 0.963 | 0.963 |
| 90 clear photos, USGS label (11 ice) | 0.949 | 0.975 | 0.975 |
| all 108, USGS label (21 ice) | 0.943 | 0.953 | 0.953 |

Primary v2 − v1 (photo truth): +0.025 [+0.000, +0.058], 9 clear ice photos (< 20) → **too small to conclude**, by the
plan. All three models rank the clear fresh photos perfectly (ROC-AUC 1.00); their mistakes are open water called ice.

**Flaws found** (none changes a reported number; all now documented):
1. **Label noise**: of all "Ice - Cover" labels, the photo shows open water in 3 of 62 (4.8%) on the locked test, 5 of 37 (13.5%) in winter 2022-23 and 2 of 21 (9.5%) in the fresh set (pooled 10 of 120, 8.3%) (corrected 2026-11-18; first written as "about 5–8%"); open labels are ~99% right.
2. **Unusable photos pass QC** (~11% of held-out photos): fog, river hidden, night infrared, lens covered; the QC
   thresholds (dark/blur/blank/small) do not catch them.
3. **Crew in "crew-free" frames**: 5 of 465 held-out photos, 6 of 108 fresh photos show people or a crew vehicle.
4. **Camera-registration rule** dropped 112 visits that had photos (fixed for the fresh set).
5. **Older photos (before ~2024) at ~8 cameras have a bottom timestamp bar** that the crop rules (set from recent
   photos) do not remove; the 2024-26 project crops checked are clean; it mainly affects the fresh set.
6. **Model weakness**: open water with snowy banks called ice (consistent with the shortcut tests).

**Not done / for Connor**: the photo verdicts are the AI's; Connor should check a sample (e.g. the 34 label errors) by
eye before using them as ground truth.

## 2026-11-18 — Decision under delegation ("do what's best for the project"; recorded by Claude)

**Not done:** replacing the training labels with Claude's visual verdicts and retraining. Reasons: the labels would
then be an AI's judgment instead of the USGS record, which is hard to defend; the held-out sets have already been
looked at several times; and the label-noise finding is more useful reported as a result than hidden in training.
**Done instead:** `checks/label_check.html` (80 photos, blind: the 40 photos where the AI disputed the label + 40 where
it agreed) so Connor can check the labels himself, `src/compare_label_check.py` to score his check, and
`docs/results_summary.md` (all key numbers with sources, no conclusions).

## 2026-11-18 — Confirmation test for winter 2026-27 set up in advance (recorded by Claude)

Plan `docs/winter_2026_27_protocol.md` and script `src/confirm_winter.py` written now, before the 2026-27 winter's
data exists, so v2 vs v1 can be tested once on a winter nobody has seen. Run after 2027-05-31 (the script refuses
earlier). Primary: v2 − v1 on all 2026-27 photos, USGS label, CI above 0 = "v2 better"; fewer than 30 ice photos = too
small. A dry run of the scorer on the 2022-23 data (temporary folder) reproduced the stored v1/v2 numbers
(0.916 / 0.914) and caught one bug (mislabelled secondary row), fixed. `external_winter.py` and `fetch_cameras.py` were
generalised for this; the 2022-23 run and the project's camera list are unchanged (checked: the camera filter
reproduces all 481 cameras).

## 2026-11-18 — Review round 4: fixes before the 2026-27 run (recorded by Claude)

An independent read-only review of the newest code found no error in any reported number. Fixed:
- `external_winter.py`: dev-gage coordinates now come from the project's camera list as well as the run's list, so a
  2027 list missing a dev camera can't crash the 10 km slicing.
- `confirm_winter.py`: the `cameras` step also refuses before 2027-05-31 and stamps when the list was fetched; `data`
  refuses a list fetched before the winter ended; river type now uses the table's own slice (adds "near a dev river,
  < 10 km", which was lumped in with new rivers); per-month results are written as the plan says.
- `try_model.py`: `--latest` lists the last 2 days fresh instead of from the cache; the page footer and docstring no
  longer describe only v1; `--rebuild-model` rebuilds the chosen model; a missing v3 is rebuilt without rewriting
  `results/v3_cv.csv`; "seen this river?" is judged per gage, not per camera.
- `make_label_check.py` refuses to overwrite the answer key; `verify_pipeline.py` now requires each plan to be
  committed strictly before its results (all 62 checks still pass).
Record corrections: the multi-frame note said 732 dev photos had extras; 719 had a QC-passing extra (the ones used).
The label-noise rate was understated as "about 5–8%"; per set it is 4.8% / 13.5% / 9.5% (pooled 8.3%, see flaw 1).
**Timing caveat (fresh set):** the plan was committed before the fresh results, but the blind photo verdicts for the
fresh photos were not committed on their own before scoring: they were written at 10:09 and the scores at 10:22 the
same morning, and both went into one commit (8af766e). The verdicts were made blind to labels and predictions, but
the record cannot prove the order beyond file times.

## 2026-11-18 — Other metrics, v1 vs v2 (EXPLORATORY; recorded by Claude)

Connor asked whether accuracy improved and about other metrics. `src/all_metrics.py` computes 11 metrics on every set
(`results/v1_v2_all_metrics.csv`). v2's held-out probabilities were recomputed from the saved model and reproduce the
stored scores exactly. These metrics were picked after scoring and the sets had been looked at before, so this is
description, not a test. All 573 held-out photos pooled (locked test + 2022-23 + fresh), USGS label, v2 − v1:
accuracy +0.016 [+0.002, +0.033]; balanced accuracy +0.007 [−0.012, +0.026]; ROC AUC +0.005 [+0.001, +0.011];
open-water recall +0.022 [+0.007, +0.043]; ice recall −0.008 [−0.045, +0.027]; ice precision +0.058 [+0.016, +0.116];
errors 39 → 30. Against the photo (clear photos, 476): errors 22 → 13, balanced accuracy +0.017 [+0.005, +0.037].
Pattern: v2 mostly makes **fewer false "ice" calls** on open water (the snowy-bank weakness), with ice recall about the
same. Plain accuracy moves more than balanced accuracy because ~79% of photos are open water. The pattern is turned into
a pre-stated key secondary for winter 2026-27 (protocol Amendment 2), the only clean test left.

## 2026-11-18 — Fresh-clone check (recorded by Claude)

Cloned the GitHub repo into an empty folder and ran the try-it tool there. It crashed: it needs
`data/interim/cameras_cold.csv`, which was git-ignored with the rest of `data/`. Fixed by committing that one file
(public USGS camera metadata, 136 KB; the rest of `data/` stays out of git), and the "seen in winter 2022-23?" check
now reads the tracked `results/external_2022_23_predictions.csv` instead of the git-ignored data table. Tested from the
clone: `--list-cameras`, `--camera ... --latest` with v1, v2 and v3, and `--image` all work. No secrets are tracked
(only `.env.example`; `.env` was never committed). Rebuilding the results still needs the data re-downloaded
(`data/README.md`); the scored results, figures and models are in git.

## 2026-11-18 — Why the gains stall: research, critic agents, fixes (recorded by Claude)

Connor: "focus on the project's success and results ... install critiquing agents ... deep research on the flaws in
methodology first". Four literature researchers plus a report (`reports/Why ice classifier gains stall.md`). Three
critic agents (methodology, statistics, leakage) reviewed the project; their definitions are in `.claude/agents/`,
together with an experiment critic to use before every new experiment. Shared finding: **the measuring tool stalled,
not the model.**
- **Label ceiling:** against the USGS label, a model perfect on clear photos would score at most 0.966 / 0.928 / 0.952
  (locked / 2022-23 / fresh). v1 is already at 0.941 / 0.916 / 0.943.
- **Power:** the smallest detectable v2 − v1 difference is 0.042 / 0.042 / 0.081 (0.030 pooled), bigger than the room
  left. The old 2026-27 rule would have failed almost whatever the truth, so it was amended before any data (Amendment 3).
- **Errors:** 24 of v1's 39 held-out errors are on disputed-label, partial or unusable photos; the 15 real ones are all
  false ice on clear open water (v2: 8). No clear ice photo is missed.
- **Learning curve (dev):** still rising, about +0.01 to +0.02 per doubling of sites.
- **Leakage audit:** clean; the locked-test predictions reproduce exactly. Claims reworded in `results_summary.md`
  (2022-23 is mostly dev rivers; the photo-truth gain rests on 5 photos; the all-photo CV row is not independent).
- The photo verdicts are Claude's; Connor's 80-photo check is still the test of them.

## 2026-11-19 — Temporal context: days around each photo (DEV ONLY; plan frozen first; recorded by Claude)

Plan `docs/temporal_protocol.md` and code were committed (8d63a6e) before any frame was fetched; candidates scored once.
- **Frames:** 4,976 noon frames listed for 1,319 of the 1,350 dev photos; 4,881 passed QC. 1,296 photos have a d−1 or
  d+1 frame (1,155 have both). Median distance from 12:00 local: 0.1 min.
- **Primary (T1 − S balanced accuracy, main folds):** −0.0044 [−0.0107, +0.0012]; 6 photos fixed, 10 broken (exact
  McNemar p = 0.45); 5 gage groups for, 8 against (sign test p = 0.58). Repeat folds: −0.0032, −0.0040.
  **DECISION (frozen rule): no gain.** T1 is not adopted.
- **T-pre (d−1 only, descriptive):** −0.0036 [−0.0116, +0.0029]. **Placebo P7 (d±7):** −0.0205 [−0.0371, −0.0032]:
  a week away, the model's call differs from the labelled photo for 12–15% of frames (21% of photos have at least one
  such frame), so those frames hurt (19 fixed / 49 broken).
- **Log loss (secondary; cannot carry a claim alone):** T1 −0.0083 [−0.0162, −0.0010] on the main folds, but the
  interval includes 0 in one repeat ([−0.0371, +0.0005]), and about 10 confidently wrong photos carry the whole change
  (stats-critic recompute). P7 cannot separate averaging from a change of river state, so this run does not show
  whether averaging explains it. T1 changes 16 calls (6 fixed, 10 broken), a net loss in balanced accuracy.
- **Why so few calls change (descriptive, recomputed after scoring, `results/temporal_dev_descriptives.csv`):**
  overall, a neighbouring-day frame lands on the other side of 0.5 for 4.0–4.4% of frames (6.9% of photos have at least
  one such frame). On the 70 photos the model gets wrong this rises to 25% (32 of 128 frames), and 28 of 69 error photos
  with a neighbour have at least one disagreeing neighbour. But only 6 have every neighbour disagree, which the median
  needs before it changes the call, and on correct photos the occasional flips (3.1% of frames) break some. So
  neighbouring days do carry information about the errors; the median rule just cannot use it. This does not test the
  earlier label-ceiling diagnosis.
- **Deviation from the plan:** the plan's two remaining descriptives were computed after scoring, in a separate script
  (`src/temporal_descriptives.py`, which refits the same folds). It compares each window frame with the labelled photo,
  per frame and by class. Read literally, the plan's "photos whose window frames disagree" gives 72 of 1,155 photos with
  both frames (6.2%) where d−1 and d+1 are on opposite sides of 0.5. The 16.7% for ice photos at d+7 is the highest of
  12 cells. None of this affects the decision.
- With the earlier same-hour multi-frame test (−0.002 [−0.007, +0.001]), two separate "average more frames" tests are
  now null. Expected beforehand: likely inconclusive (max ≈ +0.0095 vs detectable +0.013–0.016). The realised CI was
  narrower than planned (detectable difference about +0.0085), so its upper end (+0.0012) also excludes the largest
  gain expected beforehand.
- Minor: 7 window frames (3 of them d±1) are themselves labelled photos of another dev visit at the same gage. Same
  gage group, so same fold: still predicted by a model that never trained on them. No locked-test, 2022-23 or fresh
  photo was fetched (new checks in `verify_pipeline.py`).

## 2026-11-19 — Next-experiment research; weather fusion; review flag (recorded by Claude)

Research first (3 researchers + report, `reports/Next experiment after temporal null.md`): only about **+0.005** of dev
balanced accuracy is reachable by a model that "sees better", because most of v2's 70 dev errors are on photos whose
USGS label the photo contradicts (19), partial ice (15), unusable photos (12) or unreviewed (19); only 5 reviewed
errors are genuine. Per-camera references, robust retraining, extra negatives and new heads all target pools smaller
than the detectable difference. Two follow-ups were chosen, planned in `docs/weather_and_review_flag_protocol.md`,
reviewed by the experiment-critic agent (run with changes, all adopted) and committed (0e62dd2) before any outcome.

**Part A — weather late fusion (dev only, exploratory; scored once).** A dry run showed that re-fitting a stacker on
the image score alone (F0) already changes 32 calls (6 fixed, 26 broken), so the primary is F − F0 (image + sqrt AFDD +
mean air temperature on d−1, vs image only; no month).
- **F − F0:** −0.0034 [−0.0133, +0.0064]; 17 fixed / 27 broken; groups 12 for / 21 against (p = 0.16). Repeat fold
  runs: −0.0127 [−0.0242, −0.0023] and −0.0104 [−0.0216, +0.0005]. Smallest detectable difference +0.014.
  **DECISION (frozen rule): no gain.** F is not adopted.
- **F − S (deployment):** −0.0051 [−0.0174, +0.0062]. Calendar control: FM − F0 −0.0034 [−0.0149, +0.0075];
  F − FM 0.0000. Month-matched subset −0.0111 [−0.0321, +0.0072]; January–February −0.0182 [−0.0491, +0.0057].
- **Log loss (secondary; cannot carry a claim alone):** F − F0 −0.0133 [−0.0239, −0.0026], and better in all three
  fold runs. Most of this (−0.011 of −0.013) comes from about 10 ice-labelled photos that F0 calls confidently open
  and F makes less wrong, so it cannot carry a claim. At 0.5, F changes 44 calls, a net loss (17 fixed, 27 broken; 25
  of the broken are open-labelled, 20 of them unreviewed). If anything worse: repeat run 1's F − F0 CI is below 0, and
  run 2's F − S is −0.0145 [−0.0266, −0.0021].
- Guard: 8 of F's 17 fixed photos have a verdict, none label-contradicted; 9 have none (provisional). The image
  dominates the stacker (about 3.0 per SD vs tmean −0.8 and sqrt AFDD +0.4 on the main folds).
- Two analyses of the same dev photos (phase-2 PCA fusion −0.008; this one −0.003) found no gain in calls at 0.5; they
  are not independent. A post-hoc AUROC check by the stats critic (F − F0 +0.005 [+0.001, +0.009]) suggests
  temperature adds a little ranking information, untested.

**Part B — review flag (dev: development only; test: 2026-27 Amendment 4).** At an 8% budget on dev (108 photos):
- **M (margin):** 31 of 70 errors flagged, 44% [32%, 57%] vs 8% by chance; error rate 28.7% among flagged, 3.1% among
  the rest; failure-AUROC 0.82.
- **MN (+ neighbouring days):** as many (31), but 9 of them are different errors (9 only MN, 9 only M; MN − M 0.000
  [−0.17, +0.16]); dev cannot tell the two rules apart. MN-pre (d−1): 34.
- Dev threshold for 8%: |p − 0.5| ≤ 0.19411730766296387, 108 of 1,350 (`results/review_flag_threshold.txt`).
- These dev numbers were partly seen before (temporal descriptives, the report's margin count); they are development,
  not a test. **Amendment 4** (`docs/winter_2026_27_protocol.md`) fixes the 2026-27 test: primary = M's capture vs
  chance; MN − M key secondary; both decided only on a set with at least 40 errors, pooling winters.
- **Disclosed timing:** the Part B plan fixed only the rules and the 8% budget. The Amendment 4 thresholds (2× chance,
  40 errors, +0.10), the pooling rule, the frozen threshold and `amendment4()` were written after these dev numbers and
  a first 2022-23 dry run were seen, then tightened after a stats-critic review. No 2026-27 data exists, so they cannot
  be tuned to it. The dev threshold moved from secondary to descriptive.
- **Dry run of the full 2026-27 `score` path (`confirm_winter.review_flag_rows`) on winter 2022-23** (already used;
  output in the scratch folder, not `results/`; with photo verdicts and river types): 437 neighbour frames for 234 of
  256 photos (427 pass QC); v2 has 13 errors there; M flags 5 (38%, bootstrap [20%, 75%], exact [14%, 68%]; chance
  8%) → stage 1 (fewer than 40 errors). One winter will probably not be enough; the amendment pools winters.
