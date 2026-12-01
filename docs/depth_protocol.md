# Depth round: plan frozen before running (2026-11-30)

<!-- AI-assisted (Claude), 2026-11-30, see ai_log.md. Background: reports/Deeper methods for ice classifier.md -->

Goal: add methods that give the paper new claims, not a higher score. The model is frozen: v1 (DINOv2-S CLS probe)
is the primary model; v2 (DINOv2-B CLS+mean) is reported alongside. Nothing here refits a model on held-out
photos or changes the scored test results. Every rule below is fixed before any number in this round is seen.

Data used: `results/error_analysis_predictions.csv` (dev out-of-fold p_v1 and p_c3; held-out p_v1 for the locked
test and winter 2022-23), `results/photo_verdicts.csv` (AI verdicts I/O/P/U; all 465 held-out photos have one, dev
only a biased 14%), cached embeddings in `data/improve/`. Units for every bootstrap: gage group, 2,000 resamples.
"Held-out" = locked test + winter 2022-23 (465 photos), pooled unless stated. The fresh set has no cached
embeddings or p_c3 and is left out.

## A. Calibration and a certified review flag (CPU)
1. **Calibration.** Fit Platt scaling (logistic on the logit) on dev out-of-fold p_v1. Report on held-out: Brier,
   log loss, equal-mass ECE (10 bins) before and after, with paired gage-bootstrap CIs.
   *Rule:* "calibration helps" only if the Brier difference (after − before) has CI upper bound < 0.
2. **Class-conditional (Mondrian) conformal sets** at α = 0.05 and 0.10, calibrated on dev out-of-fold scores
   (nonconformity = 1 − p(true label), quantile per class). Report on held-out: coverage per class (against the
   USGS label), share of singleton / both-label sets. *Rule:* "coverage transfers" if held-out per-class coverage
   ≥ 1 − α − 0.03 for both classes at both α (point estimate), CIs shown.
3. **Learn-then-Test review threshold.** Score = |p − 0.5|. On dev out-of-fold, pick the smallest abstention
   threshold whose Clopper–Pearson 90% upper bound (δ = 0.1, fixed-sequence test from strict to loose) on
   selective error among accepted photos is ≤ 5%. Report the dev coverage, then held-out selective error and
   coverage at that frozen threshold, with gage-bootstrap CIs, plus AURC and AUGRC (risk = error against the USGS
   label). State that the bound assumes independent photos; also report the gage-level Hoeffding half-width.
   *Rule:* "certified flag transfers" if held-out selective error ≤ 5% (point estimate).
4. **What the flag catches.** Using AI verdicts on held-out photos, split flagged errors into: photo agrees with
   label (model error), photo contradicts label, partial, unusable. Descriptive.

## B. Label noise (CPU; AI verdicts until a person checks them)
1. **Noise rates from verdicts** on held-out photos (the only fully verdicted sets): α = P(verdict open | label
   ice), β = P(verdict ice | label open), among usable photos (I/O). Wilson CIs and gage-bootstrap CIs.
2. **Cross-check with confident learning** on dev out-of-fold p_v1 (per-class thresholds = mean self-confidence):
   estimated flip rates vs B1. Descriptive; expected to underestimate α if flips sit near the boundary.
3. **Season-dependent noise.** Logistic regression of [verdict open] on [month = March/April] among held-out
   ice-labelled usable photos, gage-bootstrap CI on the odds ratio and on the rate difference.
   *Rule:* claim "ice labels disagree with the photo more at breakup" only if the rate-difference CI excludes 0.
4. **Noise-corrected BA.** Menon affine correction of held-out BA using B1's α, β (model-based) vs BA against the
   verdict itself on clear photos (design-based, AI verdicts). Both reported; the gap is described, not tested.
5. **Human-check sheet.** Build a stratified sample (label × v1 prediction × season) of about 320 photos for Connor
   to label blind (`checks/noise_audit.html`). No labels are made by Claude; results wait for his labels.
6. **Noise-robust training (ablation).** Natarajan-weighted and forward-corrected logistic regression on the v1
   embeddings, refit on all dev with B2's rates (from dev only), scored on held-out against the AI verdict on clear
   photos and against the USGS label. *Rule:* adopt only if the paired BA difference vs v1 against the verdict has
   CI lower bound > 0 on held-out; otherwise ablation only. (Held-out labels are reused here; disclosed.)

## C. Usability gate (CPU, exploratory)
Labels: verdict U vs I/O/P on the 465 held-out photos. Model: logistic regression on DINOv2-B CLS+mean embeddings,
5-fold CV grouped by gage within the held-out pool; baselines: grey-level mean, std and Laplacian variance (already
computed), local hour. Report CV AUROC with gage-bootstrap CI and v1's held-out BA on photos predicted usable at the
threshold that removes 10% of photos. *Rule:* "gate works" if AUROC CI lower bound > 0.75 and it beats the best
simple baseline by a CI that excludes 0.

## D. Sequence / phenology layer (needs downloads; code only now)
Sticky two-state HMM over daily mean logits (stay 0.98, sweep 0.95–0.995), forward-backward posteriors, 7-day runs
for ice-on/off, PELT and threshold+persistence baselines; validation against USGS daily-value "Ice" qualifiers from
`api.waterdata.usgs.gov/ogcapi/v1/collections/daily` and human daily labels. Code and synthetic-data tests are
written now. Running it needs (a) full-winter frames from the public S3 bucket and (b) DINOv2 weights; both are
downloads that wait for Connor's OK. Hyperparameters are fixed on development gages only.

## E. Patch maps and zero-shot baseline (Colab; not run in this round)
Linear-probe CAM on the mean-patch part of the CLS+mean probe and a SigLIP zero-shot baseline both need a
re-embedding on Colab. Planned, not run.

## D. Sequence layer: run settings (frozen 2026-11-30, after Connor's OK to download, before any frame is fetched)
- **Cameras and winters.** The 39 locked-test cameras (never used to fit v1). A camera-winter is used if the
  camera's `createdDate` is before 15 October and its `newestImageDT` after 15 May of that winter; winters
  2023-24, 2024-25, 2025-26. Window 15 October to 15 May (local dates).
- **Frames.** One frame per local day: the frame closest to 13:00 local between 10:00 and 16:00, cropped exactly
  like the project (`qc_images.crop_px_for` / `bottom_px_for`), QC by `qc_images.flag`; a day with no passing frame
  is missing. Crew visits are not removed (disclosed).
- **Model.** DINOv2-S CLS (download: `dinov2_vits14_pretrain.pth`, ~88 MB, facebookresearch via torch.hub) and the
  v1 recipe refit on all dev (reproduces the scored test predictions, `depth_verify.py` check 2). Before scoring,
  re-embed 20 stored dev crops and require cosine ≥ 0.999 with the stored embeddings, or stop.
- **Calibration and HMM.** Platt from dev out-of-fold v1 scores (part A1); prior 0.212 (dev ice share); stay 0.98;
  temper 0.5; p0(ice) 0.1; ice-on/off from runs ≥ 7 days. No tuning on these cameras. Sensitivity reported for
  stay ∈ {0.95, 0.99, 0.995}, temper ∈ {0.25, 1}, k ∈ {3, 14}.
- **Baselines.** Raw 0.5 threshold on the daily calibrated probability (missing days carried), 3-day persistence,
  PELT (min segment 14 days, default penalty) on the daily logit.
- **Reference 1, USGS daily "Ice" qualifier** on discharge (00060, daily mean 00003) at the camera's gage, from
  `api.waterdata.usgs.gov/ogcapi/v1/collections/daily`. Days with no record are missing. Reference ice-on/off from
  the same 7-day-run rule on the qualifier series. A camera-winter enters the date comparison only if both series
  have an ice-on (or both have none: counted for false ice-on).
- **Reference 2, crew visit labels** (the test labels already scored) on visit days: daily state vs label.
- **Metrics.** Daily balanced accuracy and Cohen's κ vs reference 1 (each method); ice-on and ice-off absolute
  error and signed bias in days (method − reference) for camera-winters where both exist; detection agreement;
  BA vs reference 2 on visit days (HMM posterior ≥ 0.5 vs single-frame raw). Gage-clustered bootstrap (2,000).
- **Decision rules.** "HMM beats the raw threshold on dates" if the paired difference in mean absolute date error
  (ice-on and ice-off pooled) has a CI upper bound < 0. "HMM agrees better day to day" if the paired daily-BA
  difference CI lower bound > 0. Reference 1 measures ice at the hydraulic control, not visible ice, so its
  difference from the camera is reported as an offset, with the sign predicted in advance: **USGS ice-off later
  than camera ice-off** (positive bias of reference minus camera at breakup).

### D amendment 1 (2026-11-30, before any frame was embedded or scored)
A survey of the qualifier vocabulary at the 35 gages (no camera data involved) showed that the new API almost never
carries "ICE" on approved records (316 of 30,005 gage-days have ICE; approved winter ice periods are coded
"ESTIMATED": 1,839 / 1,572 / 1,545 such days in Jan / Feb / Dec vs 18–56 a month in May–Sep). Reference 1 is
therefore redefined: **ice day** = qualifier contains ICE, or qualifier is exactly ESTIMATED or BACKWATER+ESTIMATED
in October–May; **unknown** = any EQUIP or UNAVAIL code, or no record; **not ice** = everything else. This
reference mixes ice with other reasons for estimating flow (a small summer base rate of ESTIMATED shows how
often), so it is a looser proxy than planned. Two gages (USGS-04011850, USGS-04026900) have no daily discharge and
drop out of reference 1.

## F. Zero-shot SigLIP baseline (frozen 2026-11-30, before any text embedding or zero-shot score exists)
Question: how much does training on the USGS labels add over an image-text model that never saw our labels?
Nothing from F is adopted into the model; it is a comparison only.
- **Model check (Colab, `notebooks/zeroshot_text.ipynb`).** Try `google/siglip2-so400m-patch14-384`, then
  `google/siglip-so400m-patch14-384`. A model is used only if re-embedding 20 stored dev crops (random, seed 0) gives
  cosine ≥ 0.995 with `data/improve/emb_siglip.npz` (stored in fp16, made on a T4); if neither passes, stop.
- **Prompts (fixed).** Ice: "a photo of a frozen river covered with ice", "a photo of a river covered in ice and
  snow", "a webcam photo of an ice-covered river". Open: "a photo of a river with open flowing water", "a photo of
  an open river with no ice", "a webcam photo of a river with open water". Class text vector = mean of the
  L2-normalised prompt vectors, renormalised.
- **Score.** s = cos(image, ice) − cos(image, open). **Main rule: call ice if s ≥ 0** (no labels used).
  Secondary (uses dev labels for one number): the threshold on s that maximises dev balanced accuracy, applied
  unchanged to held-out.
- **Metrics.** Balanced accuracy and AUROC on dev, locked test, and held-out pooled (locked test + winter 2022-23);
  paired gage-bootstrap (2,000) difference v1 − zero-shot on the same photos.
  *Rule:* "training on USGS labels adds value over zero-shot" if the held-out pooled BA difference (v1 − main
  zero-shot) has CI lower bound > 0. For context, the existing SigLIP linear probe (dev 0.938) is quoted, not rerun.

## G. Robustness of the season-tracker result (frozen 2026-12-01, before any of these numbers is computed)
Inputs: the saved series (`data/phenology/series_*.npz`: daily calibrated p, HMM posterior, reference) and
`data/phenology/usgs_daily.csv`; same camera-winters as D (> 100 reference days, both classes). Site-cluster
bootstrap, 2,000, seed 5. Nothing is re-tuned.
- **G1 Smoothing control.** Centred 7-day moving median of daily p (missing days skipped; days with none in the
  window carry the last value), called ice at ≥ 0.5. Paired daily BA, HMM − smoother.
  *Rule:* "the HMM adds more than plain smoothing" if the CI lower bound > 0; otherwise the D gain is described
  as a smoothing gain.
- **G2 Placebo pairing.** Score each camera-winter's HMM state against the reference of every *other* gage with
  the same winter (mean BA over them). Paired difference, true pairing − placebo.
  *Rule:* "the camera tracks its own river, not just the shared calendar of winter" if the CI lower bound > 0.
- **G3 Strict reference.** Ice = qualifier contains ICE; days coded only ESTIMATED become unknown; not-ice as in D.
  Camera-winters with ≥ 10 strict-ice and ≥ 10 not-ice days. HMM and threshold BA, paired difference. Descriptive
  (ICE codes are rare).
- **G4 Leave-one-gage-out.** Recompute the D paired gain (HMM − threshold) dropping each gage in turn; report min
  and max. Descriptive; "not driven by one gage" if all are > 0.
- **G5 Where the gain is.** The D paired gain on Dec–Feb days vs on Oct–Nov + Mar–May days. Descriptive.

## H. Does accuracy differ between rivers? (frozen 2026-12-01, before any of these numbers is computed)
Data: every out-of-sample v1 prediction (dev out-of-fold 1,350 + locked test 209 + winter 2022-23 256 = 1,815
photos, 223 gage groups); error = v1 call (p ≥ 0.5) ≠ USGS label. Descriptive about the model as it is; nothing is refit.
- **H1 Between-gage variation.** Statistic: variance of the per-gage error rate across gages with ≥ 5 photos.
  Null: errors carry no gage effect. Permutation: shuffle the error flags among photos *within the same label
  class and set* (keeps class mix and set), 5,000 times. Report the observed / null ratio and p. Also a
  method-of-moments estimate of the between-gage SD of the error rate.
  *Rule:* "accuracy differs between rivers more than chance" if p < 0.05.
- **H2 What goes with errors.** Logistic regression of error on label class, month group (Nov–Dec / Jan–Feb /
  Mar–Apr), local hour (≤ 11, 12–14, ≥ 15), set, and state group (WI / MN / other), with gage-clustered standard
  errors. Exploratory: odds ratios with 95% CIs, no rule.
- **H3 By state.** BA per state with ≥ 50 photos, gage-bootstrap CI (2,000). Descriptive.
- **H4 Worst gages.** The gages with the most errors: how many of their errors the AI verdicts call
  label-contradicted, partial or unusable (verdicts exist for all held-out photos, 14% of dev). Descriptive.
