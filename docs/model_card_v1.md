# Model card: v1 river-ice classifier (draft)

<!-- AI-assisted (Claude), 2026-12-07, see ai_log.md. Draft following Mitchell et al. (2019), "Model Cards for Model
Reporting". Numbers from docs/results_summary.md and docs/depth_results.md. -->

## Model
- Frozen DINOv2 ViT-S/14 (self-supervised vision transformer, Meta) → CLS embedding (384) → standardisation →
  class-weighted logistic regression (C by grouped inner CV). Input: cropped photo resized to 224×448.
  Weights: `models/dinov2_probe.joblib`; backbone pinned by checksum in `docs/reproducibility.md`.
- Add-ons adopted in the depth round (`src/v1_uncertainty.py`): Platt calibration, 95% class-conditional conformal
  set, Learn-then-Test review flag (|p − 0.5| < 0.19), sticky HMM daily ice state.

## Intended use
- Flag ice vs open water at USGS camera gages (northern US, daylight, November to April) and send doubtful photos to
  a person. Not a replacement for USGS ice-affected discharge review.

## Training data
- 1,350 development photos (286 ice) from 246 gages, winters 2023-24 to 2025-26 (`docs/datasheet.md`).

## Evaluation
- Locked test, 39 gages never used in development, scored once: **BA 0.941 [0.901, 0.975]**; month-only 0.768;
  freezing-degree-day 0.626; ResNet-18 probe 0.857.
- Winter 2022-23 (another year, mostly development rivers): 0.916 [0.834, 0.981].
- Review flag on held-out photos: accepts 92%, error 3.5% on accepted photos; the flagged 7.7% hold 14 of 29 errors.
- Accuracy differs between rivers more than chance (permutation p = 0.004); worst 10% of gages about 0.80 accuracy.

## Limitations
- Labels are crew notes: about 13% of ice labels show open water (Claude's verdicts, not yet human-checked), so
  measured ice recall is capped near 0.87.
- 61% of all 1,815 labelled photos (58% of the 1,559 dev + locked-test photos) are from Wisconsin; no night, infrared or non-USGS cameras; partial ice is forced into two classes.
- The locked test has been reused for descriptive analyses (`docs/test_looks_ledger.md`); only its first scoring is
  confirmatory. The 2026-27 winter is the next clean test.

## Ethical and practical considerations
- Public river cameras; no personal data used. A wrong "open" call in ice season could delay a review; the review
  flag and the human check exist for that reason.
