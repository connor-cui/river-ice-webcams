# Method round: plan, frozen before any new method is run (2026-12-02)

<!-- AI-assisted (Claude), 2026-12-02, see ai_log.md. Background: reports/New methods for river ice classifier.md -->

## What we want at the end

A paper-ready method that does something the current model cannot, with accuracy at least as good. The current
model (v1: frozen DINOv2-S CLS + logistic regression) scores dev balanced accuracy 0.903 (out-of-fold) and 0.941 on
the locked test. The research report is blunt about the ceiling: errors a better image model could fix are worth
about 0.005 of BA, and the 39-gage test cannot see differences below about 0.04. So each method is judged on two
things: (1) accuracy, which must not drop, and (2) the specific problem the method is built to fix, measured
directly.

## Ideas considered, and why most were dropped

| # | Idea | Mechanism | Verdict |
|---|---|---|---|
| M1 | **Seasonal anchor residuals (SAR):** subtract each camera's own late-October embedding (river almost surely open) and classify the change | Accuracy differs between rivers (p = 0.004); the model partly judges the scene. A label-free per-camera reference removes the scene | **Build** |
| M2 | **Temporal witness model (TWM):** EM over each camera-winter's daily frames with a sticky hidden ice state, a crew-note noise channel and a USGS daily-qualifier noise channel; the image head is retrained on the cleaned states | Wrong labels are spread across the score range (confident learning saw only 1/4–1/6 of them), so only outside evidence (other days, the qualifier) can find them | **Build** |
| M3 | **SAR inside TWM** | The two attack different error sources (scene vs labels) | **Build if both run** |
| M4 | Witness-aware abstention (stack margin, day-to-day disagreement, HMM entropy) certified with Learn-then-Test | Uses evidence the margin flag lacks | Later; a capability, not accuracy |
| M5 | Water-motion spatial prior over patch tokens | Channel location is fixed per camera | Skip now: research expects a null (the model already looks at the water) and it needs patch re-embedding |
| M6 | Per-camera random intercept learned as labels accrue | Empirical Bayes | Skip: equals the baseline on unseen cameras |
| M7 | SigLIP text-prior fusion | Zero-shot prior | Skip: helps at 1–16 labels per class, we have ~650; waits on the Colab file anyway |
| — | LoRA / VPT / LP-FT, plain attention-MIL, FixMatch with feature noise, mean teacher, CORAL / TENT, bigger backbones, ensembles | | **Dropped as luck** (research and earlier rounds: no mechanism here or already null) |

## Data rules
- Ground truth is only what USGS crews wrote (the existing labels) and, later, Connor's blind photo labels.
  Unlabelled frames are inputs, never ground truth. M2's inferred daily states are internal to the method and are
  never scored as labels.
- New downloads (approved 2026-12-02): October 15–31 noon frames for every camera-winter with a labelled photo
  (anchors); every second day, Nov 1–Apr 30, noon frames for 150 dev camera-winters (seeded); USGS daily qualifiers
  for the dev gages. Crops and features only, stored in `data/unlab/` (git-ignored).

## How every method is judged (same harness: `src/methods_eval.py`, reproduces v1 to 5e-7)
- **Selection on dev only**: 3 fold assignments (the 5 locked site-grouped folds + 2 repeat seeds). Inside a method,
  any tuning uses inner grouped CV on the training folds.
- **Metrics, always all of them**: BA, AUROC, AUPRC, precision, recall (ice), specificity, F1, MCC, Brier, log loss,
  ECE. Paired gage-bootstrap (2,000) CIs for ΔBA and ΔAUROC vs v1 on the locked folds.
- **"Better"**: mean ΔBA ≥ +0.005, positive in all 3 fold assignments, and the ΔBA CI lower bound > 0.
  **"Non-inferior"**: ΔBA CI lower bound > −0.01 and ΔAUROC CI lower bound > −0.01.
- **Targeted check** (the method must fix what it was built for):
  - M1: the between-gage variation statistic from depth round H (permutation ratio) must fall vs v1.
  - M2: BA against the photo (Claude's blind verdicts now, Connor's labels when done) on clear photos must not fall,
    and the estimated crew-note error rate must land within the audited range (verdict-based 0.08–0.13).
- **Placebos** (a gain that survives a placebo is not the claimed mechanism):
  - M1: a random other camera's anchor; the camera's own whole-season mean; one global anchor (must equal v1).
  - M2: no temporal coupling; no qualifier channel; shuffled qualifier days.
- **Refinement**: each method lists its variants below before running. After results, up to 3 refinement rounds
  are allowed; anything not in the list is marked post-hoc and must pass all 3 fold assignments again.
- **Held-out**: each final method is scored once on the locked test + winter 2022-23, disclosed as a reused test
  (it has been looked at before). The clean confirmation is the 2026-27 winter, added by amendment before the
  existing 31 May 2027 deadline.

## Variants declared now
- **M1 SAR.** Anchor = median of the camera-winter's QC-passing Oct 15–31 noon embeddings after dropping frames
  below the 10th percentile of cosine to the median (minimum 5 frames; else fall back to the camera's anchors from
  other winters; else v1). Features: (a) r = z − anchor; (b) [z, r]; (c) [z, s] with s = 1 − cos(z, anchor) scaled
  by the anchor frames' own spread. Same scaler + class-weighted logistic regression, C by inner grouped CV. Main
  variant fixed in advance: (a).
- **M2 TWM.** Per camera-winter daily state x_t ∈ {open, ice}; transition stay 0.98 (fixed, from depth round D);
  image evidence = cross-fitted v1 logits (the head for a camera is always trained on other cameras' data),
  tempered 0.5; crew-note channel with flip rates per class (Beta(2, 18) prior); qualifier channel with flip rates
  per class (Beta(2, 8) prior); 10 EM rounds. M-step refits the head on labelled photos with soft targets
  (posterior on visit day) plus unlabelled daily frames weighted by posterior confidence ≥ 0.9. Variants:
  (a) full; (b) no unlabelled frames (label cleaning only); (c) no qualifier; (d) no temporal coupling.
  Main variant fixed in advance: (a). Inductive score: the head alone on held-out-fold photos.
- **M3** = M2 with M1's residual features as the image input.

## Branches and commits
`methods-base` (harness, data), `method/sar`, `method/twm`, `method/combo`. Each branch is committed and pushed
after each major step (data ready, first run, each refinement, final). Results go to `results/methods_*.csv` and
`docs/methods_results.md`.

## Amendment 1 (2026-12-02, before any method is run): M4, a trained attention network on the frozen ViT
Connor asked for a deep-learning component on the pretrained model. Added before any M1–M4 number exists.
- **M4 Anchor cross-attention network (ACAN).** Inputs: DINOv2-S patch tokens of the photo and of its camera-winter's
  October anchor (2×2-pooled to 128 regions × 384; anchor = mean of the anchor frames kept by M1's filter). Trainable
  network (backbone frozen): per-region projection of [x, x − a, x ⊙ a] (1,152 → 64, GELU, dropout 0.25), gated
  attention pooling over the 128 regions (Ilse et al. 2018), linear output. Loss: class-weighted binary cross-entropy;
  AdamW, lr 1e-3, weight decay 1e-2, 60 epochs, batch 64; 5 seeds averaged. No tuning beyond this list.
- **Variants:** (a) full (main); (b) no anchor, regions [x] only = attention-MIL on the frozen ViT (tests whether
  the deep head alone helps); (c) placebo: a random other camera's anchor.
- **Judged like M1–M3** (same harness, same "better" / "non-inferior" rules, same 3 fold assignments). Targeted
  check: attention maps on a fixed set of 24 photos (8 ice, 8 open, 8 partial by Claude's verdicts) must put most
  weight on the channel, judged blind by Connor when he has time; until then reported descriptively.
- **Prior expectation (written now):** the research report rates plain attention-MIL as likely null on DINOv2.
  The anchor comparison is the part with a mechanism; if (b) ≈ (a), the claim falls back to M1.

## Amendment 2 (2026-12-02, after M1/M2/M4-b dev results, before any combination is run): M5 combination
- **M5 Witness-cleaned attention network.** In each training fold, fit M2's 3-state witness model (TWM-f), take its
  cleaned P(visible ice) for every labelled training photo, and train M4-b (attention network on frozen ViT patches,
  no anchor) on those soft targets instead of the raw crew notes. Same network settings as amendment 1.
  Variants: (a) soft targets from TWM-f (main); (b) hard crew labels = M4-b (reference, already run).
  Judged with the same rules. This combination is chosen after seeing that M2-f cleans labels (learned note-error
  rates match the photo verdicts) and M4-b improves precision and calibration; it is therefore post-hoc and must
  pass all 3 fold assignments.

## Amendment 3 (2026-12-07, before any method-round model touches held-out data): no further locked-test looks
The research-grade audit (reports/Research grade gap analysis.md) counts the locked test as already used about seven
times. The "Held-out" step above is withdrawn: no method-round model is scored on the locked test or winter 2022-23.
The method round is reported as exploratory dev results (3 site-grouped fold assignments, gage-bootstrap CIs, all
variants and post-hoc refinements listed). The confirmation is the 2026-27 winter, added to
docs/winter_2026_27_protocol.md by written amendment before 31 May 2027, with at most two frozen method-round
candidates and Holm correction.

## Amendment 4 (2026-12-07, before running): missing baselines (from the research-grade audit), dev only
Same harness and 3 fold assignments; any tuning inside training folds. Reported as baselines, not candidates.
- **B1 kNN head** on v1's features: cosine kNN, k = 15, distance-weighted, class-balanced by inverse frequency.
- **B2 MLP head** on v1's features: one hidden layer of 256, ReLU, early stopping on an inner 10% split,
  balanced sample weights, 5 seeds averaged.
- **B3 USGS daily qualifier on the visit day** (amendment-1 proxy, no training): ice = 1; unknown days dropped and
  counted. An operational reference, not a competitor (it may share a source with the crew notes).
- **B4 image statistics**: logistic regression on mean grey, grey std, Laplacian variance.
- **B5 weather and calendar**: logistic regression on month (one-hot), latitude, net accumulated freezing
  degree-days.
Not run here (need downloads or Connor): RIce-Net (pickled weights; ask first) and the ResNet-50 retrain (Colab);
zero-shot SigLIP (waits on Connor's Colab file).

## Amendment 5 (2026-12-08, before the RIce-Net files are opened): comparison with RIce-Net
Download approved by Connor 2026-12-08 ("just download on disk D"); files from the authors' HydroShare resource
ff4e9c4e87ef4d7d923efe77f5ed2b83 (CC BY 4.0) into `data/rice_net/` (git-ignored). The weight file is a pickle:
before loading, list every global it references (pickletools, no execution) and load it only if they are all
torch / torchvision / collections / builtins; otherwise stop and ask Connor.
- **R1, RIce-Net as released, on our photos.** Their preprocessing from their repo (full frame, resize, ImageNet
  normalisation); no river outline, because outlines would have to be drawn per camera by a person (disclosed as a
  handicap). Scored on all 1,350 dev photos (none were used to train it) against v1's out-of-fold predictions, and on
  the locked test against v1's first-look numbers (logged as look 10 in docs/test_looks_ledger.md; it selects
  nothing, since RIce-Net is fixed). Metrics: the full diagnostic set; paired gage-bootstrap ΔBA.
- **R3, our v1 on their labelled photos.** v1 as frozen (trained on dev) scored on RIce-Net's classification photos
  with their labels: an external test with a different label source. Before scoring, check whether their camera(s)
  appear in our development data and report results with and without any overlap.
- **R2, their recipe retrained on our folds** (ResNet-50 fine-tuned): needs a GPU; deferred to Colab.

## Amendment 7 (2026-12-10, before running): more labelled data
Connor asked for more data and a better model. Only real USGS labels are used; the 2026-27 winter is not touched;
no held-out set is scored (amendment 3). Selection rules as in the main plan (3 fold assignments, gage bootstrap).
- **D1, extra frames as training data.** Each dev training photo's QC-passing extra frames from the same crew visit
  (`data/extra_frames/frames.csv`; 1,045 frames for 719 dev photos; same label, same gage group and fold) are added
  to the training rows. Scored only on the original photos. Model: v1 recipe (DINOv2-S CLS + class-weighted logistic
  regression, C by inner grouped CV with extras kept in their photo's group). Variants: (a) extras at weight 1 (main);
  (b) extras at weight 0.5. Mechanism: more views of the same scene average out frame-level light and weather; label
  noise is unchanged, so a large gain is not expected.
- **D2, shore-ice and anchor-ice visits** (250 USGS field visits at camera gages labelled "Ice - Shore" or
  "Ice - Anchor", never used): pair photos with the project's existing rules (`src/pair_images.py`, crew-free windows,
  QC), download, embed (DINOv2-S CLS). Only visits at development gage groups are used; any at locked-test gages are
  set aside unscored. Analyses on dev: (i) how v1 scores shore-ice photos (descriptive); (ii) adding shore-ice photos
  to training as "not ice cover" (main) vs leaving them out, scored on the original ice / open dev photos; (iii) an
  "any ice" view (cover ∪ shore ∪ anchor vs clear) reported descriptively for the partial-ice gap seen in the RIce-Net
  external test.
