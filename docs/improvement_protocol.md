# Improvement experiments: plan frozen before any candidate is run

<!-- AI-assisted (Claude), 2026-11-17, see ai_log.md -->

**Written 2026-11-17 by Claude at Connor's request** ("experiment improvement methods and don't stop until it's
better"). Committed **before any candidate below was computed**. Evidence: `reports/Ice classifier improvement
methods.md` and `research_notes/Ice classifier improvement methods/`.

## The rule that protects the result
Choosing the best of many candidates by cross-validation inflates the winner's score by about as much as the gains
we are looking for (Cawley & Talbot 2010; about 1.5 SD for 10 candidates). And the locked test and the 2022-23
winter have already been scored. So:
- **Selection uses DEV data only** (out-of-fold predictions), with a capped, fixed candidate list.
- The locked test and 2022-23 are touched **once, by the single adopted model**, and that look is reported as a
  **non-confirmatory second look** next to the frozen model's first-look numbers. Never several candidates.
- If no candidate passes the rule, the current model stays. "Not better" is a valid result and will be reported.

## Baseline (B0)
The current model: DINOv2-small CLS token, 224x448, logistic regression via `lr_cv` (inner grouped C search, class
weights, threshold 0.5). Dev: 0.903.

## Stage 1: features and backbones (7 candidates, all frozen, all logistic regression via the same `lr_cv`)
| ID | Candidate |
|---|---|
| C1 | DINOv2-S, CLS + mean of patch tokens (the DINOv2 paper's linear-eval features) |
| C2 | DINOv2-B/14, CLS |
| C3 | DINOv2-B/14, CLS + mean patch |
| C4 | DINOv2-L/14, CLS |
| C5 | DINOv2-L/14, CLS + mean patch |
| C6 | SigLIP2 So400m image embedding (`google/siglip2-so400m-patch14-384`; if it cannot load on Colab, the pre-set fallback is `google/siglip-so400m-patch14-384`) |
| C7 | Ensemble: mean of the C5 and C6 probabilities (each from its own fold-wise model) |

## Stage 2: add-ons applied to the stage-1 winner W (or to B0 if nothing wins stage 1)
| ID | Add-on |
|---|---|
| M1 | Left-right flip test-time augmentation (average features of image and mirror) |
| M2 | Several frames per visit: median P(ice) over the original frame plus up to 4 extra crew-free frames of the same visit (`src/extra_frames.py`, same pairing and QC rules), each scored by the image's fold model trained on original frames only |

Not run, with reasons: fine-tuning or LoRA (research: little or negative gain at this size, and Colab cost); kNN or
MLP heads (kNN is weaker; MLP evidence is unverified); water-mask pooling (masks exist only for 145 dev cameras,
none for test cameras); FDD fusion (already tested: no gain).

## How "better" is decided (9 comparisons in all)
For each candidate vs its reference (B0 in stage 1, W in stage 2), on the same images:
1. Out-of-fold predictions on the locked 5 dev folds **and** on 2 extra group-wise fold assignments (seeds 1, 2),
   i.e. 3 cross-validation runs.
2. **Adopt only if all three hold:**
   - the paired group-bootstrap difference in balanced accuracy on the locked folds has a **Bonferroni lower bound
     above 0** (one-sided, alpha = 0.05 / 9: the 0.56th percentile of 4,000 resamples);
   - the mean gain over the 3 runs is **at least +0.010**;
   - the gain is positive in **each** of the 3 runs.
3. Among passing candidates, take the largest mean gain; within 0.005 of each other, take the cheaper one (smaller
   backbone, fewer features).
4. Report every candidate's numbers, passing or not (`results/improve_dev_*.csv`).

## The one look at the held-out data
If a model is adopted, it is trained on all dev data and scored **once** on the locked test (209) and on 2022-23
(256), by `src/improve_confirm.py`, which writes a stamp file and refuses to run twice. It is reported as "second look,
test set reused: optimistic", side by side with the frozen model. Thresholds stay at 0.5.

## Real confirmation (later)
A clean confirmation needs new data: the 2026-27 winter (Nov 2026 to Apr 2027), collected with
`external_winter.py`-style rules after April 2027 and scored once for both the frozen and the adopted model.
