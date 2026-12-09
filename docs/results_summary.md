# Results summary (facts only; every number has a source file)

<!-- AI-assisted (Claude), 2026-11-18, see ai_log.md -->

A single place for the project's numbers. This is **not** the conclusions section: Connor writes those. "Balanced
accuracy" (BA) is the mean of ice recall and open recall; CIs are 95%, bootstrapped over gage groups (gages within
10 km merged). Thresholds are 0.5 everywhere.

## Data
| Set | Photos | Ice | Notes | Source |
|---|---|---|---|---|
| Development (5 site-grouped folds) | 1,350 | 286 | 246 gages, winters 2023-24 to 2025-26 | `results/splits.csv` |
| Locked test (scored once) | 209 | 62 | 39 gages never used in development, ≥ 10 km away | `results/splits.csv` |
| Winter 2022-23 (scored once) | 256 | 37 | a winter no model saw; mostly development rivers | `results/external_2022_23_*` |
| Fresh recovered visits (scored once) | 108 | 21 | photos no model saw, from visits an earlier rule dropped | `results/fresh_*` |

## Main result: locked test (rivers never used in development)
| Model | Dev BA | Test BA [95% CI] |
|---|---|---|
| Month only | 0.760 | 0.768 [0.686, 0.844] |
| FDD (freezing degree days) | 0.629 | 0.626 [0.542, 0.707] |
| ResNet-18 probe | 0.838 | 0.857 [0.768, 0.924] |
| LP-FT ResNet-18 (seed 0; 3-seed mean) | 0.862 | 0.867 (0.885) |
| **DINOv2-S probe (v1, primary)** | 0.903 | **0.941 [0.901, 0.975]** |

Pre-registered comparisons (Holm): DINOv2 − month +0.172 [+0.085, +0.260]; DINOv2 − FDD +0.319 [+0.239, +0.405];
both p < 0.001. Source: `results/phase3_test_results.csv`, `phase3_test_paired.csv`; plan `docs/phase3_protocol.md`.

## Checks on the main result
| Question | Finding | Source |
|---|---|---|
| Does a random split inflate the score? | DINOv2 0.903 grouped vs 0.917 random (+0.014); a model that never looks at the photo scores 0.50 grouped vs 0.73 random | `results/phase3_leakage.csv` |
| Does it hold in another year? | train 2023-25 → test 2025-26: 0.915; winter 2022-23 (a winter no model saw, but 230 of 256 photos are from dev gages): 0.916 [0.834, 0.981] | `phase3_temporal.csv`, `external_2022_23_results.csv` |
| Does it read the water or the banks? | water-only 0.87–0.90 vs background-only 0.73–0.79 (dev); in same-site swaps the prediction follows the water 69% of the time → "mainly the water" | `phase3_shortcut_summary.csv` |
| How good are the labels? | in a blind visual check, of all "Ice - Cover" labels, the photo shows open water in 3 of 62 (4.8%) on the locked test, 5 of 37 (13.5%) in winter 2022-23 and 2 of 21 (9.5%) in the fresh set (pooled 10 of 120, 8.3%); open labels ~99% right; ~11% of photos are unusable | `photo_verdicts.csv`, notebook 2026-11-18 |
| Score against the photo instead of the label | clear held-out photos: v1 0.975 (vs 0.951 against the USGS label). About half of that rise comes from leaving out the hard (partial/unusable) photos, not from the label correction; the verdicts are Claude's, not yet checked by a person | notebook 2026-11-18 |

## Improvement round (selected on development data only)
| Evidence | v1 (DINOv2-S CLS) | v2 (DINOv2-B CLS + mean patch) | Difference |
|---|---|---|---|
| Dev cross-validation | 0.903 | 0.931 | +0.028 [+0.009, +0.047] |
| Grouped CV over all 1,815 labelled photos (not independent: 1,350 are the selection data) | 0.911 | 0.932 | +0.022 [+0.011, +0.034] |
| Locked test, USGS label (second look) | 0.941 | 0.945 | +0.005 [−0.022, +0.036] |
| Winter 2022-23, USGS label (second look) | 0.916 | 0.914 | −0.002 [−0.037, +0.018] |
| Held-out clear photos, photo truth (third look; post hoc; rests on 5 discordant photos, exact McNemar p = 0.06, photo-level, so not used for claims: photos within a gage are not independent) | 0.975 | 0.989 | +0.014 [+0.002, +0.036] |
| Fresh photos, photo truth (first look; 9 clear ice → too small; the +0.000 lower bound is a bootstrap edge, exact McNemar 4–0 p = 0.125) | 0.938 | 0.963 | +0.025 [+0.000, +0.058] |

Other metrics (exploratory, chosen after scoring; all 573 held-out photos pooled, USGS label, v2 − v1): accuracy
+0.016 [+0.002, +0.033], ROC AUC +0.005 [+0.001, +0.011], open-water recall +0.022 [+0.007, +0.043], ice recall
−0.008 [−0.045, +0.027], ice precision +0.058 [+0.016, +0.116], errors 39 → 30. Source: `results/v1_v2_all_metrics.csv`.

Sources: `results/improve_*`, `v3_*`, `fresh_*`; plans `docs/improvement_protocol.md`, `docs/fresh_visits_protocol.md`.
v3 = v2's recipe trained on all 1,815 labelled photos (no fair test left; used by the try-it tool).

## Why the held-out gains are hard to see (2026-11-18; descriptive)
| Set | Ceiling vs USGS label | v1 | Room left | Smallest detectable v2 − v1 (80% power) |
|---|---|---|---|---|
| Locked test | 0.966 | 0.941 | 0.025 | 0.042 |
| Winter 2022-23 | 0.928 | 0.916 | 0.012 | 0.042 |
| Fresh | 0.952 | 0.943 | 0.010 | 0.081 |
| All held-out pooled | 0.953 | 0.932 | 0.020 | 0.030 |

The ceiling is the score of a model that is right about every clear photo and matches the label on every partial or
unusable one (it uses Claude's photo verdicts). On every set, the smallest detectable difference is bigger than the room
left, so no image model could show a significant gain against the USGS label here. Of v1's 39 pooled held-out errors,
24 are on disputed-label, partial-ice or unusable photos. The other 15 are false "ice" on clear open water; v2 has 8.
Neither model misses a clear ice photo. The dev learning curve is still rising: about +0.01 to +0.02 per doubling of
training sites. Sources: `results/ceiling_power.csv`, `error_breakdown.csv`, `learning_curve_dev.csv`; report
`reports/Why ice classifier gains stall.md`.

## Temporal context (2026-11-19; development data only; plan frozen first)
| Candidate | Balanced accuracy minus single photo (95% CI) | Fixed / broken |
|---|---|---|
| T1: median with d−1 and d+1 noon frames (**primary**) | −0.0044 [−0.0107, +0.0012] | 6 / 10 |
| T-pre: mean with d−1 (descriptive) | −0.0036 [−0.0116, +0.0029] | 7 / 12 |
| P7: placebo, d−7 and d+7 (descriptive) | −0.0205 [−0.0371, −0.0032] | 19 / 49 |

Decision by the frozen rule: **no gain**; T1 not adopted. Group sign test 5 for / 8 against (p = 0.58); the three fold
runs give −0.0044, −0.0032, −0.0040. A neighbouring-day frame lands on the other side of 0.5 from the labelled photo for
4.0–4.4% of frames (6.9% of photos have at least one; week-away frames: 12–15% of frames, 21% of photos). On the
model's errors the rate is 25%, but only 6 of 69 error photos have every neighbour disagree, which the median needs. Sources: `results/temporal_dev_*.csv`, `temporal_dev_decision.txt`; plan
`docs/temporal_protocol.md`.

## Weather fusion and a review flag (2026-11-19; development data only; plan frozen first)
| Comparison (dev, site-grouped folds) | Balanced accuracy difference (95% CI) |
|---|---|
| Image + air temperature (mean on d−1 and sqrt AFDD) vs image only, same stacker (F − F0, **primary**) | −0.0034 [−0.0133, +0.0064] |
| Same, repeat fold runs | −0.0127 [−0.0242, −0.0023]; −0.0104 [−0.0216, +0.0005] |
| Image + temperature vs v2 (F − S, deployment) | −0.0051 [−0.0174, +0.0062] |

Decision by the frozen rule: **no gain**; not adopted. Temperature improves class-balanced log loss a little (F − F0
−0.0133 [−0.0239, −0.0026]) but not the calls.

Review flag (development only; dev was partly looked at before): flagging the 8% of photos with v2's smallest margin
holds 31 of 70 dev errors (44% [32%, 57%]; chance 8%); adding neighbouring days catches as many (31), but 9 of them are different
errors (MN − M 0.000 [−0.17, +0.16]); dev cannot tell the two rules apart. Tested on 2026-27
(Amendment 4). Sources: `results/weather_fusion_*`, `review_flag_dev*.csv`; plan
`docs/weather_and_review_flag_protocol.md`.

## What is still Connor's
- His own conclusions and the Decisions log in `notebook.md`.
- **The blind label check** (`checks/label_check.html`, 80 photos): turns the AI's label-noise estimate into his own.
- Rewriting `docs/limitations_draft.md` in his own words.

## Depth round (2026-11-30; plan frozen first)
Independent re-check: 0.941 reproduces exactly; no shared gage, camera, image or visit; label-permutation control
0.496. Calibration (Platt on dev): held-out Brier 0.052 → 0.044 (−0.008 [−0.015, −0.001]). Class-conditional conformal
coverage holds on held-out photos (α 0.05: ice 0.970, open 0.945; on the 235 photos from 44 gages never in dev 0.971 / 0.946). Learn-then-Test review threshold (|p − 0.5| ≥ 0.19,
fixed on dev): held-out selective error 0.035 [0.015, 0.061] at 92% coverage; the 7.7% flagged hold 14 of 29 errors.
Label noise on held-out clear photos (AI verdicts): α 0.127 (8/63), β 0.015 (5/323); confident learning finds only
α ≈ 0.02–0.035. Breakup effect not shown (7 Mar–Apr photos). Noise-robust training: no gain. Usability gate AUROC
0.855 [0.732, 0.946]. Season layer on 3 new winters of the 39 test cameras (74 camera-winters, 13,882 noon frames): a sticky HMM beat the planned threshold baseline (daily BA 0.828 vs 0.797, +0.031 [+0.014, +0.047]), but a post-hoc check (G) shows that baseline was handicapped by cutting the calibrated score at 0.5: against an uncalibrated cut the HMM is equally accurate (+0.007 [−0.005, +0.017]) and its real gain is a steadier record (1.1 ice runs per winter vs 1.9 for a 7-day median, 5.5 unsmoothed); placebo check: a camera matches its own gage better than other gages in the network (+0.079 [+0.047, +0.105]) and in its state (+0.047 [+0.011, +0.076]); vs its nearest neighbour or its own other winters it is borderline (post-hoc); ice-on/off dates are about 11 days from the USGS proxy for every method (HMM vs threshold −1.3 [−3.4, +1.3] d, not shown); predicted "USGS ice-off later" not supported (−2.3 [−8.3, +2.8] d). Adopted for v1 (`src/v1_uncertainty.py`, try-it tool): calibration, 95% conformal set, Learn-then-Test review flag, HMM daily state; not adopted: robust retraining, usability gate, HMM dates. Sources: `results/depth_*`; details `docs/depth_results.md`; plan `docs/depth_protocol.md`.

Accuracy differs between rivers more than chance (depth round H: permutation p 0.004 over 125 gages; 9 gages hold 34% of errors in 21% of photos); March–April photos have fewer errors than mid-winter (OR 0.44 [0.26, 0.76], exploratory). Details `docs/depth_results.md` section H.
