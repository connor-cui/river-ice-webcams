# Method round: what the diagnostics show (dev, 2026-12-02)

<!-- AI-assisted (Claude), 2026-12-02, see ai_log.md. Checklist: reports/Diagnostic metrics for ice classifier.md.
Numbers: results/methods_diagnostics.csv, results/methods_diagnostics_slices.csv (src/methods_diag.py). -->

All numbers are dev out-of-fold, mean over 3 site-grouped fold assignments (1,350 photos, 21% ice).

## Reading guide
- **Threshold/calibration problem:** BA falls, but AUROC, PR-AUC and BA at the best cut-off hold. Fix the cut or
  recalibrate.
- **Ranking problem:** AUROC and BA at the best cut-off both fall. No threshold can fix it; change the features.
- **Over-confidence:** calibration slope < 1, log loss up, best cut-off far from 0.5 and unstable across splits.
  Fix: temperature or Platt scaling learned on held-out training folds.
- **Group problem:** errors clustered by gage (ICC, gage SD, 10th-percentile gage accuracy).

## Findings
| Method | Pattern | Evidence | Fix |
|---|---|---|---|
| v1 | inflated scores (class weighting) | calibration intercept −1.0, mean P(ice) 0.30 vs true 0.21, best cut 0.43 | known; Platt already adopted |
| M1-a anchor residual only | **ranking loss** | AUROC 0.936 vs 0.957; BA at best cut 0.897 vs 0.911 | keep the photo features (M1-b) |
| M1-b [photo, residual] | small ranking loss, errors no longer clustered by gage | AUROC 0.949; error ICC 0.037 vs 0.079 | reduce residual noise (future) |
| M2 run 1 (bug) / 2-state | dominant noisy witness | learned qualifier error 0.5% (far below reality) | 3-state gage/visible model (done) |
| M4-a anchored attention network | **highest BA point estimate (not shown better), over-confident** | BA 0.915, MCC 0.842; fixes 53 photos v1 gets wrong and breaks 19 (photo-level McNemar p < 0.001, but photos are not independent: the gage-bootstrap ΔBA CI is [−0.002, +0.034], so the frozen "better" rule is **not** met; placebo with a random camera's anchor 0.905); calibration slope 0.28, log loss 0.386, best-cut spread 0.37; ice recall Nov–Dec 0.75, Mar–Apr 0.74 | inner-fold Platt calibration (refinement 2) |
| M4-b attention network, no anchor | same over-confidence | slope 0.31, log loss 0.364 | same |
| M5 combination | non-inferior, no gain from soft labels | BA 0.905, precision 0.859 | — |

## Ceiling
About 12.7% of crew "ice" labels sit on open-water photos (Claude's verdicts), so even a perfect classifier scored
against crew labels would show ice recall of about 0.87. v1 already scores 0.871. Gains must be shown against the
photo (Connor's blind labels) as well as against the crew labels.

## Corrections (2026-12-07, from the research-grade audit, reports/Research grade gap analysis.md)
- The photo-level McNemar test above treats photos as independent; errors cluster by gage (depth round H,
  permutation p = 0.004), so only the gage-bootstrap interval is used for claims.
- kNN and MLP heads on frozen features were never run in this project (docs/improvement_protocol.md says so).
  Earlier briefs that listed them as "tried, no gain" were wrong.

## Baselines (amendment 4, dev, run 2026-12-07; results/methods_baselines_dev.csv)
| Baseline | BA | ΔBA vs v1 [CI] | AUROC | Precision | Recall |
|---|---|---|---|---|---|
| B1 kNN head (k = 15) | 0.881 | −0.024 [−0.047, −0.009] | 0.939 | 0.659 | 0.886 |
| B2 MLP head (256) | 0.904 | −0.001 [−0.008, +0.012] | 0.959 | 0.844 | 0.851 |
| B4 image statistics | 0.657 | −0.248 [−0.297, −0.215] | 0.709 | 0.348 | 0.635 |
| B5 weather and calendar | 0.813 | −0.092 [−0.125, −0.061] | 0.894 | 0.506 | 0.848 |
| B3 USGS daily qualifier on the visit day (no training; 92% of dev photos) | 0.928 | — | — | 0.735 | 0.946 |

Reading. A plain MLP head ties v1, so the anchored attention network's higher point estimate is not just "a neural
head"; the random-anchor placebo (0.905) already pointed to the camera's own anchor. The USGS daily qualifier agrees
with the crew label on 91.7% of visit days and beats every image model against crew labels. It is not an independent
competitor: it is set by the same USGS staff, often from the same visit, and is finalised days to months later. It
is reported as a leaky reference; the camera model's case rests on being real-time, visible-ice and crew-independent.

## Refinement 2 for M4 (post-hoc, from this diagnosis; results/methods_acan_refine2.csv on branch method/acan)
Inner-fold class-balanced Platt calibration of the attention networks:
| | BA | ΔBA vs v1 [CI] | Ice recall | Precision | Log loss | AUROC |
|---|---|---|---|---|---|---|
| M4-a calibrated | 0.916 | +0.011 [−0.002, +0.039], positive in all 3 fold runs | 0.878 | 0.839 | 0.218 | 0.953 |
| M4-b calibrated | 0.912 | +0.007 [−0.0004, +0.039], positive in all 3 fold runs | 0.881 | 0.805 | 0.228 | 0.957 |
Calibration fixed the over-confidence (log loss 0.386 → 0.218, now below v1's 0.241) and the lost ice recall. Neither
variant meets the frozen "better" rule (CI lower bound > 0); both are candidates for the 2026-27 confirmation
(amendment 3), at most two, chosen now: **M4-a calibrated** and **M2-f** (3-state witness model, best calibrated).

## More labelled data (amendment 7, dev, 2026-12-10; results/methods_more_data_*.{csv,txt})
| Variant | BA | ΔBA vs v1 [CI] | Precision | Recall |
|---|---|---|---|---|
| D1a extra crew-free frames as training rows, weight 1 (main) | 0.900 | −0.005 [−0.019, +0.003] | 0.777 | 0.867 |
| D1b same, weight 0.5 | 0.902 | −0.003 [−0.013, +0.004] | 0.777 | 0.871 |
| D2ii 148 shore/anchor-ice photos added as "not ice cover" (main) | 0.896 | −0.009 [−0.020, +0.005] | 0.832 | 0.838 |
| D1a + D2ii | 0.898 | −0.007 [−0.026, +0.000] | 0.804 | 0.852 |

Descriptive: v1 calls 64% of the 148 shore-ice photos "ice cover" (median P 0.67); an "any ice" view (cover + shore +
anchor vs clear) gives BA 0.864, ice recall 0.788. Reading: more frames of the same visits add no information, and
shore-ice photos sit on the model's ice side, so teaching them as "not ice cover" only trades recall for precision.
The limit is where the label draws the line between partial and full ice (also seen in the RIce-Net external test,
December recall 0.15), not the amount of data. The next data step with a mechanism is a three-class label (open /
partial / cover) checked by a person, i.e. the noise-audit page extended with a "partial" answer, not more frames.
