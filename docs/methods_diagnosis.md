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
