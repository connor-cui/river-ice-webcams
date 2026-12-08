# Held-out data: every look, in order

<!-- AI-assisted (Claude), 2026-12-07, see ai_log.md. Requested by the research-grade audit
(reports/Research grade gap analysis.md, gap 2). Sources: results/*_SCORED.txt stamps, docs/*_protocol.md, notebook.md,
docs/results_summary.md, docs/depth_results.md. -->

Held-out sets: **locked test** (209 photos, 39 gages never in development), **winter 2022-23** (256 photos, a winter
no model saw, mostly development rivers), **fresh visits** (108 photos). The only held-out data nobody has seen is
the **2026-27 winter** (docs/winter_2026_27_protocol.md).

| # | When | Set(s) | What was computed | Model chosen with it? | Record |
|---|---|---|---|---|---|
| 0 | before scoring | locked test | first draw of test groups rejected because test gages had been seen; redrawn before any scoring | no (no labels scored) | `results/locked_groups_REJECTED_round1_test_had_seen_gages.csv` |
| 1 | 2026-11-17 17:34 | locked test | **primary pre-registered scoring** of the frozen v1 and comparisons: BA 0.941 [0.901, 0.975] | no (frozen before) | `results/phase3_test_SCORED.txt`, docs/phase3_protocol.md |
| 2 | 2026-11-17 20:05 | winter 2022-23 | scored once, frozen v1 | no | `results/external_2022_23_SCORED.txt` |
| 3 | 2026-11-17 23:54 | locked test + winter 2022-23 | **second look**: the dev-selected v2 (C3, DINOv2-B CLS+mean) beside v1's first-look numbers; non-confirmatory | no (v2 chosen on dev; reported as second look) | `results/improve_confirm_SCORED.txt`, docs/improvement_protocol.md |
| 4 | 2026-11-18 10:22 | fresh visits | scored once | no | `results/fresh_SCORED.txt` |
| 5 | 2026-11-18 to 11-22 | held-out (both) | error analysis, Claude's blind photo verdicts, **third look**: BA against the photo on clear photos (post hoc) | no | docs/results_summary.md, `results/photo_verdicts.csv` |
| 6 | 2026-11-30 | held-out (both) | depth round A–C on frozen v1 predictions: calibration, conformal coverage, Learn-then-Test flag, label-noise rates, usability gate (rules frozen first) | no new image model; rules and maps fitted on dev | docs/depth_protocol.md, docs/depth_results.md |
| 7 | 2026-11-30 | locked-test cameras, 3 later winters | season tracker; crew-visit-day check reuses the locked-test visit days | no | docs/depth_results.md section D |
| 8 | 2026-12-01 | held-out (both) | robustness and post-hoc coverage on unseen gages; between-river variation (round H, all out-of-sample predictions) | no | docs/depth_results.md sections G–H |
| 10 | 2026-12-08 | locked test | RIce-Net (released, fixed external model) scored for comparison with v1's first-look numbers (amendment 5) | no (RIce-Net is fixed; nothing is chosen) | `results/rice_net_r1.csv` |
| 9 | 2026-12-02 to now | none (method-round models) | method round: **dev only**; amendment 3 withdrew the planned held-out scoring | — | docs/methods_plan.md amendment 3 |

**Reading.** Only look 1 (and looks 2 and 4, each a single scoring of a frozen model) is confirmatory. Everything
after the first look at a set is descriptive about the frozen v1 or explicitly labelled as a repeat look. No image
model in this project was selected on held-out data. The method-round candidates will be confirmed only on the
2026-27 winter.
