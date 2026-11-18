# Fresh validation set from recovered visits: plan frozen before any of them is scored

<!-- AI-assisted (Claude), 2026-11-18, see ai_log.md -->

**Written 2026-11-18 by Claude, at Connor's request** ("get validation data on the existing ones and find new ones
with labels if possible; look at errors first and identify bugs or flaws in methodology"). Committed **before any
recovered photo was downloaded, looked at or scored.**

## Why these photos are fresh
`build_visits.py` and `external_winter.py` dropped every visit before the camera's NIMS `createdDate`
(459 ice/clear visits in 2023-26, 432 in 2022-23). The error review showed that date is not when photos start.
`src/recover_visits.py` keeps such a visit only if the photo bucket has crew-free frames for it; all other rules are
unchanged, and gage-days already used anywhere in the project are excluded. **No model has ever seen these photos.**

## Labels (two kinds, both fixed before scoring)
1. The USGS `control_condition` label (as in the rest of the project).
2. A **blind photo verdict** by Claude from contact sheets that show no label and no prediction:
   I (ice cover over most of the visible river), O (open water), P (partial / shore ice), U (cannot tell: river not
   visible, fog, night, lens problem). Crew visible in the frame is flagged. Done before any model scores the set.

## Models (all frozen, none refit on these photos)
- **v1**: DINOv2-S CLS probe trained on dev (the model in the results).
- **v2**: DINOv2-B [CLS + mean patch] probe trained on dev (adopted by `docs/improvement_protocol.md`).
- **v3**: v2's recipe trained on all 1,815 labelled photos (dev + locked test + 2022-23). The recovered photos are new
  photos, but many come from rivers v3 trained on, so v3 is reported only as descriptive.

## Analysis
- **Primary:** v2 − v1 balanced accuracy on recovered photos with a clear photo verdict (I or O), photo verdict as
  truth; paired bootstrap over gage groups (10 km rule), B = 2,000, seed 1, 95% CI. "v2 is better on fresh data" if
  the CI is above 0.
- Secondary (descriptive): the same with the USGS label as truth; all photos; slices by river (locked-test rivers =
  rivers new to v1/v2; dev rivers; rivers new to the project); agreement between USGS label and photo verdict.
- Scored **once** by `src/score_fresh.py`, which writes `results/fresh_SCORED.txt` and refuses to run again.
- If fewer than 20 clear ice photos are recovered, the primary result is reported as too small to conclude.
