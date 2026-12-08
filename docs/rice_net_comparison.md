# Comparison with RIce-Net (Ayyad et al. 2025)

<!-- AI-assisted (Claude), 2026-12-08, see ai_log.md. Plan: docs/methods_plan.md amendment 5 (frozen before the files
were opened). Code: src/rice_net_compare.py. Numbers: results/rice_net_r1.csv, results/rice_net_r3.csv,
results/rice_net_summary.txt. Files from the authors' HydroShare resource ff4e9c4e87ef4d7d923efe77f5ed2b83 (CC BY 4.0);
cite doi:10.1016/j.envsoft.2025.106454. -->

**What RIce-Net is (from its code):** a ResNet-50 two-class classifier (open water / ice presence) followed by a
segmentation model, trained on one USGS camera (WI_Milwaukee_River_near_Cedarburg). Every photo is first masked to a
hand-drawn river outline for that camera, cropped, and resized to 1152×640. Its released labelled set is 1,942 photos
from that one camera (2023-01 to 2024-02; 1,056 "ice_affected", 885 "ice_free").

**Safety:** the weight file is a pickle; its globals were listed without loading (only torch / torchvision /
collections / builtins) and it was loaded with `weights_only=True` and an explicit allow-list.

## R1: RIce-Net as released, on our photos (no river outlines: a disclosed handicap)
| Set | RIce-Net BA | RIce-Net AUROC | Calls ice on | v1 BA | v1 AUROC | RIce-Net − v1 BA [gage CI] |
|---|---|---|---|---|---|---|
| Dev, 1,350 photos (none used to train either model's comparison: v1 out-of-fold) | 0.527 | 0.750 | 94% (true 21%) | 0.903 | 0.959 | −0.377 [−0.403, −0.346] |
| Locked test, 209 photos (look 10) | 0.552 | 0.753 | 89% (true 30%) | 0.941 | 0.968 | −0.389 [−0.446, −0.314] |

Reading: the single-camera model does not transfer to a network of cameras without per-camera outlines; on full
scenes it calls almost everything ice (snow on banks). This is not a fair test of RIce-Net on its own camera; it
shows what it would take to deploy it across the network (an outline for every camera) and why a network-wide model
is needed. A fair same-recipe comparison (ResNet-50 retrained on our folds, R2) needs a GPU and is deferred.

## R3: our frozen v1 on RIce-Net's labelled photos (an external test with a different label source)
| Model | BA | AUROC | Precision | Recall (ice) | Specificity |
|---|---|---|---|---|---|
| v1 as frozen (dev includes 7 photos of this camera) | 0.891 | 0.980 | 0.998 | 0.784 | 0.998 |
| v1 with this camera held out | 0.890 | 0.980 | 0.998 | 0.783 | 0.998 |

Post-hoc, descriptive: the misses are a definition difference, not poor ranking. Recall of their "ice_affected"
label by month: November 0.70, December 0.15, January 0.83, February 0.82. Their label counts forming and partial ice;
ours (USGS "Ice - Cover") means a covered channel. At the cut-off that best fits their label (0.14) v1 would score
BA 0.948, but that cut was chosen on these photos and is not a result.

## What this adds to the paper
- A required comparison with the closest prior work, run on the same photos, with the handicap stated.
- An external test on another team's human labels: v1 ranks their photos almost perfectly (AUROC 0.98) and almost
  never calls open water ice (specificity 0.998); the gap is freeze-up partial ice, which our label does not cover.
