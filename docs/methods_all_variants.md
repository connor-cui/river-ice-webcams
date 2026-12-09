# Every method variant tried in the method round (dev, 1,350 photos)

<!-- AI-assisted (Claude), 2026-12-08, see ai_log.md. Generated from the results files named in the table; requested by the research-grade re-audit (one table of all comparisons). -->

All rows: mean over 3 site-grouped fold assignments; ΔBA CI = paired gage bootstrap on the locked folds. "post-hoc" = chosen after seeing earlier results; "bug" = run with a code error, kept for the record. 32 rows (v1 plus 31 variants); with this many comparisons on one dev set, no single row is a confirmed gain (confirmation: the 2026-27 winter).

| Method | BA | ΔBA vs v1 | 95% CI | AUROC | Post-hoc | Source |
|---|---|---|---|---|---|---|
| v1 | 0.905 |  |  | 0.957 | no | `method/sar:results/methods_sar_dev.csv` |
| SAR-a (main) | 0.893 | -0.013 | [-0.039, +0.009] | 0.936 | no | `method/sar:results/methods_sar_dev.csv` |
| SAR-b [z,r] | 0.906 | +0.001 | [-0.013, +0.020] | 0.949 | no | `method/sar:results/methods_sar_dev.csv` |
| SAR-c [z,s] | 0.903 | -0.002 | [-0.017, +0.004] | 0.956 | no | `method/sar:results/methods_sar_dev.csv` |
| placebo random-camera anchor | 0.867 | -0.038 | [-0.066, -0.011] | 0.929 | no | `method/sar:results/methods_sar_dev.csv` |
| SAR-a on anchored rows only (locked folds) | 0.891 | -0.015 | [-0.042, +0.008] | 0.932 | no | `method/sar:results/methods_sar_dev.csv` |
| season-mean anchor vs own Oct anchor (subset) | 0.858 |  |  |  | no | `method/sar:results/methods_sar_dev.csv` |
| R2 mean-logit v1 + SAR-a | 0.909 | +0.004 | [-0.008, +0.016] | 0.952 | yes | `method/sar:results/methods_sar_refine1.csv` |
| R3 SAR-d scale-free [z,r] | 0.904 | -0.001 | [-0.012, +0.021] | 0.947 | yes | `method/sar:results/methods_sar_refine1.csv` |
| TWM-a full (main) | 0.894 | -0.012 | [-0.036, +0.007] | 0.950 | no | `method/twm:results/methods_twm_dev.csv` |
| TWM-b no unlabelled frames | 0.903 | -0.002 | [-0.020, +0.009] | 0.954 | no | `method/twm:results/methods_twm_dev.csv` |
| TWM-c no qualifier | 0.912 | +0.007 | [-0.014, +0.020] | 0.956 | no | `method/twm:results/methods_twm_dev.csv` |
| TWM-d no temporal coupling | 0.906 | +0.001 | [-0.014, +0.016] | 0.959 | no | `method/twm:results/methods_twm_dev.csv` |
| placebo shuffled qualifier | 0.827 | -0.078 | [-0.119, -0.052] | 0.898 | no | `method/twm:results/methods_twm_dev.csv` |
| TWM-f 3-state gage/visible (R1) | 0.906 | +0.001 | [-0.015, +0.025] | 0.954 | yes | `method/twm:results/methods_twm_dev_refine1.csv` |
| TWM-g 3-state, no unlabelled (R1) | 0.906 | +0.001 | [-0.003, +0.011] | 0.955 | yes | `method/twm:results/methods_twm_dev_refine1.csv` |
| TWM-a full (main) | 0.892 | -0.013 | [-0.037, +0.007] | 0.949 | bug | `method/twm:results/methods_twm_dev_run1_bug.csv` |
| TWM-b no unlabelled frames | 0.901 | -0.005 | [-0.021, +0.008] | 0.953 | bug | `method/twm:results/methods_twm_dev_run1_bug.csv` |
| TWM-c no qualifier | 0.805 | -0.100 | [-0.131, -0.071] | 0.919 | bug | `method/twm:results/methods_twm_dev_run1_bug.csv` |
| TWM-d no temporal coupling | 0.904 | -0.001 | [-0.014, +0.025] | 0.955 | bug | `method/twm:results/methods_twm_dev_run1_bug.csv` |
| placebo shuffled qualifier | 0.799 | -0.106 | [-0.149, -0.081] | 0.893 | bug | `method/twm:results/methods_twm_dev_run1_bug.csv` |
| ACAN-b no anchor (attention-MIL) | 0.907 | +0.002 | [-0.018, +0.018] | 0.957 | no | `method/acan:results/methods_acan_dev_b.csv` |
| placebo random-camera anchor | 0.905 | -0.000 | [-0.018, +0.025] | 0.955 | no | `method/acan:results/methods_acan_dev.csv` |
| ACAN-a calibrated (R2) | 0.916 | +0.011 | [-0.002, +0.039] | 0.953 | yes | `method/acan:results/methods_acan_refine2.csv` |
| ACAN-b calibrated (R2) | 0.912 | +0.007 | [-0.000, +0.039] | 0.957 | yes | `method/acan:results/methods_acan_refine2.csv` |
| M5 witness-cleaned attention network | 0.905 | -0.000 | [-0.008, +0.029] | 0.958 | no | `method/combo:results/methods_combo_dev.csv` |
| B1 kNN head (k=15) | 0.881 | -0.024 | [-0.047, -0.009] | 0.939 | no | `methods-base:results/methods_baselines_dev.csv` |
| B2 MLP head (256) | 0.904 | -0.001 | [-0.008, +0.012] | 0.959 | no | `methods-base:results/methods_baselines_dev.csv` |
| B4 image statistics | 0.657 | -0.248 | [-0.297, -0.215] | 0.709 | no | `methods-base:results/methods_baselines_dev.csv` |
| B5 weather and calendar | 0.813 | -0.092 | [-0.125, -0.061] | 0.894 | no | `methods-base:results/methods_baselines_dev.csv` |
| B3 USGS daily qualifier on visit day (no training) | 0.928 |  |  |  | no | `methods-base:results/methods_baselines_dev.csv` |
| ACAN-a full (main) | 0.915 | +0.010 | [-0.002, +0.034] | 0.956 | no | run log of 2026-12-02 (the run crashed on its placebo before writing its table); out-of-fold predictions in `data/unlab/oof/ACAN_a.npz`; quoted in commit 7414bab |
