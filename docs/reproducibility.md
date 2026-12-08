# Reproducibility: pinned versions and compute

<!-- AI-assisted (Claude), 2026-12-07, see ai_log.md. From the research-grade audit (gaps 5 and 12). -->

## Software
- Python 3.12.10; torch 2.15.0+cpu; scikit-learn 1.9.1; numpy 2.5.5. Full lock: `requirements-lock.txt`.
- DINOv2 is loaded with `torch.hub.load("facebookresearch/dinov2", ...)`, which has no version pin by itself. The
  exact files used are pinned here by checksum (code cached 2026-11-30; weights from Meta's public CDN):

| File | SHA-256 |
|---|---|
| `dinov2_vits14_pretrain.pth` (v1 backbone) | `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9` |
| `dinov2_vitb14_pretrain.pth` (v2/v3 backbone) | `0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73` |
| hub code (all 157 `.py` files, sorted, hashed together) | `e3f7e6a3fe33acd0dbdf53eb9b53a1baf1f7285992536f0bc6bbeaa424a9e1f7` |

  Every embedding stage checks a re-embedding against stored features before use (cosine ≥ 0.999; see
  `src/depth_phenology_run.py embed`, `src/unlab_frames.py labpatch`), so a changed backbone stops the run.

## Data
- Images: public USGS NIMS bucket (`usgs-nims-images`); keys for every labelled photo in `results/splits.csv` and
  `results/error_analysis_predictions.csv`; unlabelled frames in `data/unlab/anchors.csv`, `data/unlab/daily.csv`
  (git-ignored; regenerate with `src/unlab_frames.py`). USGS daily values: `api.waterdata.usgs.gov/ogcapi/v1`.
  Live APIs can change; a frozen snapshot with a DOI is still to do (reports/Research grade gap analysis.md).

## Compute (approximate, from run logs; laptop CPU unless noted)
| Job | Time |
|---|---|
| Labelled-photo embeddings, DINOv2 S/B/L + SigLIP (Colab T4, 2026-11-17) | about 1 h |
| Season-tracker frames, 13,882 embeddings (2026-11-30) | 2.5 h |
| Unlabelled frames for the method round, 21,466 embeddings + anchor patches (2026-12-02) | 2.1 h |
| Patch tokens for 1,815 labelled photos | 16 min |
| M1 seasonal anchors, all variants and placebos | under 10 min per run |
| M2 temporal witness model, 5 variants × 3 fold assignments | about 1 h per run |
| M4 attention network, per variant × 3 fold assignments × 5 seeds | about 1–2 h (slower when shared) |
| Diagnostics with gage bootstraps, all methods | about 15 min |
Failed or repeated runs (out-of-memory restarts, the M2 likelihood bug, reruns to save predictions) roughly doubled
the method-round CPU time; all are logged in `ai_log.md`.
