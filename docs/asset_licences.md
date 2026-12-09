# Licences of reused assets

<!-- AI-assisted (Claude), 2026-12-08, see ai_log.md. From the research-grade re-audit. Items marked CHECK must be
confirmed from the source before publication. -->

| Asset | Used for | Licence | Source |
|---|---|---|---|
| DINOv2 code and weights (ViT-S/14, ViT-B/14, ViT-L/14) | image features (all models) | Apache 2.0 | github.com/facebookresearch/dinov2 (LICENSE) |
| SigLIP / SigLIP2 So400m | improvement-round probe; zero-shot plan | Apache 2.0 (confirmed 2026-12-08 from both model cards) | huggingface.co/google/siglip-so400m-patch14-384, google/siglip2-so400m-patch14-384 |
| torchvision ResNet-18 / ResNet-50 ImageNet weights | baselines, RIce-Net architecture | BSD-3-Clause (torchvision); CHECK weight terms | github.com/pytorch/vision |
| PyTorch, scikit-learn, NumPy, pandas, OpenCV, Pillow | code | BSD / Apache 2.0 / MIT-style (see `requirements-lock.txt`) | each project's LICENSE |
| RIce-Net code | comparison (inference recipe read, not copied) | MIT | github.com/stevensismart/RIce-Net |
| RIce-Net weights and labelled photos | comparison R1 / R3 | CC BY 4.0 (cite doi:10.1016/j.envsoft.2025.106454) | hydroshare.org/resource/ff4e9c4e87ef4d7d923efe77f5ed2b83 |
| USGS NIMS webcam images | all photos | USGS public domain (individual HIVIS images marked "Public Domain"); CHECK the bucket-wide statement with USGS | usgs-nims-images S3 bucket, apps.usgs.gov/hivis |
| USGS field-visit records (crew ice notes) | labels | USGS public data; CHECK redistribution terms | USGS water data services |
| USGS daily discharge values and qualifiers | reference, baselines | USGS public domain | api.waterdata.usgs.gov/ogcapi/v1 |
| Weather (ASOS / COOP via the Iowa Environmental Mesonet) | freezing-degree-day baseline | public data; CHECK IEM terms of use | mesonet.agron.iastate.edu |
| SegFormer-B0 (ADE20K), nvidia/segformer-b0-finetuned-ade-512-512 | shortcut tests (water/background masks) | NVIDIA Source Code License for SegFormer: research or evaluation use only, non-commercial (confirmed 2026-12-08) | github.com/NVlabs/SegFormer/blob/master/LICENSE |
