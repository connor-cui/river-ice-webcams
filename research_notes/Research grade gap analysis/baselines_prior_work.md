# Baselines and prior work a river-ice webcam classification paper must compare against

<!-- AI-assisted (Claude), 2026-12-07. Research notes only; no project file was edited. "Verified" = read in this session
(web page, GitHub API or project file). "Not verified" = from a search snippet or general knowledge; check by hand. -->

## 1. RIce-Net (Ayyad et al. 2025): method, data, metrics, code, licence, and whether it runs on other NIMS photos

### Takeaway
RIce-Net is a two-stage pipeline: a ResNet-50 binary classifier (open water vs ice), then, for "ice" images, a segmentation model that gives the ice fraction inside a hand-drawn river polygon. It was trained on 2023 images and tested on 2024 images from one or a few USGS NIMS stations, plus a transfer test at one unseen station. The released code (MIT licence) only runs inference, and its config is hard-coded to one camera. Weights and data are on HydroShare (CC BY 4.0, 1.6 GB). It can run on other NIMS photos only after you draw a river polygon and crop for each camera, or you run it unmasked, which is outside its training distribution. The project has not run it (`docs/plan.md` lists it only as an optional "stretch" analysis).

### Cited Findings
- **Citation.** Ayyad, Temimi, Abdelkader, Henein, Engel, Lotspeich, Eggleston, "RIce-Net: Integrating ground-based cameras and machine learning for automated river ice detection", *Environmental Modelling & Software* 190, 106454, published 15 Apr 2025. Hybrid open access under **CC BY-NC-ND**. OpenAlex counts 8 citations (3 in 2025, 5 in 2026). — [OpenAlex record](https://api.openalex.org/works/doi:10.1016/j.envsoft.2025.106454)
- **Abstract (paraphrased).** USGS qualifies water levels and streamflow for ice conditions "on a later date". RIce-Net uses NIMS ground-camera images: a binary classifier flags ice-affected images, segmentation estimates ice-coverage fraction, and the two produce a near-real-time ice flag. It was trained on 2023 images from "selected stations" and tested on 2024 images, with a scalability/transfer test at one station not used in training. Its flags "align well" with USGS reports. — [OpenAlex record](https://api.openalex.org/works/doi:10.1016/j.envsoft.2025.106454)
- **Classifier architecture (verified from code).** `torchvision.models.resnet50()` with its `fc` layer replaced by `nn.Linear(2048, 2)`. Classes are `['Open Water', 'Ice Presence']`, and the call is argmax over softmax. — [RIce-Net/utils/classification.py](https://github.com/stevensismart/RIce-Net/blob/main/RIce-Net/utils/classification.py)
- **Segmentation (verified from code).** The segmentation model is loaded as a whole pickled PyTorch model (`torch.load(path)`), so the architecture is not named in the code. Ice coverage = ice pixels ÷ a fixed river-polygon pixel count (`PIXELS = 614847`), and segmentation runs only when the classifier says ice. — [segmentation.py](https://github.com/stevensismart/RIce-Net/blob/main/RIce-Net/utils/segmentation.py), [code.ipynb](https://github.com/stevensismart/RIce-Net/blob/main/RIce-Net/code.ipynb)
- **Preprocessing (verified from code).** The config is hard-coded to the station `WI_Milwaukee_River_near_Cedarburg`. A hand-drawn river polygon in 1920×1080 pixel coordinates blacks out everything off the river. Then the image is cropped (`CROP = [312, None, 128, None]`), resized to 1152×640 and ImageNet-normalised. — [config.py](https://github.com/stevensismart/RIce-Net/blob/main/RIce-Net/utils/config.py), [Dataset.py](https://github.com/stevensismart/RIce-Net/blob/main/RIce-Net/utils/Dataset.py)
- **Repository contents (verified via GitHub API).** `code.ipynb` plus four utils files. There is **no training script**. Licence is **MIT**. Created and last pushed 17 Sep 2025, 14 commits, 1 star. The weights files (`weights/classification_model.pth`, `weights/segmentation_model.pth`) are not in the repo. — [GitHub repo](https://github.com/stevensismart/RIce-Net)
- **HydroShare resource.** "RIce-Net dataset: River Ice detection" holds the classification and segmentation training data plus model weights, 1.6 GB, licensed **CC BY 4.0**. The listed coverage is one station, Milwaukee River near Cedarburg, WI (43.2798 N, 87.9427 W). The README says training used 2023 images and testing used 2024 images. Created 26 Jan 2025, last updated 26 Sep 2025. The file listing did not render, so image counts are unknown. — [HydroShare ff4e9c4e…](https://www.hydroshare.org/resource/ff4e9c4e87ef4d7d923efe77f5ed2b83/) (DOI 10.4211/hs.ff4e9c4e87ef4d7d923efe77f5ed2b83)
- **Training sites conflict.** The repo and HydroShare README name one training station. The journal abstract says "selected stations". A later Stevens talk summary, seen only as a search snippet and not verified, says the flags aligned with USGS at unseen stations and that the system "operated reliably for one full water year at two distinct stations". — [GitHub README](https://github.com/stevensismart/RIce-Net); [OpenAlex](https://api.openalex.org/works/doi:10.1016/j.envsoft.2025.106454)
- **Metrics.** Not verified: ScienceDirect and pubs.usgs.gov both returned HTTP 403 to automated fetch. The project's own plan already lists "RIce-Net backbone, metrics, '94% accuracy'" as unverified. The backbone is now verified as ResNet-50 (see above). — [docs/plan.md, line 311](../../docs/plan.md); [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S1364815225001380)
- **Papers citing RIce-Net.** Semantic Scholar lists 6. None is a camera river-ice classifier: an echo-state temperature forecaster for freeze-up and breakup (Sustainability 2026), a remote-sensing image-restoration paper, CrowdICE (DOI 10.1016/j.hydrch.2026.100038; abstract not available, not read), GRIME2 trail-camera stage measurement (WRR 2026), a capacitive PV ice sensor, and a GF-2 satellite river-ice segmentation benchmark (TGRS 2025). — [Semantic Scholar citations API](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1016/j.envsoft.2025.106454/citations?fields=title,year,venue,externalIds,abstract&limit=50)
- **Project status.** Not run. RIce-Net appears as the direct precedent and an optional "RIce-Net weights comparison" stretch analysis. — `docs/plan.md` (lines 20, 232–238); `reports/New methods for river ice classifier.md` (para. 2 of the witness-model section)

### Inferences
- **Two fair comparisons are possible, and they answer different questions.**
  - **(a) Off-the-shelf transfer.** Run the released ResNet-50 classifier, with no retraining, on the project's held-out photos (locked test, winter 2022-23, fresh set). This asks whether a published single-site model transfers to 39+ unseen gages. It is cheap: ResNet-50 inference on about 570 photos takes minutes on CPU. But it needs a choice about masking. Either (i) draw one river polygon per test camera, which is about 40–60 polygons and must be done blind to labels, or (ii) feed unmasked full frames. Option (ii) is out of distribution for RIce-Net and would be criticised as unfair to it. Report both if possible, and say which one the authors' design matches (i).
  - **(b) Architecture retrained on project data.** Fine-tune an ImageNet ResNet-50 on the project's dev folds with RIce-Net's preprocessing (resize, ImageNet normalisation, binary softmax). This separates "their model and data" from "their architecture". The project's LP-FT ResNet-18 (dev 0.862, test 0.867) is the nearest existing analogue but is not the same network.
- **Practical traps (inference, not tested).**
  - Both `.pth` files appear to be whole pickled modules. `classification.py` calls `load(path).state_dict()`, which implies a pickled `nn.Module`. Since PyTorch 2.6, `torch.load` defaults to `weights_only=True`, so these files probably need `weights_only=False`, which runs pickled code. Treat the HydroShare download as untrusted: load it in an isolated environment and check it first. The project venv has torch 2.15.
  - The segmentation pickle probably needs the library that defined its class (e.g. segmentation_models_pytorch; not verified).
  - NIMS frame sizes vary by camera, but the polygon and crop assume 1920×1080.
  - The project's own crops (top 100 px, bottom text strip) differ from RIce-Net's. Run RIce-Net on the original full frames, not the project crops.
- **Scoring rule.** Only the classifier stage is needed for a binary comparison. If the segmentation stage is also used, any rule like "ice if coverage > x%" must have x fixed before scoring, for example x = 0 so the classifier's own call stands.
- **Licences allow research comparison.** Code is MIT and data/weights are CC BY 4.0 with citation. The paper's CC BY-NC-ND licence only limits reuse of the paper text and figures.

### Gaps
- The paper's exact stations, image counts, classifier and segmentation metrics, segmentation architecture, and the agreement statistic with USGS flags could not be read (ScienceDirect/USGS 403). Connor should download the open-access PDF from the DOI and read sections 2–4.
- Whether the HydroShare weights load on current PyTorch, and whether they are the 2023-trained single-station model or a multi-station one, is untested.
- The CrowdICE (2026) abstract was not available, so its overlap is unknown.

## 2. Other river/lake-ice camera methods, 2025–2026 work, and satellite references

### Takeaway
Every prior camera method found is a pixel segmentation model, trained and tested on one site or a few, with hand-drawn pixel masks: ETH lake-ice webcams, Pei et al. 2023, the Dauphin River/IceMaskNet line, IceHrNet, and the Nenjiang camera. None is a multi-gage image-level classifier trained on field-note labels. So none can be run as a like-for-like baseline without pixel labels; they belong in related work, with RIce-Net as the only runnable competitor. No 2025–2026 camera river-ice classifier was found. Satellite river-ice products are too coarse, too infrequent or geographically mismatched to validate *daily* ice state at most USGS gages. Copernicus RLIE is Europe-only, 60 m pixels, and degraded under 100–150 m river width. VIIRS is 375 m. Landsat revisits every 16 days.

### Cited Findings
- **Prabha, Tom, Rothermel, Baltsavias, Leal-Taixé, Schindler 2020** ("Lake Ice Monitoring with Webcams and Crowd-Sourced Images", ISPRS Congress 2020). Semantic segmentation with DeepLab v3+ and a "Deep-U-Lab" variant. Average IoU is about 71% across cameras and about 69% across winters, and 60% on images scraped from photo-sharing sites. — [arXiv 2002.07875](https://arxiv.org/abs/2002.07875); [ISPRS Annals V-2-2020-549](https://isprs-annals.copernicus.org/articles/V-2-2020/549/2020/)
- **Tom et al. 2020, Remote Sensing 12(21):3555.** Lake detection and lake-ice monitoring with webcams and crowd-sourced images (DeepLab v3+, TensorFlow), with a companion that combines webcams and satellite data. — [MDPI](https://mdpi.com/2072-4292/12/21/3555); [arXiv 2010.14300](https://doi.org/10.48550/arxiv.2010.14300)
- **ETH code and data.**
  - Code: `prs-eth/deeplab-lakeice-webcams` (TensorFlow, ships a pre-trained model trained on St. Moritz Cam0, winter 2016-17). GitHub reports no licence file and a last push in Feb 2022.
  - Data: Photi-LakeIce, 4,017 images, 876 MB, webcams at Lakes St. Moritz and Sihl, pixel-wise ground truth. Also no licence file.
  - Sources: [code repo](https://github.com/prs-eth/deeplab-lakeice-webcams); [dataset repo](https://github.com/prs-eth/photi-lakeice-dataset). Licence and push date verified via GitHub API; image count from search snippet.
- **Pei, She & Loewen, *Cold Regions Science and Technology* 206 (2023; online 2022).** "Deep learning based river surface ice quantification using a distant and oblique-viewed public camera". A hybrid pipeline (classification → rectification → segmentation → ice-pan properties) estimates surface ice concentration from a rooftop public camera over five freeze-up seasons. Accuracy figures not retrieved. — [ScienceDirect abstract](https://www.sciencedirect.com/science/article/abs/pii/S0165232X22002555); [U. Alberta thesis](https://era.library.ualberta.ca/items/1facec79-c8bd-4c0d-98da-6e8beeb70e36); [SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4189795)
- **"River Ice Detection and Classification using Oblique Shore-based Photography", *Cold Regions Science and Technology* (2024).** — [ScienceDirect S0165232X24001848](https://www.sciencedirect.com/science/article/abs/pii/S0165232X24001848)
  - The matching work in a U. Ottawa thesis (Ansari) adapts IceMaskNet (an improved Mask R-CNN) to oblique, low-quality shore-camera images of the Dauphin River over four winters. — [Ansari thesis](https://ruor.uottawa.ca/items/0837fa4d-c436-43cc-a470-7ad8a342fa69)
  - Reported figures conflict between versions: 90% detection / 86% segmentation on shore data vs 95% / 91% on aerial imagery. Authorship and figures are not verified against the journal version.
- **IceMaskNet, *Cold Regions Science and Technology* 2021.** Mask R-CNN on aerial photography, six river-ice categories. — [ScienceDirect S0165232X21001051](https://www.sciencedirect.com/science/article/abs/pii/S0165232X21001051)
- **IceHrNet (Yang et al., arXiv 2310.00310, 2023; submitted to *J. Hydrology*).** HRNet backbone with ASPP and decoder heads, for fixed-camera river-ice *segmentation* (the IPC_RI_SEG dataset, river not named). A style-transfer "zero-shot" strategy reaches about 87% mIoU vs 25% with no stylisation and 65% with conventional stylisation. Code is MIT, last pushed Sep 2023 (verified via GitHub API). — [arXiv](https://arxiv.org/abs/2310.00310); [GitHub PL23K/IceHrNet](https://github.com/PL23K/IceHrNet)
- **Water 16(1):58 (2024).** A camera about 9 m high on the Nenjiang River (China) gives ice concentration, area and velocity during breakup. — [MDPI](https://doi.org/10.3390/w16010058)
- **2025–2026 search.** Two searches found no 2025–2026 ground-camera river-ice *classifier* other than RIce-Net. The nearest are satellite or tabular studies: a Tibetan Plateau CNN-LSTM river-ice identification (F1 0.82/0.92), St. Lawrence SAR patch CNN classification (2025), and a GF-2 satellite segmentation benchmark (TGRS 2025). — [Tibetan Plateau (ResearchGate)](https://www.researchgate.net/publication/392219710_Machine_Learning-Enhanced_River_Ice_Identification_in_the_Complex_Tibetan_Plateau); [St. Lawrence](https://www.cs.toronto.edu/~quyf/papers/published/river_env.pdf); [GF-2 benchmark](https://www.researchgate.net/publication/395173484_River_Ice_Fine-grained_Segmentation_A_GF-2_Satellite_Image_Dataset_and_Deep_Learning_Benchmark)
- **Copernicus RLIE (River and Lake Ice Extent).** Sentinel-1, Sentinel-2 and combined products, 60 m pixels on 110 km tiles, from 1 Sep 2016. Classification quality "may be reduced" for rivers narrower than 150 m (S1) or 100 m (S2). Validated against in-situ data from Czechia, Finland, Hungary and Serbia. Thin or snow-free dark ice is a known S2 error, and smooth ice is a known S1 error. Coverage follows the EU-Hydro network, so the product is European. — [Copernicus FAQ, width limit](https://land.copernicus.eu/en/faq/products/water-bodies/is-there-a-limitation-on-the-size-of-lakes-and-rivers-for-detection-of-ice-in-the-high-resolution-ice-products-generation); [validation FAQ](https://land.copernicus.eu/en/faq/products/water-bodies/what-data-were-the-high-resolution-river-and-lake-ice-extent-rlie-products-validated-with); [product page](https://land.copernicus.eu/en/products/water-bodies/high-resolution-aggregated-river-and-lake-ice-extent)
- **NOAA VIIRS river-ice/flood maps.** 375 m pixels, with a river/lake-ice class among eight pixel types. Built for Alaska after the 2013 Galena ice-jam flood. Limited by cloud, sun angle and validation; distributed via RealEarth. — [NOAA NESDIS](https://www.nesdis.noaa.gov/news/leo-satellites-monitor-river-ice-and-keep-communities-safe); [VIIRS flood quick guide](https://ramsdis.cira.colostate.edu/rammb/training/visit/quick_guides/VIIRS_Flood_Areal_Extent_Quick_Guide_v4.pdf)
- **Abdelkader et al. 2024, Remote Sensing.** Same group as RIce-Net. A Google Earth Engine system fusing satellite and citizen-science observations reached CSI 0.82 against observed river status on 2023 Alaska ice-jam events. — [DOAJ record](https://doaj.org/article/282b456179a943c792d608e921d28e25) (search snippet; not opened)
- **Yang, Pavelsky & Allen 2020.** Global river-ice extent from Landsat fell 2.5 percentage points over 1984–2018. The project already cites this for motivation. — [MODIS science team abstract](https://modis.gsfc.nasa.gov/sci_team/pubs/abstract_new.php?id=39816); `reports/New methods for river ice classifier.md`

### Inferences
- **Why the segmentation papers are not runnable baselines.** They need pixel masks per camera, and the project has image-level labels only (SegFormer water masks exist for 145 dev cameras and none for test cameras, per `docs/improvement_protocol.md` line 40). Reviewers will accept a related-work paragraph that states this. The honest positioning is: prior camera work is single- or few-site segmentation; this project is image-level classification across about 285 gages, trained on field notes.
- **The one segmentation-style comparison that is cheap.** A "fraction of the water mask that is bright/white" heuristic (Q3) borrows the segmentation idea without pixel labels.
- **Satellite references cannot validate daily ice state at most USGS gages.** RLIE does not cover the US. VIIRS (375 m) and MODIS (250–500 m) pixels are wider than most NIMS-gaged rivers. Landsat (30 m, 16-day revisit) and Sentinel-2 (10–20 m, about 5-day revisit; general knowledge, not verified here) are optical, so cloud and short winter days cut usable dates further. Sentinel-1 SAR (10 m, cloud-independent) could in principle spot-check the widest gaged rivers on overpass days, but no ready-made US river-ice product from it was found, and smooth-ice errors are documented. At most a satellite check is a small, descriptive side analysis on a few wide rivers, not a reference for the main result. The USGS daily qualifier remains the only daily, gage-specific reference, and the project already uses it in the depth round.

### Gaps
- Accuracy figures for Pei et al. 2023 and the 2024 CRST shore-photography paper were not retrieved (paywalled), and the 2024 paper's authorship was not confirmed.
- Whether any 2026 paper (e.g. CrowdICE) uses NIMS images is unknown. A Google Scholar "cited by" check on RIce-Net by hand is advised.
- No source was found on the width distribution of NIMS-gaged rivers. The claim that most are narrower than 100–150 m is an inference.

## 3. Generic baselines reviewers expect, and which the project has

### Takeaway
The project already covers the hard parts: frozen-foundation-model probes (DINOv2 S/B/L, SigLIP), a fine-tuned CNN (LP-FT ResNet-18), ensembles, TTA, temporal and weather fusion, and the trivial baselines (majority, month, freezing degree days). It is missing the cheap, "obvious" baselines that reviewers in hydrology and applied-CV venues tend to ask about:
- zero-shot SigLIP/CLIP (protocol frozen, not run)
- a colour/brightness heuristic
- copying the USGS daily ice qualifier as a predictor
- a day-of-year/latitude/weather-only model
- one modern fine-tuned CNN or ViT (ConvNeXt or EfficientNet)
- RIce-Net (Q1)

One correction to the brief: **kNN and MLP heads were not run** as image classifiers. They were explicitly excluded in `docs/improvement_protocol.md` (lines 39–40). The trained attention head (ACAN, methods-plan M4) has dev results.

### Cited Findings
- **Majority / month / FDD exist.**
  - Majority: dev BA 0.50 (`notebook.md` line 58).
  - Month-only: dev 0.760, locked test 0.768 [0.686, 0.844].
  - FDD: dev 0.629, test 0.626.
  - DINOv2-S beats month by +0.172 and FDD by +0.319, Holm p < 0.001.
  - Month scores 0.50 on the month-matched and Jan–Feb subsets.
  - Sources: `results/baselines_dev.csv`; `docs/results_summary.md` (main result table).
- **Fine-tuned CNN exists.** ResNet-18 linear probe: dev 0.838, test 0.857. LP-FT ResNet-18: dev 0.862, test 0.867; 3-seed mean 0.885. The 5-fold LP-FT run took about 15 min on a Colab T4. — `docs/results_summary.md`; `notebook.md` (Colab run, 2026-11-16)
- **Frozen probes and ensembles exist.** Dev BA:

  | Model | Dev BA |
  |---|---|
  | DINOv2-S CLS (v1) | 0.903 |
  | DINOv2-B CLS + mean patch (v2) | 0.931 |
  | DINOv2-L | 0.932 |
  | SigLIP So400m | 0.938 |
  | DINOv2-L + SigLIP ensemble | 0.937 |

  Flip TTA and multi-frame median gave no gain. — `notebook.md` (stage 1 table); `docs/improvement_protocol.md`
- **Temporal and weather fusion exist; both null by frozen rules.** Neighbour-day median, image + air-temperature stacker. — `docs/results_summary.md` (Temporal context; Weather fusion)
- **kNN/MLP heads not run.** "Not run, with reasons: … kNN or MLP heads (kNN is weaker; MLP evidence is unverified)". The only kNN in `src/` is a 1-NN cosine classifier in `src/phase3_dev_checks.py` (line 65–71), apparently a check rather than a reported baseline (purpose not verified). — `docs/improvement_protocol.md` lines 39–40
- **Trained attention head exists (dev only).** ACAN and its placebo vs v1 are in `results/methods_acan_dev.csv` and `methods_acan_dev_b.csv`. For example, the random-camera-anchor placebo gives ΔBA −0.0004. Variant (b) of M4 is plain attention-MIL on frozen DINOv2. — `docs/methods_plan.md` Amendment 1
- **Zero-shot SigLIP: protocol frozen, not run.**
  - Protocol (frozen 2026-11-30): `google/siglip2-so400m-patch14-384` (fallback siglip-so400m), six fixed prompts, call ice if cos(ice) − cos(open) ≥ 0.
  - Results status: "Patch maps, SigLIP zero-shot | not built".
  - Sources: `docs/depth_protocol.md` section F; `docs/depth_results.md` line 185.
- **Colour/brightness heuristic: none found.** A grep of `notebook.md` and `docs/` for brightness/luminance/colour/HSV found no such baseline. An earlier report recommended luminance and Laplacian-variance baselines only for the *usability* gate. — `reports/Deeper methods for ice classifier.md` (Method 5)
- **USGS daily qualifier as predictor: not run.** The qualifier (ICE, or ESTIMATED / BACKWATER+ESTIMATED in Oct–May) was used only as the *reference* for the daily HMM season layer: daily BA 0.828 vs 0.797, ice-on/off dates about 11 days off. "Note–qualifier coupling … has not been measured." — `docs/depth_protocol.md` (amendment before section F); `docs/results_summary.md` (Depth round); `reports/New methods for river ice classifier.md` (Unknowns)
- **Sites learning curve exists.** About +0.01 to +0.02 per doubling of training sites. — `docs/results_summary.md`; `results/learning_curve_dev.csv`
- **Why the probes are trusted over fine-tuning.**
  - kNN runs 2–3 points below linear probes at every DINOv2 size ([DINOv2 GitHub](https://github.com/facebookresearch/dinov2), as quoted in `reports/Ice classifier improvement methods.md`).
  - LP-FT beats plain fine-tuning by about 10% out of distribution ([Kumar et al. 2022](https://arxiv.org/abs/2202.10054)).
  - Zero-shot SigLIP is the standard "what does supervision buy" control ([Zhai et al. 2023](https://arxiv.org/abs/2303.15343)).
- **Standard references for missing models** (cited by well-known arXiv IDs; not opened this session): CLIP ([Radford et al. 2021](https://arxiv.org/abs/2103.00020)), EfficientNet ([Tan & Le 2019](https://arxiv.org/abs/1905.11946)), ConvNeXt ([Liu et al. 2022](https://arxiv.org/abs/2201.03545)).
- **Pixel-threshold precedent.** Snow and phenology webcam work uses per-camera reference images and pixel thresholds, so a colour heuristic has a published lineage. — [WEBSNOW, ISPRS 2020](https://isprs-annals.copernicus.org/articles/V-2-2020/695/2020/isprs-annals-V-2-2020-695-2020.pdf); [PhenoCam, Richardson et al. 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC5848786)
- **Qualifier timing.** USGS applies ice qualifiers "on a later date" (RIce-Net abstract), and legacy WaterServices is being decommissioned (throttling began 16 Nov 2026), so qualifier pulls should use the new OGC daily-values API. — [OpenAlex RIce-Net](https://api.openalex.org/works/doi:10.1016/j.envsoft.2025.106454); [USGS blog](https://waterdata.usgs.gov/blog/api-waterservices-decom) (as cited in `reports/New methods for river ice classifier.md`)

### Inferences
- **The qualifier baseline is the one a hydrologist reviewer will ask about first**: "USGS already flags ice days; what does the camera add?" It is also leaky, because hydrographers likely set the qualifier partly from the same field-visit notes that are the labels, and it is assigned retrospectively. Report it as an *upper-bound operational reference*, not a competitor. Score it on visit days (qualifier on the visit date vs the field-note label), and say plainly that the camera's claim is real-time, per-image evidence the qualifier cannot give until later.
- **A colour heuristic and zero-shot SigLIP together show how hard the task is.** If a whiteness threshold already reaches 0.85, the deep model's margin shrinks. If it sits near month-only, the image model clearly earns its keep. Both are label-free or nearly so.
- **One modern fine-tuned CNN/ViT** (ConvNeXt-T or EfficientNet-B0 with the existing LP-FT recipe) answers "ResNet-18 is old". Based on the ResNet-18 run, expect roughly 15–45 min per 5-fold run on a Colab T4 (estimate). The research and earlier rounds predict it will not beat frozen DINOv2.
- **kNN and MLP heads on the cached embeddings** cost CPU seconds. Adding them closes a "did you try a non-linear head?" question even if expected to be within about ±0.005 (`reports/Next experiment after temporal null.md`).

### Gaps
- Whether the weather-fusion stacker's temperature-only arm was scored as a standalone baseline was not checked. Only the image vs image+temperature difference is reported in `docs/results_summary.md`.
- Visit-day agreement between the qualifier and the field-note label has never been computed, so the strength of the qualifier baseline is unknown.

## 4. Which missing baselines matter most, and a minimal fair comparison

### Takeaway
In priority order:
1. **RIce-Net**: (a) off-the-shelf weights, with per-camera polygons drawn blind, on the held-out photos; (b) ResNet-50 retrained on the dev folds.
2. **Zero-shot SigLIP**, using the already-frozen protocol.
3. **USGS daily qualifier copied to the visit day.**
4. **Colour/whiteness heuristic** on the water region.
5. **One modern fine-tuned CNN** (ConvNeXt-T or EfficientNet-B0, LP-FT).
6. **Day-of-year + latitude + AFDD/thaw logistic** (weather-only).

kNN/MLP heads are a cheap seventh. Segmentation methods (ETH, IceHrNet, IceMaskNet, Pei) go in related work, not the results table. Everything except items 1b and 5 runs on CPU in hours.

### Cited Findings
- An Environmental Modelling & Software reviewer is expected to want RIce-Net run on the same test because its code is public. CCAI reviewers expect "explicit positioning against RIce-Net". — `reports/New methods for river ice classifier.md` (venue section; inference by the earlier report, not a stated journal rule)
- The locked test has been viewed at least three times, and the smallest detectable difference there is about 0.04 BA. — `reports/New methods for river ice classifier.md`; `docs/results_summary.md` (ceiling and power table)

### Inferences

#### Baseline inventory

| # | Baseline / prior method | What it is | Link | In project? (file) | Effort to add |
|---|---|---|---|---|---|
| 1 | Majority class | Predict "open" | — | Yes, dev 0.50 (`notebook.md` l.58) | Done |
| 2 | Month / day-of-year | Season-only logistic | — | Month yes (`results/baselines_dev.csv`; test 0.768); DOY+latitude no | CPU minutes |
| 3 | Temperature-only (FDD) | Freezing-degree-day threshold | [CRREL TN04-3](https://webarchive.library.unt.edu/eot2008/20090109023326/http://www.crrel.usace.army.mil/techpub/CRREL_Reports/reports/TN04-3.pdf) | Yes, test 0.626 (`docs/results_summary.md`); richer weather-only (thaw days, latitude) no (`notebook.md` "idea for later") | CPU minutes; weather already downloaded |
| 4 | USGS daily ice qualifier copied | Qualifier on visit day → ice/open | [USGS status codes](https://help.waterdata.usgs.gov/codes-and-parameters/instantaneous-and-daily-value-status-codes) | No (used only as HMM reference: `docs/depth_protocol.md`) | CPU; qualifiers partly downloaded for test gages; dev gages approved in `docs/methods_plan.md` |
| 5 | Colour/brightness heuristic | Mean whiteness / low saturation in a fixed water band; threshold fixed on dev | [WEBSNOW](https://isprs-annals.copernicus.org/articles/V-2-2020/695/2020/isprs-annals-V-2-2020-695-2020.pdf) | No | CPU an hour; no masks needed if a fixed lower-centre band is used |
| 6 | Zero-shot SigLIP/CLIP | Text-prompt classification, no labels | [Zhai 2023](https://arxiv.org/abs/2303.15343); [CLIP](https://arxiv.org/abs/2103.00020) | Protocol frozen, not run (`docs/depth_protocol.md` F; `docs/depth_results.md` l.185) | One Colab T4 session (text and image embeddings) |
| 7 | Frozen-backbone linear probes | DINOv2 S/B/L, SigLIP, ResNet-18 | [DINOv2](https://github.com/facebookresearch/dinov2) | Yes (`notebook.md` stage 1; `docs/results_summary.md`) | Done |
| 8 | kNN / MLP heads | Non-linear heads on cached embeddings | — | No (`docs/improvement_protocol.md` l.39–40); attention head ACAN yes (`results/methods_acan_dev*.csv`) | CPU seconds |
| 9 | Fine-tuned CNN | ResNet-18 LP-FT | [Kumar 2022](https://arxiv.org/abs/2202.10054) | Yes (`docs/results_summary.md`) | Done |
| 10 | Modern fine-tuned CNN/ViT | ConvNeXt-T / EfficientNet-B0 (LP-FT); optional full DINOv2 fine-tune | [ConvNeXt](https://arxiv.org/abs/2201.03545); [EfficientNet](https://arxiv.org/abs/1905.11946) | No | Colab T4, about 0.5–1 h per model (estimate) |
| 11 | Ensembles, TTA, temporal, weather fusion | — | — | Yes (`notebook.md`; `docs/results_summary.md`) | Done |
| 12 | RIce-Net off-the-shelf | Released ResNet-50 classifier (+ segmentation) | [GitHub](https://github.com/stevensismart/RIce-Net); [HydroShare](https://www.hydroshare.org/resource/ff4e9c4e87ef4d7d923efe77f5ed2b83/) | No (`docs/plan.md` "stretch") | 1.6 GB download; CPU inference minutes; 40–60 blind polygons by hand; pickle-loading caveats |
| 13 | RIce-Net architecture retrained | ResNet-50 fine-tuned on dev folds with RIce-Net preprocessing | same | No (closest: LP-FT ResNet-18) | Colab T4, about 1 h (estimate) |
| 14 | Lake/river-ice segmentation (ETH DeepLab, IceHrNet, IceMaskNet, Pei 2023) | Pixel segmentation, single or few sites | [ETH code](https://github.com/prs-eth/deeplab-lakeice-webcams); [IceHrNet](https://github.com/PL23K/IceHrNet) | No | Not comparable without pixel labels; related work only. ETH code has no licence file |
| 15 | Satellite reference (RLIE, VIIRS, Landsat/S2/S1) | External ice-state reference | [RLIE FAQ](https://land.copernicus.eu/en/faq/products/water-bodies/is-there-a-limitation-on-the-size-of-lakes-and-rivers-for-detection-of-ice-in-the-high-resolution-ice-products-generation) | No | Not usable daily at US gages; optional descriptive spot-check on wide rivers only |

#### Minimal fair comparison
- **Same photos, same splits.** Same image set and the same 5 locked site-grouped dev folds (plus the 2 repeat seeds) for anything trained. Thresholds or hyperparameters are tuned only inside dev training folds.
- **Label-free baselines** (RIce-Net off-the-shelf, zero-shot SigLIP, qualifier copy, and the colour heuristic if its threshold is fixed on dev) can be scored on dev and on the held-out sets with no fitting on held-out data.
- **Metrics.** The same metric set (BA, AUROC, ice recall, specificity), paired gage-cluster bootstrap (2,000) differences vs v1, Holm across the baselines added. AUROC needs a continuous score: RIce-Net softmax, zero-shot cosine difference, heuristic whiteness. The qualifier is binary, so report BA only.
- **Pre-registration and labelling.** Freeze the list and the rules in a short protocol amendment *before* scoring, as the project has done each round. Label the locked-test numbers "previously viewed". The clean test of the baselines is the 2026-27 winter if they are added by amendment before 31 May 2027 (`docs/methods_plan.md`).
- **Fairness to RIce-Net.**
  - Run it on original full frames, not the project crops.
  - Draw polygons blind to labels, ideally by Connor (the AI-compliance hold in `reports/New methods for river ice classifier.md` applies).
  - Report masked and unmasked results.
  - Report both off-the-shelf and retrained versions, so a loss can be attributed to transfer rather than architecture.
  - State that RIce-Net was built for per-station deployment with a hand-drawn polygon, so off-the-shelf use on unseen gages tests transfer, not RIce-Net's design.
- **Expected outcome (prediction, not a result).**
  - Zero-shot SigLIP and the colour heuristic land between month-only and the probes.
  - RIce-Net off-the-shelf drops on unseen gages, consistent with ETH's cross-camera IoU loss.
  - Retrained ResNet-50 lands near LP-FT ResNet-18.
  - The qualifier agrees closely with the labels because of shared provenance.
  - None of these changes the paper's claim, but their absence is the most likely reviewer objection.

### Gaps
- No venue's written reviewer rules were found that name specific required baselines. The ranking above is a judgement from the project's own earlier venue research and standard practice.
- Compute times for ConvNeXt/EfficientNet/ResNet-50 runs are estimates scaled from the ResNet-18 LP-FT timing, not measured.
- Whether NIMS archives keep the full-resolution 1920×1080 originals that RIce-Net's polygon assumes, for all project cameras, was not checked.
