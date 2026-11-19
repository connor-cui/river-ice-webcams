# Per-camera reference, change detection and region-of-interest methods for fixed outdoor webcams (river ice vs open water)

Context for the reader: the project uses frozen DINOv2-B embeddings (CLS + mean patch) and logistic regression on about 1,350 photos from about 180 USGS gage groups (roughly 7 to 8 photos per group). Balanced accuracy on new sites is about 0.93. The remaining errors are false "ice" on clear open water with snowy banks. Temporal averaging of neighbouring days gave no gain. No hand-drawn masks; laptop CPU and free Colab.

Search note: 20 tool calls. Several primary PDFs (Kosmala 2018 PLoS ONE, Context R-CNN CVPR PDF, Ansari 2017 on ResearchGate, PhenoCam DAAC guide) were blocked (403, size limit or certificate error), so some details below come from abstracts, the Google Research blog, or search-result summaries and are marked as such. The lake-ice webcam paper (Prabha et al. 2020) was read in full.

## 1. Which published works use per-camera references, embedding differences, siamese/change detection, or per-site normalisation for fixed cameras, and what gains did they report on what splits?

### Takeaway
Per-camera context clearly helps in camera-trap detection (Context R-CNN, large mAP gains from a per-camera memory bank built from unlabeled frames), and per-camera normalisation helps person re-ID generalise to unseen cameras. But I found no published river-ice, lake-ice or snow-webcam paper that classifies a photo by comparing it to the same camera's reference frame or by subtracting a per-camera embedding. River and lake ice camera work uses per-camera geometry (registration, rectification, a water/lake mask) rather than per-camera appearance references. So a "photo minus camera reference" probe would be a new test in this domain, not a replication.

### Cited Findings
**Camera traps, per-camera memory (Context R-CNN, Beery et al., CVPR 2020)**
- The model "leverages temporal context from the unlabeled frames of a novel camera"; the memory bank is "constructed on a per-camera basis" — [arXiv 1912.03538 abstract](https://arxiv.org/abs/1912.03538v3)
- A frozen feature extractor builds the memory bank from images spanning "up to a month or more"; it works "without additional human data labeling"; attention scores each memory feature's relevance to a proposed object and adds a relevance-weighted sum — [Google Research blog](https://research.google/blog/leveraging-temporal-context-for-object-detection/)
- Snapshot Serengeti: with up to a month of context, +17.9% mAP over a single-frame baseline and +11.2% mAP over S3D (a 3D-conv baseline); gains grow as the context window lengthens from a minute to a month — [arXiv abstract](https://arxiv.org/abs/1912.03538v3)
- Blog figures: 47.5% relative mAP gain on Snapshot Serengeti, 34.3% relative on Caltech Camera Traps, and 44.7% to 55.9% mAP vs S3D (25.1% relative) — [Google Research blog](https://research.google/blog/leveraging-temporal-context-for-object-detection/)
- Code released in the TF Object Detection API — [search summary of CVPR paper / blog](https://openaccess.thecvf.com/content_CVPR_2020/papers/Beery_Context_R-CNN_Long_Term_Temporal_Context_for_Per-Camera_Object_Detection_CVPR_2020_paper.pdf)

**Person re-ID, per-camera normalisation (Camera-based Batch Normalization, Zhuang et al., ECCV 2020)**
- CBN standardises each mini-batch by camera label, pulling images from all cameras into a shared distribution so the gap between any two cameras shrinks. The authors say this helps the model generalise to unseen cameras and makes intra-camera labels enough for competitive performance — [ECVA abstract](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/1493_ECCV_2020_paper.php); [arXiv 2001.08680](https://arxiv.org/abs/2001.08680)
- Evaluated on Market-1501, DukeMTMC-reID, MSMT17 and Market<->Duke transfer; code at github.com/automan000/Camera-based-Person-ReID — [paperswithcode mirror](https://paperswithcode2.com/paper/131201); [code mirror](https://gh.r-mj.com/automan000/Camera-based-Person-ReID)

**Camera traps, test-time adaptation per location (MABN, Wu et al., AAAI 2024)**
- Adapts to an unseen target domain from a few unlabeled images. The authors argue that normalisation statistics re-estimated on a small target batch "can be unstable", so they keep source statistics and adapt only the BN affine parameters — [arXiv 2312.10165](https://arxiv.org/pdf/2312.10165)
- Reported +9.7% and +4.3% Macro F1 over ARM and Meta-DMoE on WILDS-iWildCam (camera locations are domains; train and test cameras are disjoint) — [AAAI page](https://ojs.aaai.org/index.php/AAAI/article/view/29527)
- A third-party summary reports an ablation: 33.27% accuracy when updating BN statistics vs 78.40% when updating only the affine parameters on iWildCam. Not verified against the paper — [liner.com review](https://liner.com/review/testtime-domain-adaptation-by-learning-domainaware-batch-normalization)

**iWildCam / WILDS domain structure**
- Each camera location is a domain; the training split has 243 source locations differing in background, viewpoint, illumination and vegetation; methods "can easily rely on the background information of photos from the same camera setup" — [LADDER, arXiv 2607.26458](https://arxiv.org/pdf/2607.26458); [Subset-shared invariances, arXiv 2606.25665](https://arxiv.org/pdf/2606.25665)
- ARM-CML groups unlabeled target images by camera location and averages a learned context per location; LADDER does a per-location group-gate average. Neither isolates the effect of plain per-location feature averaging — [LADDER](https://arxiv.org/pdf/2607.26458)
- Targeted augmentation (copying backgrounds across locations) raised iWildCam2020-WILDS OOD accuracy from 33.3% to 36.5% — [ICML 2023 targeted augmentations](https://object.cloud.sdsc.edu/v1/AUTH_da4962d3368042ac8337e2dfdd3e7bf3/ml-papers-txt/ICML/2023/outofdomain_robustness_via_targeted_augmentations__e103cc1a.txt)

**Camera traps, background subtraction**
- Standard practice: per-location median background images for frame differencing / motion segmentation (no unseen-site accuracy reported in the excerpts) — [Jena thesis on camera-trap anomaly detection](https://git.inf-cv.uni-jena.de/kleinsteuber/thesis-camera-trap-anomaly-detection/raw/master/chapters/chap04/chap04.tex); [Seattle U snow leopard poster](https://cms.seattleu.edu/media/cejs/files/conferences/conference-2016/Areas-of-Motion-Poster.pdf)
- Background subtraction followed by a CNN kept 99.1% of photos with animals while removing over 50% of empty photos, with test locations kept separate — [PMC7141055](https://pmc.ncbi.nlm.nih.gov/articles/PMC7141055)

**River / lake ice and snow cameras (fixed views)**
- RIce-Net (Ayyad, Temimi et al., Environmental Modelling & Software 190:106454, 2025): USGS NIMS cameras; binary ice classifier then segmentation of ice-affected images to get ice-cover fraction and a near-real-time ice flag; trained on 2023, tested on 2024, and tested for transferability at one station not in training. Only qualitative agreement with USGS ice flags is stated on the abstract page; no reference-image or ROI method described there — [Stevens record](https://researchwith.stevens.edu/en/publications/rice-net-integrating-ground-based-cameras-and-machine-learning-fo/)
- Ansari et al. (2017, shore-based imagery): pipeline of preprocessing, image registration, geo-rectification, target detection and ice-cover calculation, with a DEM superimposed on the pixels of the reference image. Here "reference image" means geometric registration, not appearance comparison — [ResearchGate record](https://www.researchgate.net/publication/317985462_Automated_monitoring_of_river_ice_processes_using_shore-based_imagery)
- Zhang et al. (Water 16(1):58, 2024): fixed-position cameras, deep-learning ice/water pixel classification, calibrated to real-world coordinates; derive ice concentration, area, velocity — [doi 10.3390/w16010058](https://doi.org/10.3390/w16010058)
- Other fixed-camera river-ice papers found but not read in full: oblique shore-based photography classification (Cold Regions Sci. Tech. 2024) — [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0165232X24001848); distant oblique public camera with classification, rectification, segmentation (CRST 2022) — [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0165232X22002555)
- Static-camera snow segmentation work (PermaSense) cites earlier methods where anything "observed in the past is treated as usual" so deviations are flagged — a history-as-reference idea, but not siamese — [ISPRS Annals 2020](https://isprs-annals.copernicus.org/articles/V-2-2020/695/2020/)
- Siamese change detection in snow work exists but on gridded SWE maps, not webcams (Si-Att-UNet) — [preprints.org 202505.1600](https://www.preprints.org/manuscript/202505.1600/v1)

**Lake-ice webcams (Prabha, Tom, ... Schindler, ISPRS Congress 2020; read in full)**
- Cross-camera mIoU about 0.71 and cross-winter about 0.69 — [arXiv 2002.07875](https://arxiv.org/abs/2002.07875)
- Same-camera train/test (random 75/25 split of images) mIoU 0.89 to 0.96 on St. Moritz; cross-camera (train all of Cam0, test Cam1, and vice versa) mIoU 0.64 to 0.77. Per-class cross-camera IoU, winter 2017-18: water 0.59 to 0.62, ice 0.66 to 0.67, snow 0.89 to 0.91. Cross-winter on the low-quality Sihl camera largely fails (ice IoU 0.14 to 0.18) — [arXiv PDF Table 3](https://arxiv.org/pdf/2002.07875)
- Cross-camera 2017-18 results were worse "due to more complex appearance and lighting during that season (e.g., black ice) that cause increased confusion between ice and water" — [arXiv PDF](https://arxiv.org/pdf/2002.07875)
- Only 2 to 3 lakes and 4 camera views: a very small number of "unseen" cameras — [arXiv PDF](https://arxiv.org/pdf/2002.07875)

### Inferences
- The strongest per-camera gains (Context R-CNN) are for detecting a moving object against a static background, where "what is constant in this camera" is exactly the nuisance. River ice is the opposite: the target (the water surface state) is the thing that changes slowly over a season, and the nuisance (snow on banks) also changes with season. A reference frame from autumn differs from a winter frame in both target and nuisance, so a simple difference embedding may encode "winter vs autumn" rather than "ice vs water". This is the main reason to expect a smaller gain than in camera traps.
- The project's residual error (snowy banks plus open water read as ice) is a background/context shortcut. A per-camera reference from a snow-free open-water day would not remove snow from the banks in the query photo. A reference that would help is one with snow on the banks and open water, which needs labels or a strong prior to find.
- The same-camera vs cross-camera gap in the lake-ice paper (about 0.2 mIoU) shows the size of the camera-specific effect in this kind of imagery; the project's 0.93 balanced accuracy on new sites suggests its gap is already modest.

### Gaps
- Could not read the Context R-CNN paper body: whether its Snapshot Serengeti splits are by location (so test cameras are unseen) and whether empty frames were added to the memory bank (I recall the paper discussing this, but did not verify it here).
- No river-ice, lake-ice, PhenoCam or snow-cam paper found that reports an ablation of "photo minus same-camera reference embedding" or per-camera feature centering. This absence is from about 8 targeted searches, so a missed paper is possible.
- RIce-Net's numerical accuracy, number of NIMS stations, and whether it uses an ROI could not be obtained from the abstract page.
- AdaBN (Li et al., 2016, arXiv 1603.04779) and covariate-shift BN adaptation (Schneider et al., NeurIPS 2020) are the classic test-time normalisation references; I did not fetch them in this session, so no numbers are given.

## 2. How do they pick the reference without labels leaking? Risks: icy reference, lighting/season mismatch, camera moves

### Takeaway
The published per-camera methods avoid label leakage by using unlabeled frames from the same camera (Context R-CNN memory bank; MABN's few unlabeled target images; CBN's camera ID only). The one ice paper that uses season to pick a frame (Prabha et al.) does so for the lake mask, choosing summer images to avoid snow. A date-based reference (for example a mid-September or October frame assumed open water) uses no labels but rests on a climatological assumption, and the risks below are real for USGS cameras.

### Cited Findings
- Context R-CNN uses unlabeled frames from the target camera, up to a month or more, with a frozen extractor; no extra labels — [Google Research blog](https://research.google/blog/leveraging-temporal-context-for-object-detection/); [arXiv abstract](https://arxiv.org/abs/1912.03538v3)
- MABN uses a few unlabeled target-domain images at test time and warns that statistics from small target batches are unstable — [arXiv 2312.10165](https://arxiv.org/pdf/2312.10165)
- CBN needs only the camera ID of each image, not labels, to normalise per camera — [ECVA abstract](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/1493_ECCV_2020_paper.php)
- Prabha et al. run the lake detector on summer images "to sidestep the situation where both the lake and the surrounding ground is covered with snow"; lake detection on summer images reached mIoU 0.90 to 0.95 leave-one-camera-out (448 to 2,075 test images per camera). The one failure shown is a foggy image — [arXiv PDF, Sec 3.2 and Table 2](https://arxiv.org/pdf/2002.07875)
- The same paper notes manual lake masks are easy for static webcams but automation is needed "if the lake level varies greatly over the years" — [arXiv PDF](https://arxiv.org/pdf/2002.07875)
- PhenoCam computes mean R, G, B over a user-defined ROI drawn per camera; the v2.0 dataset holds 1,500 ROI definition files for 393 cameras, i.e. several ROI files per camera on average — [PMC6805894 (Seyednasrollah et al. 2019)](https://pmc.ncbi.nlm.nih.gov/articles/PMC6805894); [ORNL DAAC PhenoCam V2](https://daac.ornl.gov/VEGETATION/guides/PhenoCam_V2.html)
- Black ice causes ice/water confusion across cameras, which also means a "clear" reference frame can be hard to verify by eye — [arXiv PDF](https://arxiv.org/pdf/2002.07875)

### Inferences
- Label-free reference rules, in order of leakage safety for this project:
  1. Date rule: the camera's frame nearest a fixed date with no ice expected (for example 1 to 15 September at midday), chosen without looking at labels. Leak-free, but must be fetched for every site including test sites, and should be frozen before any test result is seen.
  2. Model rule: among a camera's autumn frames, take the one the current (fold-trained) classifier scores as least icy. Leak-free if the classifier was trained without that site's fold, but it couples the reference to the model's own errors.
  3. History mean: the mean embedding of all of that camera's unlabeled frames. Leak-free on labels but carries the site's class mix (see section 4).
- Risks specific to USGS gage cameras: (a) the reference itself is wrong (early ice, very low water exposing gravel bars, a flood, fog, night or IR frames); (b) season mismatch, so leaves, sun angle and bank snow differ between reference and query, and the difference vector is dominated by season; (c) camera moves or zoom changes between the reference date and the query (PhenoCam's several ROI files per camera point to this happening in practice); (d) the project's photos may come from different years than the reference, so water level and vegetation differ.
- A cheap check of (c): cosine similarity between reference and query patch-token grids on the bank regions; flag pairs below a threshold, and report results with and without flagged pairs.
- Leakage trap: if the reference is chosen by looking at a site's labeled photos (for example "use one of this site's photos labeled open water"), that is per-site label use and the result would not count as unseen-site accuracy.

### Gaps
- I could not read the PhenoCam DAAC guide (certificate error) to confirm how ROI masks are versioned by date range after field-of-view shifts; the "several ROIs per camera" point is inferred from the 1,500 vs 393 counts.
- No source quantified how often USGS NIMS cameras move or change zoom.

## 3. Automatic water-region masks for frozen-feature probes, and evidence they reduce background shortcuts

### Takeaway
There is good evidence that restricting the classifier to the water region helps in fixed-camera ice work (Prabha et al. localise the lake first, and say clouds can be confused with snow otherwise), and that removing background halves new-location error in camera-trap classification. Mask-pooling DINOv2 patch features is an established, cheap way to get region representations. I found no paper that tests a mask-pooled DINOv2 probe for river ice specifically, so the gain for this project is untested.

### Cited Findings
- "It is obvious that classifying lake ice is a lot easier if restricted to pixels on the lake"; full frames add distractions, "e.g., clouds can be difficult to discriminate from snow" — [Prabha et al., arXiv PDF Sec 3.2](https://arxiv.org/pdf/2002.07875)
- Their lake mask is a separately trained two-class DeepLab v3+ segmenter run on summer images (needs labeled lake masks for training), mIoU 0.90 to 0.95 on held-out cameras — [arXiv PDF Table 2](https://arxiv.org/pdf/2002.07875)
- Camera traps: "as the background is removed, the error in terms of accuracy in new locations is reduced to half"; methods without detection cropping "tend to overfit to the background, resulting in poor performance on new and unseen locations" — [arXiv 2410.12769](https://arxiv.org/html/2410.12769v1)
- Region-Based Representations Revisited (CVPR 2024): generate class-agnostic masks with SAM, average-pool patch features (including DINOv2) inside each mask, then decode with linear classifiers; upsampling features before averaging worked better than alternatives — [arXiv 2402.02352](https://arxiv.org/html/2402.02352v2); [CVF PDF](https://openaccess.thecvf.com/content/CVPR2024/papers/Shlapentokh-Rothman_Region-Based_Representations_Revisited_CVPR_2024_paper.pdf)
- ViTs use "semantically irrelevant background patches as shortcuts to represent global semantics" — [Vision Transformers Need More Than Registers](https://www.alphaxiv.org/abs/2602.22394.md)
- DINOv2's standard linear probe on patch tokens gives coarse segmentation; stronger variants use the last 4 layers and higher resolution — [DINOv2 paper](https://arxiv.org/pdf/2304.07193)
- Annotation-free segmentation pipelines combine CLIP for detection with SAM for masks (FMbSeg); Talk2DINO maps DINOv2 patches to CLIP text space for open-vocabulary segmentation with a background-cleaning step — [arXiv 2403.09307](https://arxiv.org/html/2403.09307v3); [Talk2DINO arXiv 2411.19331](https://arxiv.org/abs/2411.19331v1)
- A PhenoCam student project with MobileNetV2 and standardised ROI filtering reported 71.98% validation accuracy and AUC 0.88 (a weak result, details unclear) — [Lund thesis record](https://lup.lub.lu.se/student-papers/record/9201327)
- Kosmala, Hufkens and Richardson (PLoS ONE 2018) classified snow in PhenoCam images with transfer-learned CNNs at 92% to 98% accuracy depending on image set and training method, with crowdsourced labels at 99.1% agreement with experts; most errors were missed snow. Whether they cropped to an ROI was not confirmed — [search summary of PLoS ONE 2018 / DOAJ](https://doaj.org/article/60b68c88154144e0a8de456a35202651); [EGU 2017 abstract](https://meetingorganizer.copernicus.org/EGU2017/EGU2017-15567.pdf)

### Inferences
- Three label-free ways to get a water region on CPU / free Colab, with frozen DINOv2 already computed:
  1. Text-prompted mask (CLIPSeg, or Grounding-DINO plus SAM, with a prompt like "river") on one autumn frame per camera, then reuse it for all that camera's photos (the Prabha trick of masking on a snow-free frame). One mask per camera is about 180 segmenter runs, feasible on Colab.
  2. Temporal-variance mask: across a camera's frames, water patches change more in texture (ripples, glare, ice on/off) than banks, buildings and sky. With only about 7 photos per site in the project this is noisy; it would need extra unlabeled frames from NIMS.
  3. Patch-level clustering: cluster each camera's DINOv2 patch tokens across its frames and pick the cluster nearest a text- or prototype-defined "water" direction. Cheapest, least reliable.
- Then build a "water-only" feature: mean of DINOv2 patch tokens inside the mask (plus, optionally, a "bank-only" mean). Compare three probes on the same site-grouped folds: current CLS+mean, water-pooled only, and water-pooled concatenated with CLS. If water-pooled alone loses accuracy but cuts snowy-bank false ice, that is direct evidence of the shortcut.
- The mask will fail when the river is fully snow-covered ice (the mask from the autumn frame still holds because the camera is fixed, which is why masking on an autumn frame matters), when water level changes widen or narrow the channel, and when the river fills under 5% of the frame (Prabha et al. note such a case still worked for lake detection).
- DINOv2-B at 224 px gives a 16x16 patch grid, so a narrow river may cover only a few patches; running at higher resolution (for example 448 px, 32x32 grid) improves mask pooling and is still CPU-feasible for about 1,350 images.

### Gaps
- No source tested CLIPSeg or SAM water masks on USGS-style gage camera images; accuracy of text-prompted "river" segmentation on snowy or frozen scenes is unknown.
- No source directly measured whether mask-pooled DINOv2 features reduce background shortcuts in a linear probe; the evidence is from camera-trap cropping and from the lake-ice pipeline design.

## 4. Per-site feature centering (subtract the camera's mean embedding) as domain adaptation: evidence on new-domain generalisation

### Takeaway
Per-domain normalisation helps when each domain has enough unlabeled samples and a similar class mix (CBN for re-ID unseen cameras; test-time BN adaptation generally). The evidence also shows it can hurt with small target batches (MABN's iWildCam argument). With about 7 photos per USGS site and site-level ice fractions that vary a lot, subtracting the site mean is likely to remove part of the ice signal itself. It should only be tried with a mean computed from many unlabeled frames covering a full season, or from a fixed-date reference.

### Cited Findings
- CBN: per-camera standardisation closes the gap between cameras and helps generalisation to unseen cameras in person re-ID — [ECVA abstract](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/1493_ECCV_2020_paper.php); journal version in IEEE TCSVT 32(1):374-387 — [library record](https://vufind-test.katalog.k.utb.cz/SummonRecord/FETCH-LOGICAL-c295t-e1d80e71eb9f3010bf523493857069c3fa573cfd7563aa062d9d79c672babde3)
- Prediction-time BN updates BN statistics during prediction to improve robustness to covariate shift; a running-statistics variant updates them as test data arrives — [EPFL course paper](https://www.epfl.ch/labs/mlo/wp-content/uploads/2022/10/crpmlcourse-paper1306.pdf)
- MABN: target-domain normalisation statistics from a small batch "can be unstable"; they keep source statistics and adapt only the affine parameters, with gains on iWildCam's disjoint camera locations — [arXiv 2312.10165](https://arxiv.org/pdf/2312.10165); a third-party summary gives 33.27% (update BN stats) vs 78.40% (affine only) on iWildCam, unverified — [liner review](https://liner.com/review/testtime-domain-adaptation-by-learning-domainaware-batch-normalization)
- LADDER and ARM-CML use camera-location IDs to group unlabeled target images and build one summary per location on iWildCam; the group-average ablation shows a trade-off between location-averaged accuracy and class-balanced performance — [LADDER arXiv 2607.26458](https://arxiv.org/pdf/2607.26458)

### Inferences
- Key confound for this project: the mean embedding of a site's photos depends on its ice/open-water mix. Subtracting it moves an all-ice site's ice photos towards zero and an all-water site's water photos towards zero, so the probe partly learns "deviation from this site's average" instead of "ice". This is a form of label-prior leakage at test time if the site's photo mix was chosen by the labeling process (for example photos sampled to balance classes).
- Safer variants, from most to least robust:
  1. Centre on a fixed-date reference embedding (section 2 rule 1), not on the site's labeled photos.
  2. Centre on the mean of many unlabeled frames spanning a whole year from NIMS (season-balanced by date, not by label).
  3. Only rescale (per-site standard deviation) or adapt nothing, following MABN's point that small-sample statistics are unstable.
- With about 180 sites and a 0.93 baseline, the 95% CI on a balanced-accuracy difference will be wide (a few points), so any of these needs a pre-registered decision rule and paired, site-grouped comparison against the current probe. A plausible honest outcome is "no detectable gain", similar to the temporal-averaging null.
- Because the errors are "snowy banks plus open water", the variant most targeted at the error is the water mask (section 3), not centering; centering mainly removes constant site appearance (bridge, gauge house, framing), which the model may already handle given 0.93 on new sites.

### Gaps
- No source tested per-site mean subtraction of frozen foundation-model embeddings (DINOv2, CLIP) followed by a linear probe on held-out sites; the closest evidence is BN-based adaptation of trained CNNs.
- No source gives the minimum number of unlabeled frames per camera needed for stable per-camera statistics; MABN's argument is qualitative in what I could read.
