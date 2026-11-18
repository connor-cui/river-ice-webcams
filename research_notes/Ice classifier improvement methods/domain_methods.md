# Domain-specific methods that improved river-ice and lake-ice classification from fixed cameras

Scope note: notes collected 2026-11-17. Many key papers (RIce-Net, Kalke & Loewen 2018, IceMaskNet, the 2022 and 2024 Cold Regions Science and Technology camera papers) sit behind ScienceDirect, which blocked fetching, so their full-text numbers could not be checked. Numbers below are taken from abstracts, open versions (arXiv, ISPRS open access, theses) or project pages. Where only a summary was available, that is stated.

## Multi-frame / temporal aggregation (several frames near label time, daily aggregation, previous days)

### Takeaway
The only published, quantified gains from temporal aggregation in fixed-camera ice work come from the ETH Zurich lake-ice line: a per-day median of per-image ice fractions, and then a 3-day median, gave about +3% (Prabha et al. 2020), and daily-median aggregation turned about 95% pixel accuracy into 98–100% correct daily ice-on/off calls (Xiao et al. 2018). No fixed-camera river-ice paper found reports a sequence model (LSTM/transformer over frames) or a persistence prior with a measured gain.

### Cited Findings
- Xiao et al. 2018 (ETH, St. Moritz, 2 fixed webcams, 1 image/hour, winter 2016–17): per image they summed the pixels of each class, took the **median coverage per class for each day**, then thresholded at 50% water. Cam0 got ">98% correct" daily ice-on/off calls (2 wrong days, both with coverage near 50%). Cam1 got all days correct. Only the 25% test split of images was used for this, and the authors note an operational system would have "4× higher" temporal density, "further increasing robustness". — [Xiao et al. 2018, ISPRS Annals IV-2](https://isprs-annals.copernicus.org/articles/IV-2/311/2018/isprs-annals-IV-2-311-2018.pdf)
- In the same paper, per-pixel segmentation accuracy was 95.3% (Cam0) and 95.7% (Cam1). The ice class was hardest (recall 88.3% / 86.4%, precision 90.3% / 83.5%). Splits were a **random 75/25 split of images from the same camera and winter**, so they are optimistic (near-duplicate hourly frames on both sides). — [Xiao et al. 2018](https://isprs-annals.copernicus.org/articles/IV-2/311/2018/isprs-annals-IV-2-311-2018.pdf)
- Xiao et al. state that "in a number of failure cases even human operators have difficulties, unless they use the temporal context". They name exploiting "spatial and temporal redundancy" as future work, mainly for transition periods with partial ice, since "stable lake states … are already classified with very high accuracy". — [Xiao et al. 2018](https://isprs-annals.copernicus.org/articles/IV-2/311/2018/isprs-annals-IV-2-311-2018.pdf)
- Prabha et al. 2020 (Photi-LakeIce): frozen area is aggregated per day with a median, then smoothed with a **3-day median**, which "improves the model predictions by almost 3%". (The baseline metric for this 3% was not clear in the extracted text.) — [Prabha et al. 2020, arXiv 2002.07875](https://ar5iv.labs.arxiv.org/html/2002.07875)
- Prabha et al. derive ice-on/ice-off dates from the smoothed daily series. St. Moritz ice-on was 14 Dec 2016 and 6 Dec 2017. Lake Sihl had four ice-on and four ice-off events per winter, so a strong persistence prior would be wrong at sites with repeated freeze/thaw. — [Prabha et al. 2020](https://ar5iv.labs.arxiv.org/html/2002.07875)
- The GCOS accuracy requirement for ice-on/off dates is ±2 days (reported in a search summary of Swiss lake-ice work; not checked in the primary GCOS document). — [summary of arXiv 2008.00512 / related Swiss lake reports](https://arxiv.org/pdf/2008.00512)
- RIce-Net (USGS/Stevens) produces a "near real-time ice flag" from per-image ice fraction. None of the abstract, the GitHub README, HydroShare or the USGS page describes any temporal smoothing or multi-frame step. — [Stevens abstract page](https://researchwith.stevens.edu/en/publications/rice-net-integrating-ground-based-cameras-and-machine-learning-fo/); [GitHub stevensismart/RIce-Net](https://github.com/stevensismart/RIce-Net)

### Inferences
- In these lake studies the gain from temporal aggregation is concentrated in removing isolated wrong frames. Residual errors after aggregation are on days with about 50% (partial) cover, which is also where label noise sits. For the NIMS project this suggests: average the DINOv2 logistic-regression probabilities (or embeddings) over k frames within ±1–3 h of the field-visit time, and expect gains mostly on frames hit by glare, fog or lens snow, not on genuinely partial-ice visits.
- A median (not a mean) is what both ETH papers used. A median of per-frame probabilities is a cheap first experiment, robust to a single bad frame.
- Because labels are one per field visit, a "previous-day" feature (yesterday's mean predicted probability from the same camera) is a legitimate input only if it is computed from images, not labels. No published fixed-camera study measured this, so it would be a novel experiment.

### Gaps
- No fixed-camera river-ice study was found that reports a sequence model (LSTM, temporal transformer, HMM) over webcam frames with a quantified gain over single frames.
- The baseline metric for Prabha et al.'s "almost 3%" (IoU vs accuracy of daily frozen fraction) could not be confirmed from the extracted text.
- RIce-Net's full text (ScienceDirect) was not accessible, so whether it smooths flags in time is unknown.

## Region of interest: water-only masking/cropping, patch-level, segmentation-then-aggregate vs whole-image

### Takeaway
Every ETH lake-ice system localises the water first (a lake mask, from a separate segmentation net or a manual background mask) and classifies only water pixels, then aggregates pixel fractions to an image or day label. RIce-Net does the same for rivers (classifier, then segmentation of the river surface, then ice fraction to a flag). None of these papers report a head-to-head "masked vs whole-image" ablation, so the size of the ROI gain is unmeasured. The documented failure mode is that snow on banks or on the ice looks like snow-covered ice, which is why the ETH work adds an explicit "snow" class and trains the lake detector on summer images.

### Cited Findings
- Prabha et al. 2020 use a two-stage pipeline: (1) a DeepLab v3+ two-class lake detector localises the lake, and (2) ice segmentation (water/ice/snow/clutter) runs only on lake pixels. The lake detector is trained on **summer images only "to avoid snow on the lake and surroundings"**. Lake-detection mIoU is ≥0.90 on all four lakes (Sils 0.93, St. Moritz 0.92, Sihl 0.93, Silvaplana 0.90–0.95). — [Prabha et al. 2020](https://ar5iv.labs.arxiv.org/html/2002.07875)
- Prabha et al. same-camera ice segmentation mIoU (random 75/25 split within a camera-winter, so optimistic): St. Moritz Cam0 0.96 / 0.93, Cam1 0.92 / 0.89, Sihl 0.74 / 0.79 (for 2016-17 / 2017-18). This was +19 and +7 points over Tom et al. 2019 on the St. Moritz cams. The "Deep-U-Lab" variant was said to give more accurate segment boundaries. — [Prabha et al. 2020](https://ar5iv.labs.arxiv.org/html/2002.07875)
- Xiao et al. 2018 tile each image into **224×224 patches with 50% overlap**, classify patches with a fine-tuned CNN, assemble the predictions, and apply "a background mask … so that" only the lake is evaluated. Failure cases show "blocky artifacts" from tiled processing, and errors concentrate in the upper (distant) part of the image "due to the loss of high-frequency texture". — [Xiao et al. 2018](https://isprs-annals.copernicus.org/articles/IV-2/311/2018/isprs-annals-IV-2-311-2018.pdf)
- Class design for snow: Xiao et al. note a separate snow class "is necessary to cover the case where snow covers the" ice. The 4-class scheme water/ice/snow/clutter is used across the ETH work. Snow was the easiest class (recall 91–95%) and ice the hardest. — [Xiao et al. 2018](https://isprs-annals.copernicus.org/articles/IV-2/311/2018/isprs-annals-IV-2-311-2018.pdf)
- RIce-Net is a binary classifier that "identif[ies] ice-affected images that are segmented to calculate the fraction of ice coverage, which is used to automatically generate a near real-time ice flag". It segments "ice presence over river surface". — [Stevens abstract](https://researchwith.stevens.edu/en/publications/rice-net-integrating-ground-based-cameras-and-machine-learning-fo/); [HydroShare dataset](https://www.hydroshare.org/resource/ff4e9c4e87ef4d7d923efe77f5ed2b83/)
- Ansari (U. Ottawa, PhD 2023) built IceMaskNet, a Mask R-CNN detection-plus-segmentation model. On oblique shore-based imagery it reported **90% detection accuracy and 86% segmentation accuracy** (from a search summary of the thesis; not verified in full text). It used cheap trail cameras on the Dauphin River, Manitoba. — [Ansari PhD thesis, uOttawa](https://ruor.uottawa.ca/items/0837fa4d-c436-43cc-a470-7ad8a342fa69/full)
- Earlier Ansari et al. 2017 (CRST, Lower Nelson River, Manitoba): a shore-based time-lapse image analysis algorithm with five subroutines quantified ice-cover area, border-ice progression and ablation, and breakup (classical image processing, not deep learning). — [Ansari et al. 2017 record](https://aminer.org/pub/5c7569a2f56def97982b9f10/automated-monitoring-of-river-ice-processes-using-shore-based-imagery)
- A 2022 CRST paper, "Deep learning based river surface ice quantification using a distant and oblique-viewed public camera", uses a hybrid pipeline: **classification, then rectification, then segmentation, then extraction of river-ice properties** (title and pipeline from a search snippet; full text blocked). — [ScienceDirect S0165232X22002555](https://www.sciencedirect.com/science/article/abs/pii/S0165232X22002555)
- A 2024 CRST paper, "River Ice Detection and Classification using Oblique Shore-based Photography", describes a detection, segmentation, classification and quantification algorithm for oblique imagery (summary only; full text not retrieved). — [ScienceDirect S0165232X24001848](https://www.sciencedirect.com/science/article/abs/pii/S0165232X24001848)
- Kalke & Loewen 2018 (CRST, U. Alberta): site-specific SVMs on bridge-mounted game-camera and UAV images of the North Saskatchewan and Peace rivers produced binary ice/water maps, which gave surface-ice-concentration time series through freeze-up. A follow-up paper puts the SVM water/ice accuracy at **about 80%**. — [Kalke MSc thesis](https://era.library.ualberta.ca/files/cvq27zn688/Kalke_Hayden_E_201709_MSc.pdf); [Singh, Kalke, Loewen, Ray 2019, arXiv 1901.04412](https://ar5iv.arxiv.org/html/1901.04412)
- Singh et al. 2019 applied several deep CNN segmentation methods to surface ice concentration (two ice types) from river images and noted that labelled training data was very limited. — [Singh et al. 2019](https://ar5iv.arxiv.org/html/1901.04412)

### Inferences
- For the NIMS project, the closest published analogue is the ETH "detect water, then classify within water, then aggregate" design. The project already has SegFormer water masks, so masking or cropping DINOv2 inputs (or pooling DINOv2 patch tokens only inside the mask) is a direct test of that design. The ETH choice of a summer-trained water detector hints at a risk for the project: a mask predicted on a snowy winter frame may be poor. Using one fixed mask per camera (which the project has) avoids that, provided the camera does not move.
- Patch-token pooling inside the mask is the DINOv2-native version of Xiao's patch classification, and it avoids the "blocky artifact" issue because it does not need per-patch labels.
- Since the snow-on-banks confusion appears in the lake work as snow vs ice, whole-image features probably partly encode "winter scene" rather than "ice on water". Masking should help most on visits with snow-covered banks but open water. This is the subgroup to check in the project's error analysis.

### Gaps
- No paper found reports a direct ablation of whole-image vs water-masked classification on the same data, so the size of the ROI gain cannot be quoted.
- RIce-Net's segmentation architecture, ice-fraction threshold and per-stage accuracy are not in any accessible source.

## Weather/physics fusion (air temperature, freezing degree days) with image models

### Takeaway
No fixed-camera ice study was found that fuses air temperature or freezing degree days (FDD) into the image classifier and reports a gain. Temperature appears only as post-hoc validation or correlation in the lake-ice work, and as an input in non-image ice-forecast models.

### Cited Findings
- Xiao et al. note that lake ice "closely follow[s] the temporally integrated air temperature", which motivates FDD as a physical prior, but they do not use temperature in the model. — [Xiao et al. 2018](https://isprs-annals.copernicus.org/articles/IV-2/311/2018/isprs-annals-IV-2-311-2018.pdf)
- The Swiss "Integrated monitoring of ice in selected Swiss lakes" final report combines webcam and satellite ice estimates and relates ice trends to climate data (temperature, sunshine, precipitation, wind) at nearby stations. Per the search summary, it reports no fused image-plus-temperature classifier accuracy. — [arXiv 2008.00512](https://arxiv.org/pdf/2008.00512)
- A 20-year Swiss mountain-lake analysis found that mean winter air temperature correlates negatively with freeze duration and break-up and positively with freeze-up timing (correlation, not fusion). — [arXiv 2103.12434](https://arxiv.org/pdf/2103.12434v4.pdf)
- LIF-DL (EGUsphere preprint 2025-5576) forecasts lake ice cover with spatio-temporal transformers driven by atmospheric forcing, with ice-timing errors of about 4–6 days for large, deep Canadian lakes. It uses no camera images (from a search summary). — [EGUsphere 2025-5576](https://egusphere.copernicus.org/preprints/2026/egusphere-2025-5576/egusphere-2025-5576.pdf)
- A CNN-LSTM ice-jam prediction model over 150 rivers using hydro-meteorological time series reported F1 of 0.82 (validation) and 0.92 (test). It is not image-based, but it shows that temperature-driven sequence features carry ice signal (from a search summary). — [CNN-LSTM ice-jam record](https://opact.sdu.edu.tr/vufind/SummonRecord/FETCH-LOGICAL-c477t-6749975c44b8c4ad410e0e2bd450cae5648330a6bbfc7f76b549a1c3a839d25f3)

### Inferences
- Adding FDD (and recent mean temperature) as extra features next to DINOv2 embeddings, or as a late-fusion logistic on [image logit, FDD], is untested in the fixed-camera literature. It is a novel contribution, but a positive result must be checked for whether it just encodes "season" (temperature alone may predict much of the label). A temperature-only baseline under the same site-grouped CV is needed to interpret any gain.
- Repeated freeze/thaw at some sites (as at Lake Sihl) means cumulative-season FDD can mislead. A short-window FDD (for example, the last 7–14 days) is closer to the physics of re-freezing.

### Gaps
- No quantitative report found of image plus temperature fusion for river or lake ice from ground cameras.
- No river-ice camera study was found that uses USGS gage temperature or stage data as a model input.

## Specific systems: accuracy, data size, splits, held-out sites, what improved results

### Takeaway
RIce-Net is the only published system on USGS NIMS cameras. Its accessible abstracts give no numeric accuracy (one project page says 94%), it trains on one or a few stations, and it tests on the next year plus one unseen station. The ETH lake-ice work is the best-documented benchmark and shows how much accuracy drops when the camera or winter is held out: about 0.87–0.96 mIoU on the same camera falls to about 0.64–0.77 across cameras and 0.50–0.87 across winters.

### Cited Findings
**RIce-Net (USGS + Stevens Institute of Technology, 2025)**
- Ayyad, Temimi, Abdelkader, Henein, Engel, Lotspeich, Eggleston (2025), *Environmental Modelling & Software* 190, 106454, doi:10.1016/j.envsoft.2025.106454. — [USGS Pubs Warehouse record](https://pubs.usgs.gov/publication/70265885); [Stevens abstract](https://researchwith.stevens.edu/en/publications/rice-net-integrating-ground-based-cameras-and-machine-learning-fo/)
- Data and split: "trained using images collected in 2023 from selected NIMS stations and tested on images collected in 2024". Transferability was tested at "another station" not used in training. The HydroShare dataset (1.6 GB, CC BY 4.0) names only the **Milwaukee River near Cedarburg, WI** as the training station. **Site hold-out is limited to one extra station.** — [Stevens abstract](https://researchwith.stevens.edu/en/publications/rice-net-integrating-ground-based-cameras-and-machine-learning-fo/); [HydroShare](https://www.hydroshare.org/resource/ff4e9c4e87ef4d7d923efe77f5ed2b83/)
- Accuracy: the abstract only says flags are "well-aligned with those reported by USGS". Frank Engel's (USGS) project page states **94% accuracy** with no conditions given. Treat this as unverified and probably not site-held-out. — [Frank Engel project page](https://frank-engel.github.io/projects/river-ice/)
- Operations: a 2026 CIROH forum poster says RIce-Net's flags "align well with those reported by USGS at stations not seen during training" and that it has run reliably for one full water year at two stations. No numbers are given. — [CIROH 2026 Water Observing Technology Forum](https://ciroh.ua.edu/water-observing-technology-forum/2026-water-observing-technology-forum-speakers/)
- Code: [github.com/stevensismart/RIce-Net](https://github.com/stevensismart/RIce-Net) (a search result also listed github.com/m-ayyad/RIce-Net). The README gives no architecture or metrics. — [GitHub](https://github.com/stevensismart/RIce-Net)
- The project page labels outputs provisional and possibly affected by environmental variability. — [USGS publication page](https://www.usgs.gov/publications/rice-net-integrating-ground-based-cameras-and-machine-learning-automated-river-ice)

**ETH Zurich lake-ice webcams**
- Xiao et al. 2018: St. Moritz, 2 cameras, hourly, winter 2016–17. Fine-tuned FCN patch classifier. 95.3% / 95.7% pixel accuracy on a random within-camera split, and 98–100% correct daily ice-on/off. **No camera hold-out.** — [ISPRS Annals 2018](https://isprs-annals.copernicus.org/articles/IV-2/311/2018/isprs-annals-IV-2-311-2018.pdf)
- Prabha et al. 2020 (Photi-LakeIce): 3 cameras (Cam0, Cam1 at St. Moritz with different zoom; Cam2 at Sihl, rotating with 4 views), 2 winters. Images per camera-winter: 820 / 1180 / 500 (2016-17) and 474 / 443 / 600 (2017-18). 150 crowd-sourced images. DeepLab v3+ based. — [Prabha et al. 2020](https://ar5iv.labs.arxiv.org/html/2002.07875); [GitHub prs-eth/photi-lakeice-dataset](https://awesome.ecosyste.ms/projects/github.com%2Fprs-eth%2Fphoti-lakeice-dataset)
- Prabha et al. cross-camera mIoU: Cam0→Cam1 0.74 / 0.64, Cam1→Cam0 0.77 / 0.67 (up from 0.39 / 0.37 in Tom et al. 2019). Cross-winter: 0.67–0.87 at St. Moritz, but **0.50–0.51 at Sihl ("largely fails")**. Crowd-sourced images: mIoU 0.60, with ice IoU only 0.32. — [Prabha et al. 2020](https://ar5iv.labs.arxiv.org/html/2002.07875)
- Tom et al. 2020 (*Remote Sensing*, "Ice Monitoring in Swiss Lakes from Optical Satellites and Webcams using Machine Learning"): webcams average about 87% mIoU, with about 71% across cameras and about 69% across winters. Satellite (MODIS/VIIRS) gets >93% mIoU, >78% across lakes and >80% across winters. — [arXiv 2010.14300](https://arxiv.org/abs/2010.14300v1)
- What improved results: a modern segmentation backbone (DeepLab v3+) gave +19 and +7 mIoU points same-camera and roughly doubled cross-camera mIoU over the FCN of Tom et al. 2019. Other gains came from lake-first masking and daily or 3-day median smoothing (+~3%). — [Prabha et al. 2020](https://ar5iv.labs.arxiv.org/html/2002.07875)

**Canadian river-ice camera studies**
- Kalke & Loewen 2018 (Alberta; site-specific SVMs; game cameras and UAV): about 80% ice/water accuracy, cited in a follow-up. Models were **site-specific, with no cross-site testing**. — [Singh et al. 2019](https://ar5iv.arxiv.org/html/1901.04412); [Kalke thesis](https://era.library.ualberta.ca/files/cvq27zn688/Kalke_Hayden_E_201709_MSc.pdf)
- Ansari et al. (Manitoba: Nelson and Dauphin rivers, shore and trail cameras): IceMaskNet Mask R-CNN, with 90% detection and 86% segmentation accuracy on oblique shore imagery (thesis summary). — [uOttawa thesis](https://ruor.uottawa.ca/items/0837fa4d-c436-43cc-a470-7ad8a342fa69/full)

**USACE/CRREL**
- Vuyovich, Daly, Gagnon, Weyrick, Zaitsoff 2009 (*J. Cold Regions Eng.* 23(1)): two bridge webcams at Oil City, PA, over three winters (2000–03), with manual classification into stationary ice cover, frazil, brash, and open leads. There was no automatic classifier. Early evidence that webcams capture freeze-up processes. — [ASCE record](https://ascelibrary.com/doi/10.1061/%28ASCE%290887-381X%282009%2923%3A1%281%29); [Structurae](https://structurae.info/fr/litterature/article-de-revue/monitoring-river-ice-conditions-using-web-based-cameras)

**Other 2023–2026 fixed-camera / ice papers**
- IceHrNet (arXiv 2310.00310, 2023): a fixed camera over a full river-ice melt season (IPC_RI_SEG dataset), with an HRNet+ASPP texture-sensitive segmenter. Zero-shot via style transfer from a blood-cell dataset gave mIoU 25% (unstylised), 65% (conventional stylisation) and **87% (their strategy)**. Single camera, so no site hold-out. — [arXiv 2310.00310](https://arxiv.org/abs/2310.00310)
- A 2026 CRST paper applies YOLOv8 to Sentinel-2 true-colour plus NIR for 9 river-ice classes (1748 labelled 4×4 km tiles, Peace and Athabasca rivers). NIR improved border-ice and open-lead separability. Satellite, not camera. — [ScienceDirect S0165232X26003125](https://www.sciencedirect.com/science/article/pii/S0165232X26003125)
- A Duke project: 7 field cameras photographing a stream channel daily since 2018, with training data and a classifier for indices such as percent snow cover. No accuracy found. — [Duke IID project](https://iid.duke.edu/project/river-ice-timing-and-duration-warming-climate-field-camera-image-classification/)

### Inferences
- The project's setup (about 300 sites, site-grouped CV, BA 0.90 with a frozen DINOv2 and a linear head) is a much stricter evaluation than any river-ice camera paper found: RIce-Net held out one station, and the Alberta and Manitoba models were site-specific. The ETH cross-camera numbers (about 0.64–0.77 mIoU, from only 2 lakes) are the only published held-out-camera figures, and they show large drops. The project's 0.90 under site hold-out is not directly comparable but is plausibly competitive.
- The ETH evidence that cross-winter transfer can collapse at a poor-quality camera (Sihl: 0.50) suggests checking per-site performance spread and camera image quality in the project, not only pooled balanced accuracy.

### Gaps
- RIce-Net's numeric metrics, architectures, image counts and station list (beyond Milwaukee River at Cedarburg) could not be retrieved (ScienceDirect and USGS pages returned 403).
- **No published work found applying CLIP, DINOv2 or other foundation models (zero-shot or linear probe) to river- or lake-ice camera images.** Searches for this returned nothing relevant, so the project's frozen-DINOv2 approach appears novel in this niche (absence of evidence, not proof).
- No NOAA river-ice camera classifier was found.
- Full numbers for the 2022 and 2024 CRST oblique-camera papers are missing.

## Handling hard cases: partial / shore ice, night, fog, snow on lens, glare

### Takeaway
Published systems mostly sidestep hard cases by manually removing fog, heavy-snowfall, rain and low-light images before training and evaluation, so their accuracies exclude them. The USGS/Stevens group built a separate classify-then-dehaze front end for NIMS images. Partial ice near 50% cover is the dominant residual error after aggregation, and black ice (clear thin ice) is confused with water.

### Cited Findings
- Xiao et al. 2018 "manually removed images affected by heavy snow fall, fog and bad illumination conditions (early morning, late evening)", citing automatic filters (Fedorov et al. 2016) as out of scope. — [Xiao et al. 2018](https://isprs-annals.copernicus.org/articles/IV-2/311/2018/isprs-annals-IV-2-311-2018.pdf)
- Prabha et al. 2020 also discarded thick fog, heavy rain and extreme illumination during cleaning. The model handled cloud and mountain shadows on the lake. A lake-detection failure occurred on a foggy image "difficult to judge even for humans". Night was not discussed. — [Prabha et al. 2020](https://ar5iv.labs.arxiv.org/html/2002.07875)
- Black ice in 2017-18 caused "increased confusion between ice and water". Smudged snow on ice has no well-defined label, and thin-structure "bulk annotations" add label noise. — [Prabha et al. 2020](https://ar5iv.labs.arxiv.org/html/2002.07875)
- Partial ice: both daily misclassifications in Xiao et al. were days with ice coverage near 50%, and the authors flag transition periods as the main open problem. — [Xiao et al. 2018](https://isprs-annals.copernicus.org/articles/IV-2/311/2018/isprs-annals-IV-2-311-2018.pdf)
- Distance and low resolution: errors concentrate in the upper (far) part of the image, and the Sihl camera (low resolution, compression artifacts, small lake area) performed worst. — [Xiao et al. 2018](https://isprs-annals.copernicus.org/articles/IV-2/311/2018/isprs-annals-IV-2-311-2018.pdf); [Prabha et al. 2020](https://ar5iv.labs.arxiv.org/html/2002.07875)
- Stevens/USGS image restoration for NIMS/HIVIS: a two-stage method classifies images as haze-free, hazy or corrupted, then dehazes only the hazy ones with CycleGAN-Turbo (unpaired). The dataset has 6,405 haze-free, 105 hazy and 77 corrupted images. Restoration reached about 20 dB PSNR and 0.95 SSIM. They note Alaska cameras "frequently" degrade from haze, and the framework also targets raindrops and snow. The search summary dates publication to March 2026. Restoration metrics are image-quality metrics, not downstream ice-accuracy gains. — [Stevens: diffusion-leveraged GAN dehazing](https://researchwith.stevens.edu/en/publications/diffusion-leveraged-gan-dehazing-driven-by-classification-a-two-s/); [CIROH abstract](https://ciroh.ua.edu/abstracts/a-framework-for-restoring-and-processing-degraded-images-from-usgs-hydrologic-imagery-visualization-and-information-system/); [HydroShare haze dataset](https://www.hydroshare.org/resource/2aca7bf88a944b86af4cd4c4b01bed71/)
- The CIROH 2026 poster places this haze-removal and weather-recognition framework as the second component of the NIMS pipeline, alongside RIce-Net. — [CIROH 2026 forum](https://ciroh.ua.edu/water-observing-technology-forum/2026-water-observing-technology-forum-speakers/)

### Inferences
- Because the literature filters out bad-weather frames, the multi-frame idea doubles as a hard-case handler for the project: pick or weight the clearest frames near the visit time (by a simple quality score, or by DINOv2-embedding distance from the camera's typical clear-day embedding) instead of trusting the single labelled frame. This matches the ETH practice of dropping degraded images, applied automatically.
- The ETH evidence that errors cluster at partial cover implies part of the remaining 10% balanced-accuracy gap may be label ambiguity (shore ice or partial ice labelled "ice cover"), which no image method will fix. Reporting accuracy separately on unambiguous visits would show this.
- Dehazing as a pre-step has been published only with image-quality metrics. Its effect on ice classification accuracy is untested.

### Gaps
- No study found that reports ice-classification accuracy at night or with IR/night-mode camera frames.
- No quantified study of snow or ice on the lens, or sun glare, for ice classification.
- Shore/border ice as a distinct class with accuracy numbers exists only in the aerial and oblique work (IceMaskNet classes include border ice; numbers not retrieved), not in fixed-webcam binary classification.
