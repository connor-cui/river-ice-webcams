# Ice detection from fixed ground cameras: problem framing, methodology choices and reported accuracy

Scope note: about 27 search/fetch calls. Several primary full texts were blocked (USGS Pubs Warehouse 403, MDPI 403, U. Alberta repository 403), so a few numbers come from abstracts, project pages or search summaries. Each such case is flagged. All accuracy numbers come with their evaluation setup, because the same model can score 0.96 or 0.35 depending on the split.

## 1. Published camera-based river and lake ice studies: what they predicted, inputs, accuracy, cross-site evaluation

### Takeaway
Only one published study (RIce-Net, 2025) works on USGS NIMS cameras, and it was trained on a single station (2023) and tested on 2024. Every other ground-camera study uses 1 to 3 cameras. The consistent pattern is high same-camera accuracy (mIoU ~0.9 to 0.97) that falls sharply across cameras, winters or lakes (~0.35 to 0.77). The student's ~0.94 balanced accuracy on 39 never-seen gages is a much harder and broader test than most published ice-camera evaluations.

### Cited Findings
**RIce-Net (USGS NIMS cameras; Stevens Institute + USGS)**
- Ayyad, Temimi, Abdelkader, Henein, Engel, Lotspeich and Eggleston, 2025, DOI 10.1016/j.envsoft.2025.106454 (Environmental Modelling & Software; one project page names a different journal, but the DOI prefix is envsoft). Two stages: a binary classifier flags ice-affected images, then those images are segmented to compute the fraction of ice coverage, and that fraction produces a near-real-time ice flag. — [USGS publication page](https://www.usgs.gov/publications/rice-net-integrating-ground-based-cameras-and-machine-learning-automated-river-ice); [Stevens record](https://researchwith.stevens.edu/en/publications/rice-net-integrating-ground-based-cameras-and-machine-learning-fo/)
- Trained on images from "selected NIMS stations" from 2023, tested on 2024 images. The public README and dataset name one training station, the Milwaukee River near Cedarburg, WI. The README gives no backbone, no metrics, no rule for turning ice fraction into a flag, and no temporal processing. — [GitHub stevensismart/RIce-Net](https://github.com/stevensismart/RIce-Net); [HydroShare dataset](https://hydroshare.org/resource/ff4e9c4e87ef4d7d923efe77f5ed2b83/)
- The abstract says RIce-Net ice flags are "well-aligned" with those reported by USGS. A USGS co-author's project page claims "94% accuracy" but does not give the evaluation setup. I could not confirm 94% in the paper (full text blocked). — [Frank Engel project page](https://frank-engel.github.io/projects/river-ice/)
- Motivation: USGS qualifies ice-affected water-level and streamflow data only at a later date, not in real time. — [USGS publication page](https://www.usgs.gov/publications/rice-net-integrating-ground-based-cameras-and-machine-learning-automated-river-ice)

**Swiss lake ice from webcams (ETH Zurich / TU Munich: Xiao, Tom, Prabha et al.)**
- Xiao et al. 2018 (ISPRS Annals): framed as pixel-wise semantic segmentation with encoder-decoder CNNs. Per-pixel accuracy exceeded 95% on two test sequences, and ice-on/off dates accumulated from per-pixel results were "100% correct" on the test data. Only one lake was used, and later papers say it generalized poorly, especially across cameras. — [ISPRS Annals IV-2/311/2018](https://isprs-annals.copernicus.org/articles/IV-2/311/2018/); [Tom et al. 2020, arXiv 2010.14300](https://ar5iv.labs.arxiv.org/html/2010.14300)
- Tom et al. 2020 (Remote Sensing) and Prabha et al. 2020 (arXiv 2002.07875): two-step pipeline. (1) Lake detection, segmenting lake vs. background and trained on summer images so snow-covered banks do not confuse it. (2) Lake pixels are classified as water / ice / snow / clutter. The model is Deep-U-Lab (DeepLab v3+ with an Xception65 encoder plus U-Net-style skips), pretrained on PASCAL VOC with all layers fine-tuned. — [Prabha et al.](https://ar5iv.labs.arxiv.org/html/2002.07875); [Tom et al.](https://ar5iv.labs.arxiv.org/html/2010.14300)
- Photi-LakeIce dataset: 3 cameras (2 at St. Moritz, 1 rotating camera at Sihl) over winters 2016-17 and 2017-18, with 443 to 1,180 images per camera-winter. — [Tom et al.](https://ar5iv.labs.arxiv.org/html/2010.14300)
- mIoU by evaluation setup:
  - Same camera, random 75/25 split: 0.96 / 0.93 (Cam0), 0.92 / 0.89 (Cam1), 0.74 / 0.79 (Sihl)
  - Cross-camera: 0.64 to 0.77, about 0.71 on average
  - Cross-winter: 0.67 to 0.87 at St. Moritz and 0.50 to 0.51 at Sihl, about 0.69 on average
  - Cross-lake: 0.35 (St. Moritz to Sihl) and 0.60 (the reverse)
  — [Prabha et al.](https://ar5iv.labs.arxiv.org/html/2002.07875); [Tom et al.](https://ar5iv.labs.arxiv.org/html/2010.14300)
- Crowd-sourced photos (150 images, unknown viewpoints): mIoU 0.60 overall, with ice IoU only 0.32. — [Prabha et al.](https://ar5iv.labs.arxiv.org/html/2002.07875)
- Lake (region-of-interest) detection, leave-one-camera-out: mIoU 0.90 to 0.95. Foreground lake IoU was lower (~0.6, up to 0.80) because the lake is a small part of the frame. — [Prabha et al.](https://ar5iv.labs.arxiv.org/html/2002.07875); [Tom et al.](https://ar5iv.labs.arxiv.org/html/2010.14300)
- A MeteoSwiss final report on the project notes that current webcams have "rather poor image quality". — [MeteoSwiss Lake Ice final report (PDF)](https://www.meteoswiss.admin.ch/dam/jcr:9f2403b4-b75d-43ac-9c42-610463496555/Final-report-Lake-Ice-Project-sustainable-reliable-long-time-series.pdf)

**Fixed-camera river ice segmentation (China)**
- IceHrNet / IPC_RI_SEG (Yang et al., Hohai University, arXiv 2310.00310): one fixed riverbank network camera, 113 images from 43 video clips. Stages covered are freezing, melting, drifting, melt end and night. Classes are water / background / ice / anchor ice, run as 3-class and 2-class versions. Supervised fixed-camera mIoU was 0.92 to 0.98 for all nine architectures tested (IceHrNet 0.978 3-class, 0.969 2-class). With no ice training labels, style transfer from an unrelated source domain reached ~0.85 mIoU, against ~0.25 with no adaptation. The test came from the same single camera. — [arXiv 2310.00310](https://ar5iv.labs.arxiv.org/html/2310.00310)
- NWPU_YRCC / NWPU_YRCC2 (Xiuwei Zhang, Yanning Zhang et al., Northwestern Polytechnical University) are UAV datasets, not fixed cameras. NWPU_YRCC2 has 1,525 labelled images from the Yellow River (ICENETv2). NWPU_YRCC_GFICE is a GF-2 satellite dataset with 6 fine-grained ice classes across freeze-thaw cycles. — [ICENETv2 (NWPU)](https://pure.nwpu.edu.cn/en/publications/icenetv2-a-fine-grained-river-ice-semantic-segmentation-network-b/); [GF-2 dataset (NWPU)](https://pure.nwpu.edu.cn/en/publications/river-ice-fine-grained-segmentation-a-gf-2-satellite-image-datase/)

**Canada (Loewen group, Alberta; Ansari, Ottawa)**
- Pei, She and Loewen 2023, Cold Regions Science and Technology 206:103736: a rooftop public camera, distant and oblique, over five freeze-up seasons. A hybrid deep-learning plus image-processing algorithm computes surface ice concentration and ice pan sizes, so the framing is regression of a fraction, not binary classification. Accuracy numbers were not retrievable (full text blocked). — [U. Alberta thesis record](https://era.library.ualberta.ca/items/1facec79-c8bd-4c0d-98da-6e8beeb70e36/download/623192ff-6676-40ec-8f58-233f422ddee5); [OUCI record](https://ouci.dntb.gov.ua/works/4Y10N064)
- Earlier work in the same line: Kalke & Loewen 2017 (SVM on river ice images) and Singh, Kalke, Loewen & Ray 2019 (deep segmentation computing surface concentration of two ice types). — [arXiv 1901.04412](https://ar5iv.arxiv.org/html/1901.04412)
- Ansari (Ottawa) used shore-mounted time-lapse cameras on the Lower Nelson River, Manitoba, over 3 winters at 2 sites, with classical image processing. His deep model IceMaskNet (2021) works on aerial/drone images with 6 classes (broken ice, frazil slush, ice cover, open water, border ice, frazil pan): 95% detection accuracy and 91% classification accuracy. It is not a fixed-camera model. — [Ansari thesis (uOttawa)](https://ruor.uottawa.ca/bitstreams/3833f7de-2f3c-4263-9c2b-85e14b80403a/download); [IAHR paper](https://www.iahr.org/library/info?pid=18422); [X-MOL record of IceMaskNet, CRST](https://www.x-mol.com/paper/1401310883684532224)

**Close analogues**
- PhenoCam snow/no-snow (Kosmala, Hufkens & Richardson 2018, PLOS ONE): 133 cameras, 172,927 midday images, crowd labels. Places365-VGG frozen fc7 features plus a linear SVM scored 97.0% on a random split and 91.6% on a by-site split (sites unseen in training). The overall range was 92 to 98% depending on split and subset. Sensitivity was 90.5% and specificity 94% to ~100%. — [PLOS ONE 10.1371/journal.pone.0209649](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0209649)
- USGS Flow Photo Explorer / Streamflow Rank Estimation (Goodling et al. 2025, HESS 29:6445): 11 cameras at 8 USGS gages taking photos every ~15 min. A fine-tuned ResNet-18 is trained with a ranking loss on human pairwise comparisons, with one model per site, daytime only. Kendall's tau median was 0.75 on held-out images within the training period and 0.59 after it. Performance plateaued at ~1,000 annotation pairs. — [HESS 29:6445](https://hess.copernicus.org/articles/29/6445/2025/); [USGS SRE software](https://www.usgs.gov/software/streamflow-rank-estimation-sre-model)

### Inferences
- The student's setup (hundreds of cameras, site-grouped CV, 39 held-out gages) is broader than any published ice-camera evaluation found. Published ice-camera numbers above ~0.95 are almost all same-camera or random splits. The closest like-for-like comparison is Kosmala's unseen-site snow result (91.6%, frozen CNN features + linear classifier), which sits in the same range as the student's 0.90 to 0.94.
- RIce-Net is the direct prior work on NIMS. Its framing is classify first, then segment for ice fraction, then flag. That makes ice fraction the operational output, and the binary decision comes from a threshold on it.

### Gaps
- RIce-Net's backbone, per-station metrics, number of stations, and how the 94% was computed could not be verified (USGS and Elsevier full text blocked; README silent). The HydroShare dataset could be inspected directly.
- I did not find the "Zhang et al. ALCD" dataset under that name. NWPU river-ice datasets are UAV or satellite. No later RIce-Net follow-up paper by Ayyad/Temimi surfaced in search.
- Pei et al. 2023 accuracy numbers were not retrieved.

## 2. Framing choices: single image vs time series, per-camera reference/normalization, ROI segmentation, multi-class/ordinal, ice fraction

### Takeaway
The published ice-camera work almost always classifies frames independently, then aggregates them into daily time series with simple medians. Temporal smoothing gave modest gains (~3% for webcams; <0.01 mIoU for satellites). Water/ROI segmentation before classification is standard in the lake-ice work and was trained on snow-free summer images, which addresses exactly the "snowy banks" confusion. Multi-class and ice-fraction framings are common, but none of them was shown to beat binary on a binary metric.

### Cited Findings
- **Temporal aggregation (webcams):** Tom et al. took the daily frozen fraction as the median over each day's images, then optionally applied a 3-day median, which improved results by "almost 3%". Ice-on/off dates were then read from the daily series. — [Prabha et al.](https://ar5iv.labs.arxiv.org/html/2002.07875); [Tom et al.](https://ar5iv.labs.arxiv.org/html/2010.14300)
- **Temporal smoothing (satellites, same project):** Gaussian smoothing helped very little, often <0.01 mIoU. — [Tom et al.](https://ar5iv.labs.arxiv.org/html/2010.14300)
- **No sequence models found:** I found no fixed-camera ice paper using RNN, LSTM or temporal transformers. Kosmala et al. used no temporal context (one midday image per day) and proposed snow persistence across days, neighbouring images, recurrent networks, environmental covariates (temperature, elevation, day of year) and human review of low-confidence cases as future work. — [Kosmala et al. 2018](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0209649)
- A crop-phenology camera study (Taylor & Browning 2022, Remote Sensing) used a hidden Markov model over daily image classifications to handle temporal correlation, with snow as one class. This comes from a search summary only; I did not read the full text. — [Remote Sensing 14:286 (PDF)](https://mdpi-res.com/d_attachment/remotesensing/remotesensing-14-00286/article_deploy/remotesensing-14-00286.pdf)
- **Frame-level outliers:** In the USGS Flow Photo work, glare, vegetation, lens fog, twilight and haze caused sudden sub-daily outliers. The authors plan automated outlier detection. Night (IR, grayscale) images were excluded, and whether to use a day+night model or a separate night model was left open. — [Goodling et al. 2025](https://hess.copernicus.org/articles/29/6445/2025/)
- **ROI / water segmentation first:** The lake-ice pipeline segments the lake first, using summer images to avoid snow-covered surroundings, then classifies only lake pixels. The authors say automatic lake detection matters most when water levels vary or viewpoints are unknown. — [Prabha et al.](https://ar5iv.labs.arxiv.org/html/2002.07875)
- **Per-camera models vs. general models:** Flow Photo Explorer trains one model per site. Swiss lake same-camera mIoU was 0.89 to 0.96, against ~0.71 cross-camera. — [Goodling et al. 2025](https://hess.copernicus.org/articles/29/6445/2025/); [Tom et al.](https://ar5iv.labs.arxiv.org/html/2010.14300)
- **Site-specific confusers:** In PhenoCam, white objects (vehicles, buildings, equipment) were misread as snow by CNNs trained without that site. Lake and river ice itself was a source of false "snow". — [Kosmala et al. 2018](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0209649)
- **Multi-class framings in use:**
  - water/ice/snow/clutter (Swiss lakes): mixed states, such as water with some ice or partly snow-covered ice, are the hardest. — [Prabha et al.](https://ar5iv.labs.arxiv.org/html/2002.07875)
  - water/ice/anchor ice/background (IPC_RI_SEG). — [arXiv 2310.00310](https://ar5iv.labs.arxiv.org/html/2310.00310)
  - six ice types, aerial (IceMaskNet). — [X-MOL](https://www.x-mol.com/paper/1401310883684532224)
  - six fine-grained freeze-thaw classes, satellite (NWPU GF-2). — [NWPU](https://pure.nwpu.edu.cn/en/publications/river-ice-fine-grained-segmentation-a-gf-2-satellite-image-datase/)
- **Ice fraction / concentration as the target:** RIce-Net (fraction of river covered, which drives the flag) and Pei et al. 2023 (surface ice concentration and pan size). — [USGS](https://www.usgs.gov/publications/rice-net-integrating-ground-based-cameras-and-machine-learning-automated-river-ice); [U. Alberta](https://era.library.ualberta.ca/items/1facec79-c8bd-4c0d-98da-6e8beeb70e36/download/623192ff-6676-40ec-8f58-233f422ddee5)
- **Relative/ranking framing:** The USGS SRE model avoids absolute labels altogether. Humans judge pairs ("which image shows more flow"), and annotator accuracy was 92.2% on average, near 100% when flows differed ~3x and ~50% when they were nearly equal. — [Goodling et al. 2025](https://hess.copernicus.org/articles/29/6445/2025/)

### Inferences
- The student's water-masked test (0.87 to 0.90) vs. background-only test (0.73 to 0.79) fits the literature's choice to segment water first. The background still carries real signal (season, snow), and in the snowy-bank error mode it can pull predictions the wrong way. A summer or open-water reference mask per camera (the Swiss approach) is cheap because NIMS cameras are fixed. Polygons can be hand-drawn once per camera, or a water mask can be derived from a summer frame.
- Because cameras shoot every 15 to 60 min, the Swiss-style "median over the day's frames" is directly transferable and costs almost nothing on a laptop. Expect a gain of a few points, mainly on single bad frames (fog, glare), consistent with the ~3% reported. The label is tied to one field-visit time, so neighbouring frames within hours should share the label. That gives a natural test-time aggregation and also a check on label/photo time alignment.
- "Change from the camera's own open-water reference image" was not found in any ice paper. It is a plausible extension of the per-camera ROI idea, untested in the literature.
- Shore ice and anchor ice are common published classes. Including them as separate classes or as an ordinal scale could reduce "ice vs open" confusion at boundary cases, but no published head-to-head was found.

### Gaps
- No study compared single-frame vs. multi-frame classification for river ice on equal terms, beyond the ~3% smoothing figure.
- No study tested per-camera feature normalization (e.g., subtracting each camera's mean embedding) for ice; this is untested in the literature found.
- No ordinal ice-stage classification study was found for cameras.

## 3. Combining images with physics/weather (air temperature, degree days, discharge, water temperature)

### Takeaway
Image + weather fusion for camera ice detection is essentially unstudied. The few related findings show weather and discharge correlate with ice extent but weakly or indirectly, and PhenoCam authors list temperature and day-of-year as future inputs. Evidence that fusion helps on top of a ~0.9 image model is absent.

### Cited Findings
- Ansari's Nelson River camera study combined camera-derived ice cover with air temperature and time to study formation and breakup, and observed only a weak relationship between ice cover area and river discharge. — [Bohrium record: "Automated monitoring of river ice processes using shore-based imagery"](https://www.bohrium.com/paper-details/automated-monitoring-of-river-ice-processes-using-shore-based-imagery/813124279221616640-4093); [Ansari thesis](https://ruor.uottawa.ca/bitstreams/3833f7de-2f3c-4263-9c2b-85e14b80403a/download)
- In a satellite (Sentinel-1/2) study of the Yellow River, each 1 degree C drop in mean temperature went with an 8.47% larger river-ice area, a 0.14 m rise in water level and an 18.38 m3/s drop in discharge. This is a correlational, river-specific result. — [IEEE JSTARS 2024 (DOAJ)](https://doaj.org/article/d25554a71a1d42cf9f0a0bec2d4ba69a)
- Kosmala et al. propose temperature, elevation and day of year as inputs for future snow classifiers, but did not test them. — [Kosmala et al. 2018](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0209649)
- The Swiss lake work used satellite and webcam as separate sources, comparing their ice-on/off dates, not fusing them into a single classifier. Webcams gave better dates at St. Moritz, where satellites had only ~4 clean pixels. — [Tom et al.](https://ar5iv.labs.arxiv.org/html/2010.14300)
- Older USGS work shows hydrographers already estimate ice-affected discharge partly with "hydrographic-and-climatic comparison" (a subjective method using weather), and subjective methods varied significantly between hydrographers. — [Melcher & Walker, USGS OFR 90-554](https://pubs.usgs.gov/publication/ofr90554); [Walker 1991](https://pubs.usgs.gov/publication/70016656)

### Inferences
- The student's baselines (month-only 0.77, freezing-degree-day 0.63) are well below the image model, so weather is unlikely to add much as an equal partner. The most plausible use is a prior or tie-breaker on low-confidence frames, for example snowy banks in a warm spell, or fog. Stacked late fusion (image logit + FDD + month in a small logistic regression) is the laptop-cheap test. Any gain must be measured on site-grouped CV, because weather features can leak site and climate identity.
- Discharge and stage are themselves affected by ice (backwater), and USGS ice qualifiers partly come from that analysis. Using them as inputs risks circularity with the labels.

### Gaps
- No published study fuses camera imagery with air temperature or degree days for ice classification and reports the accuracy change. This is a real gap, not a search failure (several phrasings tried).
- Water temperature as an input was not covered by any source found.

## 4. Foundation models: CLIP/SigLIP zero-shot vs DINOv2 probes; fine-tuning vs probing on small data

### Takeaway
No ice-camera paper uses modern foundation models (DINOv2, CLIP, SigLIP). The closest evidence supports the student's current choice. Frozen features plus a linear classifier generalized well across sites for PhenoCam snow (91.6% unseen sites). In a cross-habitat ecology study a DINOv2 linear probe beat fine-tuning while fine-tuned ResNets learned habitat shortcuts. General benchmarks find linear probes beat zero-shot CLIP. Zero-shot VLM use in geoscience is reported as highly prompt-sensitive.

### Cited Findings
- PhenoCam snow used frozen Places365-VGG fc7 features plus a linear SVM, the same recipe in spirit as DINOv2 + logistic regression. It reached 97.0% on random split and 91.6% on unseen sites. Using the CNN's own scene labels zero-shot gave only 83.2%. — [Kosmala et al. 2018](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0209649)
- In the Swiss lake work (segmentation, PASCAL VOC-pretrained DeepLab), fine-tuning only the last layer did not work and all layers had to be fine-tuned. Pretraining was needed for convergence. Training took ~24 h for 820 images on a GTX 1080 Ti. That was 2020-era pretraining for segmentation, not a modern self-supervised backbone. — [Tom et al.](https://ar5iv.labs.arxiv.org/html/2010.14300)
- A cross-habitat marine species study (arXiv 2607.02559) found a DINOv2-Base linear probe was the only Pareto-optimal option (best F1 0.70, ~10^4 fewer trained parameters than LoRA or full fine-tuning). A fine-tuned ResNet-50 relied on habitat-specific shortcuts. This comes from a search summary; I did not read the full text. — [arXiv 2607.02559](https://arxiv.org/pdf/2607.02559)
- A frozen DINOv2-Giant beat a fine-tuned MegaDescriptor-L on a wildlife re-identification benchmark (0.958 vs 0.840 mAP). This is a preprint and a different task. — [Research Square rs-10427175](https://www.researchsquare.com/article/rs-10427175)
- For general CLIP evaluations, linear probing "consistently" scored higher than zero-shot across the tasks evaluated (ViT-B/32, ViT-L/14). This comes from a search summary; the exact paper attribution among the results was not verified. — [arXiv 2406.07320](https://arxiv.org/pdf/2406.07320)
- A traffic-camera weather classifier (EVA-02/CLIP family, fine-tuned) reached 96.6% overall but ~63% at night vs ~97% by day. The best variant, SigLIP-2 with CycleGAN night-to-day translation, reached ~85.9% at night. This is supervised, not zero-shot. — [ClearVision (AITopics/arXiv)](https://aitopics.org/doc/arxivorg:697C1CE1)
- Zero-shot RemoteCLIP for landslides: performance "depends heavily on prompt design", and no quantitative metrics were given. — [EGU26-12073](https://meetingorganizer.copernicus.org/EGU26/EGU26-12073.html)
- Domain adaptation without ice labels (style transfer) reached ~0.85 mIoU on a fixed river camera vs ~0.25 with no adaptation, still below the supervised ~0.97. — [arXiv 2310.00310](https://ar5iv.labs.arxiv.org/html/2310.00310)

### Inferences
- The student's finding that fine-tuned ResNet-18 underperformed frozen DINOv2 fits the cross-habitat shortcut result. With ~2,000 labels across hundreds of sites, fine-tuning tends to learn site identity. Probing is the literature-backed default. Zero-shot CLIP/SigLIP prompts ("a frozen river", "open water with snowy banks") are worth trying only as an extra feature or a sanity check. Expect them to fall below a supervised probe, and expect prompt sensitivity. A SigLIP or CLIP image embedding used as a linear-probe input (not zero-shot) is a fair, Colab-cheap comparison against DINOv2.
- Night is a known collapse point for camera classifiers (97% to 63% in the traffic-camera case). Filtering night frames, or modelling them separately, is consistent with the literature.

### Gaps
- No study compared CLIP/SigLIP zero-shot, CLIP probe and DINOv2 probe on snow, ice or water camera imagery.
- No study tested parameter-efficient fine-tuning (LoRA) of DINOv2 on ice imagery.

## 5. Realistic ceiling and what limits it (labels, geometry, night/fog, snow-on-ice vs snowy banks)

### Takeaway
Across analogues, the limits are the same and mostly not model capacity: (a) label ambiguity in mixed states, (b) site/camera domain shift, (c) bad frames (fog, night, glare, lens water) and (d) white non-ice surfaces such as snowy banks, which look like snow-covered ice. Unseen-site accuracy for the closest analogue (snow, 133 cameras) was ~92%. Human label quality bounds everything: experts agreed 99% on clear cases but were far from unanimous on patchy cases.

### Cited Findings
- **Human label ceiling (snow):** Crowd consensus matched expert labels 99.1% of the time overall. Small or patchy snow and distant snow were where most CNN errors fell, and 43% of those images lacked unanimous human labels (vs 6% overall). — [Kosmala et al. 2018](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0209649)
- **False positives in the snow analogue:** lake/river ice, glare from wet pavement or metal, fog and mist, and precipitation on the lens. 6.2% of images were unusable (weather, water/ice on lens, camera malfunction). — [Kosmala et al. 2018](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0209649)
- **Lake ice failure causes:** poor lighting, haze and black ice (ice and water look alike), and fog (which breaks lake detection). Low resolution, compression, acute viewing angles and a small lake-to-frame ratio (Sihl) also hurt. "Smudged snow on ice" has no clear correct label, and rough clutter annotations inflated the error. The model was robust to cloud and mountain shadows. — [Prabha et al.](https://ar5iv.labs.arxiv.org/html/2002.07875); [Tom et al.](https://ar5iv.labs.arxiv.org/html/2010.14300)
- **Viewing geometry and visibility:** In USGS Flow Photo work, the lowest-performing site had a shallow, meandering channel where the water surface was hard to see. Snow hiding the stream lowered winter performance. Camera stability had no significant link to model performance. — [Goodling et al. 2025](https://hess.copernicus.org/articles/29/6445/2025/)
- **Domain shift:** cross-camera mIoU ~0.71 and cross-lake 0.35 to 0.60 vs same-camera 0.89 to 0.96. — [Tom et al.](https://ar5iv.labs.arxiv.org/html/2010.14300)
- **Label source quality (USGS ice records):** Ice-affected streamflow estimates involve substantial subjective judgment. In an Iowa comparison, subjective methods differed significantly among hydrographers at 2 of 3 sites. In Maine, process (estimation) variance during backwater periods was "considerably greater" than measurement variance. These sources are old (1983 to 1991) and about discharge estimates, not the field-observed ice condition itself. — [Walker 1991, USGS](https://pubs.usgs.gov/publication/70016656); [Melcher & Walker, OFR 90-554](https://pubs.usgs.gov/publication/ofr90554); [Fontaine, Maine](https://www.usgs.gov/publications/uncertainties-records-annual-mean-discharge-maine)
- **Mixed/transitional states are hardest:** water with some ice and partly snow-covered ice (lakes), fragmented ice in ice-water mixtures during melt (rivers). — [Prabha et al.](https://ar5iv.labs.arxiv.org/html/2002.07875); [arXiv 2310.00310](https://ar5iv.labs.arxiv.org/html/2310.00310)

### Inferences
- Several things suggest the student is already near a practical ceiling for single-frame, binary, cross-site classification. The unseen-site ~0.94 matches or exceeds the closest analogue (91.6%). Excluding shore and anchor ice removes some ambiguity but also some of the hardest real cases, and label noise comes from field visits at a hydraulic control that may not sit at the same spot in the camera view. Further gains are more likely from framing changes than from tuning:
  1. Multi-frame aggregation around the label time (cheap).
  2. A per-camera water ROI so snowy banks cannot drive the decision (cheap: one polygon or mask per camera).
  3. Explicit "unusable" handling (fog/night reject class or abstention, as in PhenoCamSnow's "too dark" class).
  4. Weather as a prior only for low-confidence frames.
- The label point (hydraulic control) may be outside or at the edge of the camera's view. Where the visible water and the control differ, some "errors" are label/view mismatch that no image model can fix. An audit of the worst errors for this would size the ceiling. This is an inference; no source measured it for NIMS.
- Laptop/Colab fit: everything in items 1 to 4 runs on cached DINOv2 features plus logistic regression. Segmentation-model training (DeepLab-style, ~24 h per 820 images on a 2017 GPU) and per-site models are poor fits for ~2,000 labels over hundreds of cameras. Frozen-feature probes, small stacked fusion models, temporal medians and hand-drawn ROI masks all fit. Zero-shot CLIP/SigLIP scoring of ~2,000 images is a few minutes on free Colab.

### Gaps
- No published estimate of inter-observer agreement for USGS field "ice at control" observations was found.
- No published river-ice camera study reports accuracy separately for snowy-bank open water, night or fog, so the student's error breakdown cannot be benchmarked directly.
- The PhenoCamSnow package defines a "too dark" class, but its accuracy was not retrieved. — [PyPI phenocam-snow](https://pypi.org/project/phenocam-snow)
