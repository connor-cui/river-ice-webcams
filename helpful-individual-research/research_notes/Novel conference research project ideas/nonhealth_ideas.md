# Novel, feasible non-medical ML project ideas for an independent high-school researcher

Scope: climate/environment, energy/buildings, earth/space science, accessibility, AI robustness. Colab compute, 2–4 months, US-based student. Research done 2026-11-16 with about 16 web searches/fetches. Most findings are from abstracts, search excerpts and one full-page fetch (the Goodling et al. HESS paper). Treat the "limitation" quotes as paraphrases unless marked otherwise.

Note on data-access links: links marked "(access link, not fetched)" are official portals I know from prior knowledge but did not open in this session. Check they still work before relying on them.

## Which climate/earth ML problems have open data and active benchmarks but clear unmet gaps a student can fill?

### Takeaway
The best openings are not new architectures. They are **evaluation gaps** that recent papers name themselves: cross-site or cross-region generalization, behavior on out-of-distribution extremes, metric choice, and whether pretrained "foundation" encoders beat simple supervised baselines. Ten candidates follow, ranked roughly by fit for this student. Candidates 1–3 build directly on the student's current USGS-camera and AFDD work.

### Cited Findings

**Candidate 1 — One model for many stream cameras: cross-site relative-flow and "no-flow" detection at sites the model never saw (strongest fit)**
- Gap: Goodling et al. (USGS, HESS 2025) train a separate Streamflow Rank Estimation (SRE) model per site (pretrained ResNet-18, twin network, 80/20 split) on 11 cameras at 8 sites in western Massachusetts — [EGUsphere/HESS](https://egusphere.copernicus.org/preprints/2025/egusphere-2025-1186/)
- Their numbers: median Kendall's tau 0.75 during the annotation period, dropping to 0.59 (range 0.34–0.74) in the later "test-out" period with unseen conditions. Gains leveled off after about 1,000 annotation pairs — [EGUsphere/HESS](https://egusphere.copernicus.org/preprints/2025/egusphere-2025-1186/)
- Their stated limitations and future work: output is relative, not absolute. The method may miss the size of out-of-distribution flows. Unseen scene changes and IR-flash glare in rain or low light cause outliers. Camera stability was judged only in three qualitative categories. Future work: quantitative frame-tracking for camera shifts, evaluation at ungauged sites, detecting stream intermittency (flow vs. no flow), and converting relative to absolute flow, for which they have "no proposed methodology yet". The paper does not test one model across sites — [EGUsphere/HESS](https://egusphere.copernicus.org/preprints/2025/egusphere-2025-1186/)
- USGS Flow Photo Explorer hosts model predictions at 84 public stations and is the image source — [USGS FPE](https://usgs.gov/apps/ecosheds/fpe)
- Intermittency: Ogle et al. (HESS 2026) used logistic regression to sort images of one ephemeral California stream into no/low/high water, trained on about 537 hand-labeled images. A reviewer flagged single-site training as limiting confidence elsewhere. The authors' blog says it also worked at two extra FPE sites — [HESS 30, 709, 2026](https://hess.copernicus.org/articles/30/709/2026/); [EGU blog](https://blogs.egu.eu/divisions/hs/2026/02/12/can-machine-learning-help-us-monitor-streams/)
- Related camera-gauge work: an EGUsphere 2025 reviewer noted that generalization to an unseen location "is not explored". A May 2026 arXiv preprint (Sun, 2605.14645) points out that existing approaches need site-specific images and segmentation models for each station — [HESS 29, 6445 discussion / egusphere-2025-724](https://egusphere.copernicus.org/preprints/2025/egusphere-2025-724/); [arXiv 2605.14645](https://arxiv.org/html/2605.14645)
- Novel angle: train one model on many FPE/NWIS-paired sites and test with **leave-sites-out** splits (the student already has site-grouped folds). Compare frozen foundation-model features (DINOv2/CLIP probes) with a fine-tuned ResNet-18 SRE. Add a calibrated "no-flow / low-flow" classifier with uncertainty, and add camera-shift detection as a QC step. Optional: zero-shot rank-to-percentile mapping using NWIS flow-duration curves from neighbors.
- Data: FPE images ([USGS FPE](https://usgs.gov/apps/ecosheds/fpe)), USGS NWIS discharge via the `dataretrieval` Python package (https://waterdata.usgs.gov/nwis, access link, not fetched).
- Venue: AGU Fall Meeting (Hydrology / Hydroinformatics), Climate Change AI (CCAI) workshops, ISEF Earth & Environmental Sciences (EAEV).

**Candidate 2 — AFDD that transfers to unseen buildings and climates, with calibrated "I don't know"**
- Data: LBNL/NREL/ORNL/Drexel "A labeled dataset for building HVAC systems operating in faulted and fault-free states" (Granderson et al., *Scientific Data* 10:342, 2023). The authors call it the largest known public faulted/fault-free dataset. It covers common commercial HVAC types, several climates, fault types and severities, and uses simulation, lab and field data — [OSTI](https://www.osti.gov/pages/biblio/1975982-labeled-dataset-building-hvac-systems-operating-faulted-fault-free-states); [DOAJ](https://doaj.org/article/d8cbee367b4d4e7389baf74179a3848b)
- Gap: Dowling & Zhang show transfer only between architecturally similar buildings and call it a proof of concept. A 2024 *Building and Environment* paper says most AFDD uses supervised learning that "does not generalize well beyond the training data" and proposes a self-supervised transformer — [arXiv 2002.01060](https://arxiv.org/pdf/2002.01060); [Polimi repository](https://re.public.polimi.it/retrieve/2ca0e0e0-c918-4e75-92a6-c9ad21a8b465/1-s2.0-S0360132324004104-main_.pdf)
- Novel angle: a sim-to-field and climate-held-out benchmark on the LBNL data (train on simulated RTU/AHU data, test on field and experimental records). Add conformal prediction or open-set rejection so unseen fault types get flagged instead of misclassified. Include a cost-weighted metric (energy wasted per missed fault).
- Venue: ACM BuildSys, ASHRAE student venues, CCAI, ISEF Engineering Technology or EAEV.

**Candidate 3 — Do geospatial foundation models actually help? A probe study on one US problem**
- PANGAEA (2024/2025) finds geospatial foundation models "do not consistently surpass supervised models". UNet wins in the full-label setting, and some GFMs (e.g., CROMA) help only with 10% labels — [arXiv 2412.04204](https://arxiv.org/html/2412.04204v2)
- Novel angle: pick one US task tied to the student's hydrology work, e.g., river-width or surface-water extent near NWIS gages from Sentinel-2. Run frozen-encoder linear probes (Prithvi, SatMAE, CROMA via the pangaea-bench code) against UNet across label budgets and **unseen-region splits**. That makes a careful negative-or-positive result and is cheap on Colab.
- Data: Sentinel-2 / Landsat through Google Earth Engine (https://developers.google.com/earth-engine/datasets, access link, not fetched). The PANGAEA code is public on GitHub — [arXiv 2412.04204](https://arxiv.org/html/2412.04204v2)
- Venue: CCAI, IGARSS student paper, NeurIPS Datasets & Benchmarks (stretch).

**Candidate 4 — Methane super-emitter detection on Sentinel-2 at unseen sites with uncertainty**
- Zhao et al. (ACP 2025) note that zero-shot transfer can struggle when target and source domains differ. They trained on 1,627 images from 6 super-emitters and used domain adaptation — [ACP 25, 4035, 2025](https://acp.copernicus.org/articles/25/4035/2025/acp-25-4035-2025.html)
- A 2023 U-Net study said generalization to new plumes "remained challenging" — [NeurIPS 2023 CCAI](https://nips.cc/virtual/2023/76904). A *Nature Communications* 2024 model used synthetic plumes with geographically separated train/val/test regions — [Nature Comms](https://www.Nature.com/articles/s41467-024-47754-y). AttMetNet (arXiv Dec 2025) adds an NDMI channel and trains on real IMEO plumes. Its generalization claims come from a preprint abstract only — [arXiv 2512.02751](https://arxiv.org/abs/2512.02751v1). A 2026 ISPRS paper does SimCLR pretraining on 456 annotated tiles — [ISPRS Archives 2026](https://isprs-archives.copernicus.org/articles/XLIX-B1-2026/397/2026/)
- Novel angle: a leave-basins-out evaluation (Permian vs. Turkmenistan vs. Algeria) with a calibrated false-alarm rate per scene. False positives are the operational pain point. Moderately crowded, so the contribution should be the evaluation and the uncertainty, not a new U-Net.
- Venue: CCAI, AGU (Atmospheric Sciences / GC), ISEF EAEV.

**Candidate 5 — Hourly surface NO2 from NASA TEMPO plus EPA AQS, tested on held-out cities**
- Aarons et al. (preprint) trained XGBoost on TEMPO NO2, ERA5, road density and impervious surface at 474 EPA stations and got test R² = 0.78 (RMSE 3.33 ppb). The preprint is not yet peer reviewed — [EGUsphere 2026-6352](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-6352/)
- A NASA intern project used random forests and validated against Pandora. TEMPO products were labeled provisional — [NTRS 20250003221](https://ntrs.nasa.gov/citations/20250003221). For TROPOMI, ML had less bias than scaling methods (Griffin et al., AMT 2025) — [AMT 18, 7497, 2025](https://amt.copernicus.org/articles/18/7497/2025/)
- Novel angle: TEMPO is new (hourly, geostationary), so spatial-holdout evaluation (whole metro areas held out) and **environmental-justice gap filling** (neighborhoods with no AQS monitor) are open. Add PurpleAir as a weak extra target. Check whether the random split in existing work inflates R².
- Data: TEMPO L2/L3 via NASA ASDC/Earthdata (https://asdc.larc.nasa.gov/project/TEMPO, access link, not fetched); EPA AQS API (https://aqs.epa.gov/aqsweb/documents/data_api.html, access link, not fetched).
- Venue: AGU (Atmospheric Sciences), HAQAST-adjacent posters, CCAI, ISEF EAEV.

**Candidate 6 — PurpleAir calibration that transfers to unseen sites and smoke events**
- A 2026 AMT paper states that a calibration model learned at one location may not generalize to a new site unless training covers diverse conditions — [AMT 19, 603, 2026](https://amt.copernicus.org/articles/19/603/2026/amt-19-603-2026.pdf). RTI calibrated PurpleAir in Raleigh and Delhi to within about 12% hourly mean absolute bias — [RTI](https://www.rti.org/publication/evaluating-and-calibrating-low-cost-air-quality-sensors-in-contra). A *Sensors* 2025 paper compares 11 ML models — [MDPI Sensors 25(4) 1028](https://www.mdpi.com/1424-8220/25/4/1028/html)
- I found no result that directly measures leave-site-out transfer for PurpleAir. That is a concrete gap (see Gaps).
- Novel angle: collocated PurpleAir–AQS pairs nationwide, leave-region-out testing, wildfire-smoke regime shift, and conformal intervals. The student could also deploy one or two of their own sensors.
- Data: PurpleAir API (https://api.purpleair.com, access link, not fetched; free key needed, which the user must request themselves); EPA AQS.
- Venue: AGU, CCAI, ISEF EAEV.

**Candidate 7 — Bioacoustics: which pretrained embedding works for which task, under site shift**
- Schwinger et al. (2025 review) find no single model wins across BEANS and BirdSet. Bird-trained Perch and ConvNeXt stay competitive on BirdSet under linear probing, and transformers need attentive probing — [arXiv 2508.01277](https://arxiv.org/abs/2508.01277v1). A separate 2025 benchmark ("No Free Lunch...") finds audio-pretrained models fail on some tasks without fine-tuning — [arXiv 2508.10230 summary](https://arxiv.deeppaper.ai/papers/2508.10230v1). NatureLM-audio introduced BEANS-Zero for zero-shot transfer to unseen taxa — [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/36c20807317ae6cb3817acd554da2d32-Paper-Conference.pdf)
- Novel angle: a cheap embedding-probe study (Perch, BirdNET, BEATs) on a non-bird or under-studied US taxon (frogs, bats, insects), with **leave-recorder-site-out** splits and calibrated presence/absence. A concrete conservation use would be a local frog survey.
- Data: Xeno-canto, BirdCLEF Kaggle data (https://www.kaggle.com/competitions/birdclef-2025, access link, not fetched), BirdSet on Hugging Face.
- Caution: BirdCLEF species classification by itself is crowded (Kaggle). The contribution has to be the shift and probe analysis.
- Venue: CCAI, ICLR/NeurIPS Climate or bioacoustics workshops, ISEF EAEV or Animal Sciences.

**Candidate 8 — Seismic phase pickers under geographic shift: when does STA/LTA win?**
- Münchmeyer et al. (JGR 2022, SeisBench) find pickers transfer between regions with mild loss but fail from regional to teleseismic — [arXiv 2110.13671](https://arxiv.org/pdf/2110.13671). Shi et al. (JGR-MLC 2024) tie the limits to training distribution and propose rescaling/filtering without retraining — [Cardiff ORCA PDF](https://orca.cardiff.ac.uk/174100/1/Journal%20of%20Geophysical%20Research%20Machine%20Learning%20and%20Computation%20-%202024%20-%20Shi%20-%20From%20Labquakes%20to%20Megathrusts%20Scaling.pdf). A CTBTO abstract reports that deep pickers did worse than STA/LTA in unseen regions. That is a conference abstract, so treat it as weaker evidence — [CTBTO poster](https://conferences.ctbto.org/event/30/contributions/5936/attachments/3122/6087/P3.5-792_rehem.pdf)
- Novel angle: test SeisBench pretrained pickers on a US network outside their training data (e.g., induced seismicity in Oklahoma/Texas, or a Raspberry Shake citizen network), add uncertainty, and quantify when to fall back to STA/LTA. All of this needs inference only.
- Data: SeisBench (pip), IRIS/EarthScope FDSN via ObsPy (access, not fetched).
- Venue: AGU (Seismology), SSA annual meeting student posters, ISEF EAEV.

**Candidate 9 — Sidewalk accessibility detection in a new city (accessibility)**
- Project Sidewalk has more than 700k crowd labels across 10+ cities. Duan et al. (ASSETS 2022) call cross-city generalization "important but difficult". Liu et al. (ASSETS 2024) benchmark 33 fine-grained conditions over 12 cities with YOLO, DINOv2 and CLIP. RampNet reports 0.92 AP for curb ramps — [Duan ASSETS 2022](https://makeabilitylab.cs.washington.edu/media/publications/Duan_ScalingCrowdAiSidewalkAccessibilityAssessmentsInitialExperimentsExaminingLabelQualityAndCrossCityTrainingOnPerformance_ASSETS222022.pdf); [Liu ASSETS 2024](https://makeabilitylab.cs.washington.edu/media/publications/Liu_TowardsFineGrainedSidewalkAccessibilityAssessmentWithDeepLearningInitialBenchmarksAndAnOpenDataset_ASSETS2024.pdf); [arXiv 2206.13677](https://arxiv.org/pdf/2206.13677)
- Gap: the sources do not give how well one-city models do in very different cities. The student's hometown could serve as a new test city, with a small labeled set and a city-council-facing map.
- Caveat: Google Street View imagery has terms-of-use limits. Mapillary is a more open alternative.
- Venue: ACM ASSETS (posters accept students), ISEF Systems Software or Behavioral, CHI late-breaking work.

**Candidate 10 — AI robustness: are evaluations of AI weather models on extremes trustworthy? (AI safety/robustness)**
- Zhang & Engelke (*Science Advances*) find all AI models had larger errors than HRES on record-breaking events from 2018 to 2020. arXiv 2508.15724 reports a similar result. Miyawaki et al. (EGU25) found comparable skill on the 2021 PNW heatwave. A NeurIPS 2026 paper argues rankings depend heavily on metric choice and that gaps come mostly from miscalibration — [EGU25-4576](https://meetingorganizer.copernicus.org/EGU25/EGU25-4576.html); [emergentmind 2508.15724](https://www.emergentmind.com/papers/2508.15724); [NeurIPS 2026](https://neurips.cc/virtual/2026/loc/sydney/178188). The GraphCast paper says its MSE objective expresses uncertainty by blurring — [arXiv 2212.12794](https://arxiv.org/pdf/2212.12794)
- Novel angle: no model training. Download public WeatherBench2 forecasts and run a "metric sensitivity audit" for US heat or precipitation extremes at station level (GHCN). This is honest AI-evaluation work. Risk: the space is getting attention quickly, as the 2026 NeurIPS paper shows.
- Venue: CCAI, AMS student conference, ISEF EAEV or Systems Software.

**Lower-priority candidate — Wildfire next-day spread: metric choice and out-of-region tests**
- WildfireSpreadBench (arXiv 2609.22191) shows model selection flips depending on ranking vs. thresholded metrics, says results apply to this benchmark only and not to other years or regions, and recommends widening evaluation rather than inputs. WSTS+ (WACV 2026) expands years and geography — [arXiv 2609.22191](https://arxiv.org/pdf/2609.22191); [WACV 2026](https://wacv.thecvf.com/virtual/2026/poster/685); [NeurIPS 2023 D&B](https://papers.neurips.cc/paper_files/paper/2023/file/ebd545176bdaa9cd5d45954947bd74b7-Paper-Datasets_and_Benchmarks.pdf)
- A leave-ecoregion-out evaluation is still possible but increasingly covered. It rates lower than 1–8.

**Lower-priority candidate — TESS anomaly detection**
- A student paper (NHSJS 2026) already does an RNN-VAE plus outlier ensemble on 3,659 TESS light curves and notes sector-dependent systematics — [NHSJS](https://nhsjs.com/2026/unsupervised-anomaly-detection-in-tess-light-curves-using-an-uncertainty-aware-rnn-vae-and-consensus-ensemble-of-latent-space-outlier-detectors/). CLARA (arXiv 2508.04722) is an independent researcher's unsupervised transit search over 87k+ light curves — [arXiv 2508.04722](https://arxiv.org/html/2508.04722v4). That makes the student-level TESS anomaly space crowded.

### Inferences
- The common recipe that recent limitation sections ask for is **held-out sites or regions, plus calibrated uncertainty, plus a frozen-foundation-model probe compared with a simple supervised baseline**. That recipe is feasible on Colab: mostly inference, small heads, tabular models.
- Best ranking for this student: 1 (camera hydrology, direct extension, explicitly requested by USGS authors), 2 (AFDD transfer), 5 (TEMPO, new sensor, little prior ML), 3 (GFM probe), 6, 8, 7, 4, 9, 10.
- A strong combined story: "Candidate 1 + 3": camera-based relative flow at unseen sites, checked against satellite water extent. It would be a multi-modal ungauged-monitoring paper.

### Gaps
- I did not open full texts for most papers (except Goodling et al.), so the exact limitation wording is paraphrased from abstracts and search excerpts.
- I did not verify current download steps or quotas for TEMPO, PurpleAir, AQS, Xeno-canto, SeisBench or Earth Engine in this session.
- I found no study that directly measures leave-site-out PurpleAir calibration transfer. That could be a true gap or a search miss.
- I did not search ocean ML or drought specifically, for lack of tool budget.

## How can the student's current skills (USGS gage camera + hydrology pairing, building AFDD) extend into a stronger, award-worthy question, and is camera-based streamflow crowded?

### Takeaway
Camera-based streamflow is **active but not crowded**. The main group is USGS/EcoSHEDS (Goodling, Gupta, Letcher), and its own paper lists the exact follow-ups the student could tackle: ungauged-site evaluation, intermittency detection, camera-shift QC, and relative-to-absolute conversion. A single cross-site model with leave-sites-out testing is the clearest gap.

### Cited Findings
- SRE was introduced by Gupta et al. (2022) on six small US streams and performed nearly as well as regression for relative flow. Goodling et al. 2025 extend it to 11 cameras and 8 sites using per-site models — [USGS pub](https://www.usgs.gov/publications/a-low-cost-approach-monitoring-streamflow-dynamics-small-headwater-streams-using); [EGUsphere/HESS](https://egusphere.copernicus.org/preprints/2025/egusphere-2025-1186/)
- Their explicit future work: ungauged-site evaluation, intermittency, frame-tracking for camera shift, and absolute discharge. They do not report cross-site tests — [EGUsphere/HESS](https://egusphere.copernicus.org/preprints/2025/egusphere-2025-1186/)
- Intermittency from camera images has been done with single-site logistic regression (Ogle et al., HESS 2026). A 2025 SFS abstract used cameras on 44 streams to study drying drivers rather than to classify images — [HESS 2026](https://hess.copernicus.org/articles/30/709/2026/); [SFS 2025](https://sfs-2025.p.asnevents.com.au/days/2025-05-20/abstract/118716)
- Earlier CNN stage/discharge work from USGS gage imagery needed site-specific training (Buscombe, 2019 CSDMS webinar) — [CSDMS](https://csdms.colorado.edu/wiki/Presenters-0450)
- Camera-gauge water-level work has a reviewer-flagged gap: unseen locations are not tested — [egusphere-2025-724](https://egusphere.copernicus.org/preprints/2025/egusphere-2025-724/)
- On the hydrology-model side, Caravan-trained LSTMs are the large-sample standard. Known weak spots are extremes and forcing quality, and fine-tuning global models with local data is active work — [arXiv 2506.20831](https://arxiv.org/pdf/2506.20831); [arXiv 2504.12559](https://arxiv.org/html/2504.12559v1); [egusphere-2026-4749](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-4749/egusphere-2026-4749.pdf)
- For AFDD, the LBNL dataset mixes simulation, lab and field data across climates, which naturally supports sim-to-real and climate-holdout splits — [OSTI](https://www.osti.gov/pages/biblio/1975982-labeled-dataset-building-hvac-systems-operating-faulted-fault-free-states)

### Inferences
- Suggested research question: "Can a single image model trained on many gaged USGS camera sites estimate relative flow and detect no-flow conditions at cameras it has never seen, with calibrated uncertainty, and how many local annotations close the gap?" This uses the student's existing pairing pipeline, site-grouped folds and frozen-feature probes, and it answers the USGS authors' stated future work directly.
- Fusion option: add a Caravan/NWIS-based LSTM prior or NWIS neighbor flow percentiles as a second input. This tests whether images add information beyond nearby gages, and is a stronger science claim than images alone.
- AFDD extension: reframe from "classify faults" to "detect faults in a building or climate you never trained on, and abstain when unsure". Unseen-fault-type rejection is the safety-relevant angle.
- Low crowding risk: the field seems to center on one USGS team. A student contribution that cites them and uses their public FPE data would be welcome, but the student should check that the FPE terms allow redistribution of derived labels.

### Gaps
- I did not confirm whether the USGS team has an unpublished or in-review cross-site SRE model. Searching the FPE GitHub or emailing the authors would settle that.
- The arXiv 2605.14645 (Sun, May 2026) preprint's cross-site results were not read in full. Check it before claiming novelty.

## Which ideas are overdone and should be avoided?

### Takeaway
Avoid generic land-cover or scene classification, plain "new U-Net on benchmark X", basic weather or temperature forecasting, single-site PurpleAir calibration, BirdCLEF-style species leaderboards, and TESS anomaly detection. Each has many papers or student projects already, and recent benchmarks show that architecture tweaks rarely matter.

### Cited Findings
- On geospatial benchmarks, plain UNet already beats most foundation models with full labels. That makes "new model, same land-cover benchmark" a weak contribution — [PANGAEA](https://arxiv.org/html/2412.04204v2)
- In wildfire spread, the metric choice changes which model wins, and the authors recommend widening evaluation rather than adding inputs, a sign that model-tweak papers are saturated — [arXiv 2609.22191](https://arxiv.org/pdf/2609.22191)
- PurpleAir ML calibration has many comparison papers, e.g., 11 models in one 2025 *Sensors* paper — [MDPI](https://www.mdpi.com/1424-8220/25/4/1028/html)
- TESS unsupervised anomaly detection already has a 2026 high-school-journal paper and an independent-researcher preprint — [NHSJS](https://nhsjs.com/2026/unsupervised-anomaly-detection-in-tess-light-curves-using-an-uncertainty-aware-rnn-vae-and-consensus-ensemble-of-latent-space-outlier-detectors/); [arXiv 2508.04722](https://arxiv.org/html/2508.04722v4)
- Global AI weather forecasting is dominated by large labs (GraphCast etc.). A student cannot compete on training, only on evaluation — [arXiv 2212.12794](https://arxiv.org/pdf/2212.12794)

### Inferences
- Rule of thumb: if the project is "train model X on public dataset Y and report accuracy", avoid it. If it is "test whether model X works where it was never trained, and quantify when it fails", it is usually still open and matches what judges reward (clear hypothesis, controlled comparison, real-world stakes).
- Methane plume segmentation and bioacoustics species ID are mid-crowded. They are fine only with a shift or uncertainty angle.

### Gaps
- I could not confirm a list of 2025 ISEF Earth & Environmental Sciences Grand Award ML projects. The search found the Society for Science press release but not the category list — [Society for Science 2025 full awards](https://www.societyforscience.org/press-release/regeneron-isef-2025-full-awards/). NOAA lists EAEV special awards — [NOAA](https://www.noaa.gov/office-education/outreach-communication/international-science-and-engineering-fair/special-award-winners). Checking the ISEF Finalist Abstracts database for "machine learning" in EAEV would show how saturated each topic is at ISEF.
