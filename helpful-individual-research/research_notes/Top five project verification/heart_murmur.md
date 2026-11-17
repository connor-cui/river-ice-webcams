# Heart-murmur detection (CirCor -> external test, calibrated, edge-sized): verification notes

Checked 2026-11-16. Target: ISEF 2027 (May), JSHS, ML4H / CinC workshops. Student: US high schooler, Colab.

## 1. Data access

| Dataset | Access | License | Size / format | Labels | Fit as external test |
|---|---|---|---|---|---|
| CirCor DigiScope (PhysioNet 2022), v1.0.3 | Open access, no credentialing | ODC-By 1.0 | 1,568 subjects (0-21 y, mean 6.1 y), 5,272 recordings, 33.5 h, WAV 4 kHz, 4.8-80.4 s; 4 valve sites (AV, PV, TV, MV) + Phc; Brazil 2014-15 screening campaigns | Murmur Present/Absent/Unknown per patient; murmur timing/shape/pitch/grade/location; outcome normal/abnormal; .tsv segmentations | Training set. Only the public training split is released (private validation/test sets not public) |
| PhysioNet/CinC 2016 | Open access | ODC-By 1.0 | ~3,240 recordings (3,126 training), 1,297 subjects, WAV 2 kHz, adults + children, multiple countries/devices | Normal / abnormal only (no murmur label), "unsure" quality | Proxy only: abnormal != murmur. Heterogeneous, good stress test |
| PASCAL 2011 (Set A iPhone app 176; Set B clinical, Recife Brazil, 656) | Public download (istethoscope.peterjbentley.com) | Not clearly stated; verify | 4 kHz, short clips (0.8-24 s) | Normal / murmur / extra sound / artifact (A); normal / murmur / extrasystole (B) | Has an explicit "murmur" class: closest label match. Small, no patient IDs (inferred from filenames) |
| Yaseen 2018 (GitHub) | Public download | License not found; verify before use | 1,000 WAV, 8 kHz, 200 per class, short, clean | Normal, AS, MR, MS, MVP (adult valvular) | Map "any pathology" -> murmur-present. Very clean/curated, so external results look inflated (Kutlu 2026 found near-perfect transfer to the homogeneous target) |
| ZCHSound (Zhejiang Children's Hospital) | Public (zchsound.ncrcch.org.cn) | Verify | 1,259 pediatric (2 d-14 y), 8 kHz; 941 clean + 318 noisy neonatal | Normal / ASD / PDA / PFO / VSD (diagnosis, not murmur) | Best pediatric match; CHD diagnosis as proxy label |
| BMD-HS (BUET, Bangladesh) | GitHub; loader in PyHealth | Verify | Adult multi-disease | AS, AR, MR, MS, normal (multi-label) | Low-resource setting, adult |

Age restrictions: none of the PhysioNet open-access datasets require age checks or credentialing; download requires only agreeing to the license. For ISEF, use of publicly available de-identified data generally does not need IRB review, but confirm with the SRC (human-subjects rules apply only if the student records new people). Do NOT record classmates without IRB.

Key caveat: no second open dataset has CirCor-style murmur Present/Absent labels from a pediatric screening population. Every external test needs a label mapping (abnormal / pathology -> murmur), which must be stated as a limitation. PASCAL (murmur class) and ZCHSound (pediatric CHD) are the most defensible.

Sources: https://physionet.org/content/circor-heart-sound/1.0.3/ ; https://physionet.org/content/challenge-2016/1.0.0/ ; Han et al. CinC 2024 Table 1 (https://www.cl.cam.ac.uk/~cm542/papers/cinc24.pdf)

## 2. Novelty: closest prior work

1. **Kutlu & Colak, J Clin Med 2026;15(20):8058 (published 17 Oct 2026)**, doi:10.3390/jcm15208058, "Cross-Dataset Generalization in Phonocardiogram Murmur Classification". Trains on CirCor only (5-fold patient-disjoint CV), tests 11 approaches on 2 external datasets. Finds internal accuracy is a weak predictor of external performance; transfer depends on target homogeneity (near-perfect on homogeneous target, poor on heterogeneous). Code (MIT): https://zenodo.org/records/22957181 ; repo filenames suggest Yaseen external set, CORAL/DANN/MMD domain adaptation, MambaConformer, ResNet1D, timm CNNs, an uncertainty benchmark and evidential DL. Full text not retrieved (403); calibration (ECE) and edge size not confirmed. THIS IS THE CLOSEST PAPER and removes "train CirCor, test elsewhere" as a novel angle by itself.
2. **Han, Bondareva, Jadczyk, Mascolo, CinC 2024**, "Listening to the Heart: Unifying Open Audio Databases" (https://www.cl.cam.ac.uk/~cm542/papers/cinc24.pdf). HearTech+ on CirCor, PhysioNet 2016, PASCAL, ZCHSound; within/cross/multi-corpus. Patient-level specificity collapses cross-corpus (e.g., trained elsewhere -> CirCor se .795 / sp .290; within-corpus CirCor se .695 / sp .580). Future work explicitly suggests weighting by classifier confidence. No calibration study.
3. **Biermann, Han, Mascolo, CinC 2025**, "Adapting Audio Foundation Models for Heart Sound Analysis" (https://mobile-systems.cl.cam.ac.uk/papers/cinc25.pdf). Audio-MAE and OPERA-CT; LP vs FT vs continued pretraining on 4 datasets; FT generalizes poorly to unseen datasets; all-corpora CP improves up to 13%. HeAR and CLAP tried in preliminary LP/FT (CLAP best). No calibration, no edge size.
4. **Niizumi et al. (NTT), arXiv 2404.17107 (2024)**: general-purpose audio representations (M2D best, W.acc 0.832, UAR 0.713) on CirCor murmur. Follow-up April 2025 (arXiv 2504.18004): 5 audio foundation models incl. BEATs; they underperform SOTA on noisy CirCor.
5. **De Simone et al., arXiv 2511.00966 (Nov 2025)**: Light/Baseline/Heavy CNNs on CirCor for edge, ~91% accuracy, ~100x fewer params, MC-Dropout selective classification (+3% sensitivity). CirCor only, no external test, no ECE reported in abstract.
6. Calibration on CirCor in-distribution: Branchformer + MC Dropout + temperature scaling (arXiv 2405.03953, 2024). Ragusa et al. 2025 (Pavia) embedded accelerator, >100x compression.
7. Sonus Health arXiv 2606.24885 (2026): calibrated murmur detection, but veterinary smartphone, not CirCor.

High-school projects: Society for Science abstracts include Holly Jackson "Computational Cardiology: automated heart murmur detection" (https://abstracts.societyforscience.org/Home/PrintPdf/13099) and Shiv Mehrotra-Varma "Virtual Cardiologist" (LSTM autoencoder murmur model, AUC 0.92, Raspberry Pi; https://abstracts.societyforscience.org/Home/PrintPdf/25252); Turner & Barton (Regis Jesuit HS), J Student Research, phone vs digital stethoscope CNN (https://www.jsr.org/hs/index.php/path/article/view/5322). So "murmur classifier on a cheap device" is a well-trodden HS topic; judges may have seen it.

**Remaining gap:** nobody (found) has jointly measured whether calibration and selective prediction survive dataset shift for murmur detection: i.e., ECE / reliability and risk-coverage curves on external sets, comparing a frozen foundation-model embedding (HeAR/OPERA/BEATs/CLAP) + small head against a tiny edge CNN, with post-hoc recalibration done on CirCor only vs. a few labeled target samples. Kutlu 2026 is about accuracy transfer; Han 2024 shows specificity collapse; neither reports calibration under shift.

## 3. Impact facts

- RHD: ~55 million people living with RHD and ~360,000 deaths per year; most deaths in LMICs; most common acquired heart disease in people under 25, mostly beginning in childhood. WHO fact sheet, 24 Jan 2025. https://www.who.int/news-room/fact-sheets/detail/rheumatic-heart-disease
- CHD: 222,415 CHD deaths in children 0-14 in 2021 (GBD 2021), concentrated in low-SDI settings. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12263655/
- CHD: in 2023 ~2.3 million children born with CHD, 16 million living with it; age-standardized mortality ~4x higher in low-income (5.7/100k) than high-income (1.4/100k) regions (Global Heart 2026, doi 10.5334/gh.1580). https://reference-global.com/article/10.5334/gh.1580
- GBD 2017 (Lancet Child Adolesc Health 2020): ~70% of 180,624 CHD deaths were infants <1 y. (secondary report: https://www.news-medical.net/news/20200203/High-income-and-low-income-countries-have-major-differences-in-CHD-prevalence-mortality.aspx; cite the primary Lancet paper in the final writeup)
- Workforce: median 0.17 pediatric cardiologists per million population across African countries (IQR 0.02-0.35) vs. 2/million benchmark; only Libya and Mauritius meet it; only 40% of countries provide full pediatric cardiac services (Zuhlke et al., landscape analysis). https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12504779/
- Not verified this pass: a hard number on echocardiography machine availability; use the workforce figure instead.

## 4. Feasibility (3 months, Colab)

- Data: CirCor ~1-2 GB; trivially fits Colab. Patient-grouped CV is natural (patient ID in filename). External sets are small (PASCAL 832, Yaseen 1,000, ZCHSound 1,259).
- Baselines: 2022 Challenge murmur metric = weighted accuracy; top hidden-test scores ~0.78 (HearTech+ 0.782 reported in blind test; PathToMyHeart 0.771, 4th). Foundation-model probes: M2D W.acc 0.832 (NTT 2024, CV on public set, not hidden test; don't compare directly to the leaderboard).
- Hard parts: (a) "Unknown" murmur class (exclude or treat as separate; state choice); (b) label mismatch on every external set; (c) different sampling rates (2/4/8 kHz) -> resample all to 2 or 4 kHz; (d) recording-level vs patient-level aggregation; (e) HeAR needs a Google Health AI license/terms acceptance via Hugging Face (student under 18 may need parent/teacher to accept terms; prefer BEATs/OPERA/CLAP which are MIT/Apache-style); (f) Kutlu 2026 already published the accuracy benchmark, so the project must pivot to calibration/selective prediction to be novel.
- Edge: int8 quantized CNN (<100k params) and TFLite Micro latency on a ~$5-10 board (ESP32-S3 / RP2040) is doable in weeks; optional.

## 5. Verdict: GO WITH CHANGES

Drop "first to test CirCor externally" (Kutlu 2026, Han 2024 did it). Make calibration under dataset shift the headline.

Research question: **"When a murmur detector trained on pediatric CirCor recordings is moved to a new stethoscope and population, do its confidence scores stay trustworthy, and can a tiny edge model with post-hoc recalibration on just 50 target recordings match a frozen audio foundation model on external ECE and on the sensitivity it keeps at 80% coverage (refer-the-rest)?"**

Primary metrics: patient-level AUROC, sensitivity at fixed specificity, ECE / reliability diagrams, risk-coverage AUC on PASCAL-B and ZCHSound (Yaseen as optimistic upper bound, PhysioNet 2016 as heterogeneous proxy). Grouped CV on CirCor; external sets never used for model selection.
