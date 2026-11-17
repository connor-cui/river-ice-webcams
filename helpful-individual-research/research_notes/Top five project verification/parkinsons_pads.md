# Verification: PD vs look-alike disorders on the PADS smartwatch dataset

Checked 2026-11-16. Candidate: a high-school ML project (ISEF 2027, JSHS, ML4H) that separates Parkinson's disease (PD) from differential diagnoses (DD), especially essential tremor (ET), using PADS on PhysioNet.

## 1. Data access

- **Access:** Open Access on PhysioNet. No credentialing, no training course and no data use agreement. The page says anyone can access the files as long as they follow the license. https://physionet.org/content/parkinsons-disease-smartwatch/1.0.0/
- **License:** CC BY-NC-SA 4.0 (non-commercial, share-alike). That is fine for a science fair or a paper. Any derived dataset you release must use the same license.
- **Age restriction:** Neither the license nor the open-access policy sets one. You do not need a PhysioNet account to download open data. The dataset is also mirrored on the AWS Open Data registry: https://registry.opendata.aws/parkinsons-disease-smartwatch/
- **ISEF human-participants rules:** The data are public and de-identified, which normally exempts a secondary-use project from IRB review. Still confirm this with the student's SRC.
- **Version:** 1.0.0, published 2024-03-25. 1.4 GB uncompressed, 735 MB zip.
- **Class counts** (preprocessed/file_list.csv, which matches Table 3 of the paper):

| Group | n | Notes |
|---|---|---|
| Healthy controls | 79 | label 0 |
| Parkinson's disease | 276 | label 1 (195 male, 81 female) |
| Differential diagnoses (all) | 114 | label 2 |
| - Essential tremor | 28 | 18 male, 10 female |
| - Atypical parkinsonism | 15 | |
| - Multiple sclerosis | 11 | |
| - Other movement disorders | 60 | includes secondary parkinsonism |
| **Total** | **469** | 281 male, 188 female |

Recruited 504. The authors excluded 2 records for missing data and removed the 33 youngest controls for age matching. Eight labels were corrected.

## 2. Novelty: what already exists

- **Varghese et al. 2024, npj Parkinson's Disease 10:9** (doi 10.1038/s41531-023-00625-7, PMC10770131):
  - Validation: nested 5-fold CV, subject-grouped, scored by balanced accuracy.
  - Features: handcrafted statistics and frequency measures, BOSS, XceptionTime (which underperformed), and CatBoost on the 30-item non-motor questionnaire, all combined by logistic-regression stacking.
  - Task removal: steps 3 (lift and hold), 5 (point finger) and 8 (touch index) were dropped as uninformative. This is a coarse, one-off ablation, not a systematic search for a minimal protocol.
  - Feature importance: "kinetic tasks" mattered most for PD vs DD.
- **Zannat, arXiv 2604.18372 (v2, Aug 2026):**
  - Method: a bilateral interleaved attention encoder with contrastive self-supervised pretraining.
  - Results: PD vs DD window-level accuracy 0.909 (AUROC 0.960). A three-class head reaches 0.808 on DD.
  - Foundation model: TimesFM with LoRA gets AUROC 0.969, but frozen TimesFM with a logistic-regression probe gets only 0.844 accuracy.
  - Red flags:
    - Its class counts (PD 291, DD 99) differ from the official 276/114.
    - Results are at window level, and windows were overlapped by class.
    - It claims patient-level metrics "saturate at 1.000", which is implausible when the original paper reports 72%. This points to leakage or optimistic evaluation.
    - It has no ET-specific analysis, no sex analysis and no task-minimization study.
- **NeuroEdge-X, MDPI Diagnostics 16(22):3797 (2026):** fuses IMU data with non-motor symptoms for PD vs DD (276 vs 114). I could not read the full text (HTTP 403).
- **Abola & Jabishvili, Brain Science Advances 2025:** found that smartwatch motor features separate PD from other movement disorders "only modestly".
- **Lobo et al., SBC ERIGO:** tree-based classifiers, three-class balanced accuracy 74.31%.
- **Student repos on GitHub:** a CNN-LSTM model, and a multi-task CNN-LSTM-attention MS thesis.
- **ISEF/STS:** I found no 2022–2026 project on PD vs ET with smartwatch IMU data. The closest are ISEF 2023 ROBO014 (voice plus spiral drawing for PD) and ISEF 2021 BEHA002 (ParkinSensor, computer vision). I did not fully search the 2024–2026 abstract databases.

**Remaining gap:**
1. No one has done a leakage-safe, subject-level PD vs ET comparison.
2. No one has run a systematic minimal-protocol search, i.e. which 1–3 of the 11 tasks, and which wrist, keep PD-vs-DD performance.
3. No one has benchmarked several frozen IMU or time-series foundation models (MOMENT, Chronos, TimesFM, IMU-specific models) against handcrafted tremor features under subject-grouped CV.
4. No one has evaluated by sex. The PD group is 71% male and the HC group is 37% male, so sex confounding is real.

## 3. Impact facts

- **ET misdiagnosis:** Jain, Lo & Louis, *Arch Neurol* 2006;63(8):1100-4. 37% (26 of 71) of patients referred with an ET diagnosis did not have ET. PD was the most common true diagnosis: 15% had PD alone and another 7% had PD plus ET. https://pubmed.ncbi.nlm.nih.gov/16908735/
- **PD clinical diagnosis accuracy:** Rizzo et al., *Neurology* 2016;86:566-76, a meta-analysis.
  - Pooled accuracy: 80.6% (95% CrI 75.2–85.3).
  - Mainly non-experts: 73.8%.
  - Movement-disorder experts: 79.6% at the first visit, 83.9% after follow-up.
  - No improvement over 25 years.
  - https://pubmed.gov/26764028/
- **US prevalence:**
  - ET: about 7.0 million people in 2012 (range 6.38–7.63 M, about 2.2% of the population), from Louis & Ottman 2014, Tremor Other Hyperkinet Mov. https://pmc.ncbi.nlm.nih.gov/articles/PMC4137360
  - Diagnosed ET is much lower: about 1.1 M adults in 2024 in claims data (PMC12551629).
  - PD: about 0.5–1 M (Louis & Ottman 2014). The Parkinson's Foundation's commonly cited figure is about 1 M, with about 60,000 new diagnoses a year. I did not verify the primary Willis 2022 paper.
- **Why the distinction matters:**
  - ET first-line treatment is propranolol or primidone. PD treatment is dopaminergic: levodopa, dopamine agonists, MAO-B inhibitors. Levodopa does not help ET.
  - DaTscan is FDA-approved to separate ET from parkinsonian tremor, but it is costly.
  - Source: Practical Neurology review. https://practicalneurology.com/diseases-diagnoses/imaging-testing/distinguishing-essential-tremor-from-parkinsons-disease/30751/

## 4. Feasibility

- **Format:**
  - Per-subject JSON metadata, plus text time series: 2 Apple Watch Series 4 units, one on each wrist, accelerometer in g and gyroscope in rad/s, 100 Hz.
  - Each task lasts about 10.24 s. Some tasks lasted 20.48 s and were split into two halves.
  - 11 tasks: rest, rest with serial sevens, lift and hold, hold weight, point finger, drink glass, cross arms, touch index, touch nose, entrainment, and others. That makes 5,159 recordings in total.
  - Also included: a 30-item non-motor symptom questionnaire, preprocessed binaries, an ML code repo and recommended 5-fold splits.
- **Compute:** small. 1.4 GB fits easily in Colab, and frozen embeddings from MOMENT or Chronos are cheap to compute.
- **Baselines** (Varghese 2024, mean ± SD over 5 outer folds, balanced accuracy):

| Comparison | Smartwatch | Questionnaire | Stacked |
|---|---|---|---|
| PD vs HC | 78.99% (±7.66) | 89.79% | 91.16% (±4.92) |
| PD vs DD | 69.18% (±7.45) | 67.77% | 72.42% (±12.33) |

  - The gender-matched subset gave PD vs DD stacked 69.56% (±17.34).
- **Pitfalls:**
  1. **ET has only 28 subjects** (10 female). A PD-vs-ET model is underpowered: confidence intervals will be about ±10–15 points. Use subject-level bootstrap CIs and repeated grouped CV. Frame ET as a pre-specified subgroup inside PD vs DD, not as a stand-alone headline.
  2. **Leakage.**
     - Split by subject, never by window.
     - Do not tune on test folds.
     - Zannat's numbers show how easily the scores inflate.
  3. **Metadata leakage.** file_list.csv contains effect_of_alcohol_on_tremor, kinship history, age_at_diagnosis and disease_comment. Alcohol response is itself a clinical ET marker, so exclude these columns from sensor-only models.
  4. **Sex and age confounding.** PD is 71% male and HC is 37% male, and controls were age-matched by removing the youngest. Report results stratified by sex, or on a sex-matched subset.
  5. **The DD group is heterogeneous.** "Other" (n=60) is a catch-all category.
  6. **Single site** (Münster, tertiary center), so there is no external validation. State this as a limitation.
  7. **High fold variance** (SD up to 12–17 points). Use repeated CV.

## 5. Verdict: GO WITH CHANGES

Data access, license, compute and baselines all check out. The obvious version ("beat 72% with deep learning") is crowded and prone to leakage. Make the contribution a rigorous evaluation question rather than a new architecture. Keep the ET result as a secondary analysis with honest CIs, given n=28.

**Recommended research question:** Under strict subject-grouped nested CV, what is the smallest subset of PADS tasks and wrists that matches the full 11-task protocol for distinguishing PD from look-alike disorders? And on that minimal protocol, do frozen time-series foundation-model embeddings (MOMENT, Chronos, TimesFM) beat handcrafted tremor and bradykinesia features, overall and separately for males and females?

The success criterion is non-inferiority to the full protocol within a pre-registered margin, for example 3 points of balanced accuracy, with subject-bootstrap CIs. Report ET vs PD as a pre-specified subgroup.
