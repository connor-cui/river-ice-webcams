# Novel, Feasible Health/Biomedical ML Project Ideas for an Independent High-School Researcher (2023–2026 literature, open data)

Scope note: about 18 searches and fetches. Most claims come from dataset landing pages (PhysioNet, Synapse, Stanford AIMI) and from search-result summaries of arXiv, medRxiv and journal papers. I did not open most full PDFs, so quoted figures are snippet-level unless marked otherwise. Statements from my own background knowledge that I could not source in this session are labeled "(unsourced, background knowledge)" and appear only under Inferences or Gaps.

---

## Q1. Which health ML areas are hot but under-explored enough for a student to add something real?

### Takeaway
The best openings are evaluation work rather than new architectures. Three kinds stand out: (a) honest cross-dataset and subject-independent evaluation of the new biosignal foundation models (ECG, EEG, PPG), which recent benchmarks show often give small gains over baselines; (b) subgroup and fairness audits on open datasets whose own authors list demographic or site imbalance as a limitation; (c) cheap-device or low-resource transfer such as smartwatch PD screening, single-lead ECG, murmur detection on the edge, and cough-based TB triage.

### Cited Findings
**Biosignal foundation models: gains shrink under rigorous evaluation**
- EEG-FM-Bench says EEG foundation-model evaluation is "fragmented" and that inconsistent protocols make cross-model comparisons hard to interpret. It reports a generalization gap with frozen backbones: pretrained representations "often fail to transfer effectively to novel tasks" — [EEG-FM-Bench, arXiv 2508.17742](https://arxiv.org/pdf/2508.17742)
- In its own limitations, EEG-FM-Bench says it covers only some public datasets, checkpoints and classification tasks, and that a static benchmark goes out of date quickly — [EEG-FM-Bench](https://arxiv.org/pdf/2508.17742v2)
- An ICLR 2025 workshop paper found that large brainwave foundation models were often evaluated under flawed setups, sometimes exploited spurious correlations, and showed "only marginal gains" over conventional deep-learning baselines under subject-independent CV — [Assessing the Capabilities of Large Brainwave Foundation Models (ICLR-W 2025)](https://mlanthology.org/iclrw/2025/lee2025iclrw-assessing)
- EEG-Bench (NeurIPS 2025) covers 14 public datasets and 11 clinical tasks under a strict cross-subject setting, with a held-out Parkinson's dataset for cross-dataset testing — [EEG-Bench, alphaXiv 2512.08959](https://alphaxiv.org/abs/2512.08959)
- A CHIL 2026 paper notes that most EEG-FM evaluations fully fine-tune on whole downstream datasets. It proposes measuring parameter, sample and channel efficiency instead — [arXiv 2602.03269](https://arxiv.org/pdf/2602.03269)
- One survey says EEG-FM pretraining leans heavily on a single corpus (TUH) and lacks standardized benchmarks (snippet-level) — [search result, arXiv 2605.28563](https://arxiv.org/pdf/2605.28563.pdf)
- ECG: ECGFounder (NEJM AI 2025) was pretrained on more than 10M ECGs and externally validated on PTB-XL and CODE-test — [Li et al. 2025, NEJM AI PDF](https://bdsp-core.github.io/cdac-downloads/2025_Li_NEJMAI_40771651.pdf)
- ECG: in the BenchECG/xECG work, the gap between models narrows after fine-tuning on PTB-XL and CPSC2018, while linear probing still separates them. The authors say prospective validation is still needed — [xECG/BenchECG, arXiv 2509.10151](https://www.emergentmind.com/papers/2509.10151)
- ECG: ExChanGeAI/CardX found that task-specific models trained from scratch can match or beat an ECG foundation model with far fewer parameters, across three external validation sets — [arXiv 2503.13570](https://arxiv.org/pdf/2503.13570); [JMIR 2026](https://www.jmir.org/2026/1/e81116/PDF)
- ECG interpretability: CADENCE applies frozen sparse autoencoders trained on MIMIC to PTB-XL to test whether concepts transfer, so concept-level transfer is an active topic — [CADENCE, arXiv 2607.25244](https://arxiv.org/pdf/2607.25244)
- PPG: two open-weight PPG foundation models exist. PaPaGei (ICLR 2025, 57k hours of public data) and Pulse-PPG (field-trained on 120 subjects over 100 days, weights on Zenodo). The Pulse-PPG authors note that other wearable PPG FMs are closed — [Pulse-PPG, arXiv 2502.01108](https://arxiv.org/html/2502.01108v2); [PaPaGei, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/7871f51d332c8661cc729539d7987b21-Paper-Conference.pdf); [Pulse-PPG weights, Zenodo](https://zenodo.org/records/17345536)
- The search found no open model that fuses PPG and accelerometer data, and no standardized benchmark covering both signals (absence from search, not proof) — [Pulse-PPG](https://arxiv.org/pdf/2502.01108)

**Fairness and subgroup gaps the dataset authors flag themselves**
- DDI: state-of-the-art dermatology AI models do substantially worse on dark skin tones and uncommon diseases. Dermatologists who label datasets also do worse on these cases. Fine-tuning on DDI closes the light-versus-dark gap — [DDI paper, arXiv 2203.08807](https://arxiv.org/pdf/2203.08807v1.pdf); [DDI site](https://ddi-dataset.github.io)
- Fitzpatrick17k and HAM10000 are skewed toward Fitzpatrick types I–III. One 2025 study criticises the Fitzpatrick scale for having finer categories for lighter skin — [search summary, arXiv 2509.11184](https://arxiv.org/pdf/2509.11184v1); [Fitzpatrick17k paper, PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC9374341)
- A 2025 preprint tested whether standard augmentation alone can reduce skin-tone bias without fairness-specific methods — [preprints.org 202506.1008](https://www.preprints.org/manuscript/202506.1008)
- SkinGPT-R1 reports 41.40% worst-group performance on Fitz17k, which shows how low worst-group numbers still are (single-paper claim) — [arXiv 2511.15242](https://arxiv.org/pdf/2511.15242)
- Retina: a RETFound fairness study (retinal age, UK Biobank) found sex bias in the fundus-photo model and ethnicity differences in the OCT model, and called for comprehensive bias assessments. I found no external fairness validation of RETFound on open datasets — [Nielsen et al., Frontiers in AI 2025](https://www.frontiersin.org/articles/10.3389/frai.2025.1653153)
- A review of ophthalmic foundation models lists limited data diversity, algorithmic bias, high compute and insufficient clinical validation as barriers — [summary via ReachMD/Newswise](https://reachmd.com/news/ai-foundation-models-reshape-ophthalmic-diagnosis/2487186/)
- TB cough (CODA TB DREAM): across 11 cough-only and 6 cough-plus-clinical models, performance varied by country and was higher for male and HIV-negative participants — [CODA TB DREAM results, Open Forum Infect Dis](https://greenprints.dlshsi.edu.ph/faculty_scholarly_works/490); [dataset paper, PMC10996751](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10996751/)

**Low-cost and low-resource diagnostics**
- PADS (Parkinson's smartwatch, Apple Watch Series 4, both wrists, 100 Hz) includes differential diagnoses (essential tremor, atypical parkinsonism, MS). Its listed limitations are class imbalance, a mostly male cohort (authors suggest sex-matched evaluation), clinic-patient recruitment, and a single center with one device — [PADS on PhysioNet](https://physionet.org/content/parkinsons-disease-smartwatch/1.0.0/)
- CirCor (pediatric heart sounds, Brazil screening campaigns) is the only public dataset with synchronous multi-site PCG, so a 2026 paper could not do external validation. A CinC 2024 study shows that device and acoustic differences hurt cross-corpus murmur detection and that pooling datasets helps — [arXiv 2608.21499](https://arxiv.org/pdf/2608.21499); [CinC 2024 (Cambridge)](https://mobile-systems.cl.cam.ac.uk/papers/cinc24.pdf); [CirCor on PhysioNet](https://www.physionet.org/content/circor-heart-sound/1.0.0)
- Edge, uncertainty-aware murmur detection for low-resource settings is an active 2025 topic, and miscalibration is a named limitation — [arXiv 2511.00966](https://arxiv.org/html/2511.00966v1)
- Chagas from ECG (PhysioNet Challenge 2025): CODE-15% has about 345k ECGs from Brazil with self-reported, weak Chagas labels of unknown accuracy. Some other sources' labels are assumed negative because of geography — [Challenge 2025 paper, arXiv 2510.02202](https://arxiv.org/pdf/2510.02202); [Challenge site](https://moody-challenge.physionet.org/2025/); [CinC 2025 239](https://cinc.org/2025/Program/accepted/239_Preprint.pdf)
- Smartphone anemia: no open multi-site nail or conjunctiva dataset with external validation was found. A field test of a fingernail app in India found henna, polish and injuries caused errors. A 2026 preprint reports 96.2% accuracy using only an internal split — [arXiv 2604.22964](https://arxiv.org/pdf/2604.22964); [Springer Nature community post](https://communities.springernature.com/posts/measuring-hemoglobin-levels-by-taking-pictures-of-fingernail-beds-with-a-smartphone)
- Mental health sensing: the GLOBEM benchmark (4 years, 497 users, phone plus Fitbit) found that depression-detection algorithms generalize poorly across years and cohorts, including before and after COVID — [GLOBEM paper, NeurIPS D&B 2022](https://ubicomplab.cs.washington.edu/pdfs/globem_dataset.pdf); [GitHub](https://www.github.com/UW-EXP/GLOBEM)

### Inferences
- **Recurring gap.** Many papers run foundation models with full fine-tuning on random or within-dataset splits. They rarely test frozen probes under subject-wise or site-wise CV with cross-dataset transfer, and they rarely compare against a small from-scratch model. This student already does group-wise CV and frozen-feature probes, which is exactly the missing rigor.
- **Fairness audits with a mitigation.** "Audit plus one cheap mitigation" on open data (skin tone, sex, country) is publishable at workshop level and is a strong science-fair story.

**Candidate projects (8–12), ranked by feasibility and novelty**
Every dataset named below is discussed with sources in Q2. Venue suggestions are background knowledge: ML4H findings or workshop track, the NeurIPS Time Series for Health (TS4H) workshop, CinC, CHIL, MICCAI workshops (FAIMI for fairness), and ISEF categories CBIO (Computational Biology & Bioinformatics), BMED/TMED and ROBO/SOFT.

1. **PADS: Parkinson's vs. look-alike disorders with a minimal smartwatch protocol** (open access, strongest pick)
   - *Gap:* PADS authors list single-center and single-device data, a mostly male cohort, and clinic-only recruitment as limitations. Distinguishing PD from differential diagnoses such as essential tremor is harder and less studied than PD vs. healthy controls.
   - *Angle:* (a) Task ablation: which of the 11 tasks, and which wrist, keep balanced accuracy, giving a "60-second protocol" for low-resource clinics. (b) Frozen probes on pretrained human-activity or IMU encoders vs. handcrafted features vs. a small CNN. (c) Sex-stratified and sex-matched evaluation, which the authors recommend. (d) Calibration and abstention.
   - *Feasibility:* 735 MB zip, 100 Hz IMU, 469 subjects. Easy on Colab within 2–4 months. Use the authors' fixed 5-fold splits to stay comparable.
   - *IRB:* public, de-identified data, so a data-review project. Note the CC BY-NC-SA license.
   - *Venue:* ML4H findings, TS4H, ISEF CBIO or TMED.
2. **Honest evaluation of open ECG foundation models across countries and lead counts**
   - *Gap:* CardX found that small from-scratch models match foundation models. BenchECG says prospective validation is still needed.
   - *Angle:* Frozen linear probes of open ECG FM weights (check which are released) on PTB-XL (Germany) → CODE-15% (Brazil) → Chapman/Ningbo (China), with site-wise holdout. Add a 12-lead → single-lead (lead I, smartwatch-like) degradation curve, and a comparison against a 1-D ResNet trained from scratch.
   - *Feasibility:* 10-second records at 100 to 500 Hz. Colab is fine if subsampled.
   - *Venue:* CinC, ML4H, TS4H.
3. **Weak-label robustness for Chagas ECG screening (PhysioNet Challenge 2025 data)**
   - *Gap:* Chagas labels in CODE-15% are self-reported, and some sources assume negatives from geography.
   - *Angle:* Quantify how label noise affects the Challenge metric. Try noise-robust losses and positive-unlabeled learning. Train only on weak labels and test on the strong-label subset (SaMi-Trop, which per Challenge materials has serology-confirmed positives; verify).
   - *Topic:* a neglected tropical disease screened with a cheap ECG. Strong ISEF "community benefit" story.
4. **Cross-corpus, calibrated murmur detection for low-cost stethoscopes**
   - *Gap:* CirCor has no external validation, device and acoustic shift is known to hurt, and models are miscalibrated.
   - *Angle:* Train on CirCor, test on the PhysioNet/CinC 2016 heart-sound challenge set (open on PhysioNet, unsourced here, verify). Add calibration with conformal abstention and a microcontroller- or phone-sized model.
   - *Splits:* patient-wise splits are required, since CirCor has several recordings per patient.
5. **Skin-tone fairness of dermatology foundation models: audit plus cheap mitigation**
   - *Gap:* DDI shows performance drops on dark skin. The Fitzpatrick scale is criticised. Whether augmentation alone is enough is an open question.
   - *Angle:* Frozen probes of open dermatology or general vision FMs (e.g., DINOv2; derm-specific FMs if weights are released, verify). Train on Fitzpatrick17k or ISIC, test worst-group performance on DDI. Compare color augmentation, group reweighting and probe-level fixes. Optionally re-annotate a subset with the Monk skin-tone scale and report inter-scale disagreement.
   - *Access:* DDI needs individual registration through Stanford AIMI. Check age eligibility.
   - *Venue:* MICCAI FAIMI workshop, ML4H, ISEF CBIO.
6. **Do EEG foundation models beat simple baselines for Parkinson's or other clinical EEG under subject-wise CV?**
   - *Gap:* the ICLR-W 2025 paper found marginal gains, EEG-FM-Bench found a frozen-backbone gap, and pretraining is dominated by TUH.
   - *Angle:* Frozen probes of released EEG-FM checkpoints (e.g., LaBraM, CBraMod; verify) vs. band-power features plus logistic regression vs. EEGNet. Use leave-one-dataset-out across OpenNeuro resting-state PD datasets (unsourced here, verify on OpenNeuro). Add channel-reduction curves down to 4–8 channels for cheap headsets.
   - *Compute:* Colab is adequate for probes, but EEG preprocessing (MNE) takes time.
7. **Open PPG foundation models under motion and skin-tone shift**
   - *Gap:* only two open PPG FMs exist, and no PPG-plus-accelerometer fusion model or benchmark was found.
   - *Angle:* Frozen PaPaGei and Pulse-PPG embeddings plus accelerometer features, a simple late fusion, on open wrist datasets (e.g., WESAD stress, PPG-DaLiA heart rate; both UCI/open, unsourced here). Measure error by activity intensity and test whether adding accelerometer data rescues motion-corrupted windows. Skin-tone analysis only if a dataset has that metadata (gap).
8. **Leave-one-country-out fairness for cough-based TB triage (CODA TB DREAM)**
   - *Gap:* the published results show performance varies by country, sex and HIV status.
   - *Angle:* Train on N−1 countries and test on the held-out one. Report subgroup sensitivity at the WHO target-product-profile operating point (verify the exact numbers). Use frozen audio-FM embeddings (e.g., HeAR or other open audio encoders; check licensing) vs. MFCC baselines.
   - *Access:* Synapse registration. Data terms are unverified (see Q2).
9. **Smartphone vs. tabletop retinal camera domain shift (BRSET → mBRSET)**
   - *Gap:* RETFound fairness has no external validation on open data, and handheld phone cameras are the low-resource use case.
   - *Angle:* Train on tabletop images, test on phone images. Run sex and age subgroup audits, and try test-time adaptation.
   - *Access blocker:* both datasets, and even the 2026 embedding derivative, require PhysioNet credentialing. Fallback: an open-only version using APTOS 2019, IDRiD and Messidor-2 as cross-site DR transfer (open on Kaggle or by request, unsourced here). That version is far less novel.
10. **Leakage audit, "how much do published accuracies shrink?"**
    - *Gap:* PD voice papers report 95–100% accuracy that falls to roughly 65% under leave-one-subject-out.
    - *Angle:* Systematically re-run 10–20 published pipelines across PD voice, PADS, CirCor and similar open datasets with subject-wise CV. Quantify inflation from each leakage type (oversampling or scaling before the split, recording-level splits, duplicate subjects).
    - *Fit:* a reproducibility and meta-science project that suits this student's group-CV skills. Venues: ML4H, ISEF CBIO, a Reproducibility track.
11. **Cross-cohort generalization of depression detection from phone and wearable data (GLOBEM)**
    - *Gap:* the benchmark shows poor cross-year generalization.
    - *Angle:* Frozen time-series FM embeddings, or domain-generalization tricks, on leave-one-year-out splits. Credentialed (PhysioNet), so it likely needs an adult mentor.
12. **(Weak, list only if needed) Smartphone anemia screening.** No open multi-site dataset was found. A student would need to collect data, which is IRB-heavy, or settle for small single-source Kaggle or Mendeley sets. Not recommended.

### Gaps
- I did not verify which ECG, EEG and dermatology FM weights are publicly downloadable (ECGFounder, LaBraM, CBraMod, PanDerm, Google Derm Foundation, HeAR). Check each repo's license.
- I did not open the PADS npj paper (paywall redirect), so its baseline balanced accuracies for PD vs. HC and PD vs. DD are not recorded here.
- Novelty checks for each candidate (e.g., whether someone already did PADS task ablation in 2025–26) need a targeted arXiv or Google Scholar search before committing.

---

## Q2. What open datasets exist and are accessible to minors? Note age/credential restrictions.

### Takeaway
Truly open, no-signup datasets found: PADS (PhysioNet open, CC BY-NC-SA), CirCor (PhysioNet open), and CODE-15% / PhysioNet Challenge 2025 data (public). Registration-gated sets are DDI (Stanford agreement), CODA TB (Synapse) and mPower (Synapse validated profile plus a public data-use statement). Credentialed PhysioNet sets are BRSET/mBRSET, GLOBEM and Bridge2AI-Voice (raw audio also needs institutional sign-off). PhysioNet's policy on minors was not found. Credentialing needs CITI training and a supervisor reference, and PhysioNet warned in 2026 of significant review delays.

### Cited Findings
- **PADS:** open access, anyone can download under CC BY-NC-SA 4.0. 469 participants, 5,159 measurement steps, 11 tasks, 735 MB zip, also mirrored on AWS S3. Recommended 5-fold splits are in the authors' git repo — [PhysioNet PADS](https://physionet.org/content/parkinsons-disease-smartwatch/1.0.0/); [AWS Open Data](https://registry.opendata.aws/parkinsons-disease-smartwatch/)
- **CirCor DigiScope:** "Database Open Access" on PhysioNet. 5,282 recordings from 1,568 pediatric patients, four auscultation locations — [PhysioNet CirCor](https://www.physionet.org/content/circor-heart-sound/1.0.0)
- **CODE-15%:** about 345k 10-second, 400 Hz 12-lead ECGs from Brazil, public, part of the Challenge 2025 training data. Record counts differ slightly between sources (335,621 vs. 345,779) — [Challenge 2025](https://moody-challenge.physionet.org/2025/); [arXiv 2510.02202](https://arxiv.org/pdf/2510.02202)
- **Bridge2AI-Voice:** credentialed access on PhysioNet. v4.0.0 has derived features for 48,226 recordings from 1,370 adults at 5 sites. Raw audio is on Synapse and needs institutional sign-off (DACO). The pediatric set (656 participants aged 2–17) is also credentialed. The PhysioNet DUA bars sharing credentialed data with third parties, including LLMs — [PhysioNet b2ai-voice](https://physionet.org/content/b2ai-voice/); [pediatric](https://physionet.org/content/b2ai-voice-pediatric/2.0.0/); [PhysioNet news 2025](https://physionet.org/news/2025/)
- **BRSET / mBRSET:** both credentialed on PhysioNet. mBRSET has 5,164 phone-camera fundus images (Phelcom Eyer) from 1,291 diabetic patients. BRSET has 16,266 tabletop images from 8,524 patients. A 2026 embeddings-only derivative is also credentialed — [mBRSET](https://physionet.org/content/mbrset/); [BRSET](https://www.physionet.org/content/brazilian-ophthalmological/); [embeddings](https://www.physionet.org/content/embedding-brset-mbrset/)
- **GLOBEM:** credentialed on PhysioNet (v1.1), feature-level data only, "due to the sensitive nature" — [PhysioNet GLOBEM](https://www.physionet.org/content/globem/1.1/)
- **PhysioNet credentialing:** CITI training report plus credentialing. Students must name a supervisor as a reference. Some datasets need training only, others both. Expect delays — [PhysioNet FAQ](https://physionet.org/about/faqs/); [Georgia Tech STAR-AI access guide](https://miblab.bme.gatech.edu/?p=1250); [PhysioNet credentialing changes](https://physionet.org/news/post/394/)
- I found no explicit PhysioNet minimum age in the sources searched — [PhysioNet FAQ](https://physionet.org/about/faqs/)
- **mPower (Synapse):** requires Certified User status (a quiz of about 15 questions), a Validated Profile, and a 1–3 paragraph Intended Data Use statement that is posted publicly. PDQ-8 survey data needs extra written approval. Data must be deleted at the end of the project and may not be redistributed — [Synapse account types](https://help.synapse.org/docs/Synapse-User-Account-Types.2007072795.html); [mPower forum thread](https://www.synapse.org/Synapse:syn4993293/discussion/threadId=4368); [Synapse controlled-access docs](https://kdaily.github.io/synapseDocs/articles/contribute_and_access_controlled_use_data.html)
- **CODA TB DREAM:** 733,756 cough sounds, 2,143 patients, 7 countries, with demographic, clinical and microbiology labels. Hosted at synapse.org/TBcough, with ongoing model submission against validation data — [PMC10996751](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10996751/); [medRxiv](https://medrxiv.org/content/10.1101/2024.05.13.24306584v1.full-text)
- **DDI:** Stanford Research Use Agreement through the AIMI portal. Personal, non-commercial research only, individual registration, no sharing of the download link, indemnification clause. DDI-2 (Asian patients) has a separate agreement — [AIMI DDI](https://aimi.stanford.edu/datasets/ddi-diverse-dermatology-images); [DDI-2](https://daneshjoulab.github.io/ddi2-dataset/)
- **Fitzpatrick17k:** 16,577 clinical images with Fitzpatrick labels — [Scale Labs page](https://labs.scale.com/papers/evaluating-deep-neural-networks-trained-on-clinical-images-in-dermatology-with-the-fitzpatrick-17k-dataset)
- **ISEF human-participant rules:** projects using publicly available, de-identified data generally do not need IRB review. New data collection from people does. Local SRCs decide — [Society for Science, Human Participants](https://www.societyforscience.org/isef/international-rules/human-participants/); [Science Buddies summary](https://www.sciencebuddies.org/science-fair-projects/competitions/human-subjects-regulations)

### Inferences
- **Safest tier for a minor:** PADS, CirCor, CODE-15%, the other Challenge 2025 sets and PTB-XL (open on PhysioNet, background knowledge). These need no agreement beyond the license.
- **Registration tier:** DDI, CODA TB and mPower involve click-through agreements with indemnification or public data-use statements. A minor should have a parent or teacher review them, and possibly have an adult mentor hold access. Whether a minor can legally accept the indemnity clause is a question for the family or school.
- **Credentialed tier:** BRSET/mBRSET, GLOBEM, Bridge2AI-Voice and MIMIC realistically need an adult supervisor-reference, and possibly a mentor who holds credentials. Credentialed DUAs forbid sharing data, so a mentor cannot simply hand files over; the student would need their own credential.
- **Not accessible:** UK Biobank, per the user's note. PPMI uses an application (background knowledge; age policy not checked).
- **Other open sets from background knowledge (unsourced, verify):** PTB-XL, Chapman-Shaoxing/Ningbo ECG, the PhysioNet 2016 heart-sound challenge set, Sleep-EDF, WESAD, PPG-DaLiA, the ISIC archive, APTOS 2019, IDRiD, Messidor-2 and OpenNeuro (CC0).

### Gaps
- PhysioNet, Synapse and Stanford AIMI age policies for under-18 users were not found. Email the credentialing teams before planning around these datasets.
- CODA TB data-use terms (open download vs. DUA) were not confirmed.
- mPower requirements come from older forum and docs pages and may have changed.
- Licensing of Fitzpatrick17k images (scraped atlas URLs) was not checked.

---

## Q3. Which ideas are overdone and should be avoided?

### Takeaway
Avoid "train a CNN or XGBoost on a famous small Kaggle or UCI dataset and report about 99% accuracy." Those projects are saturated, and published high scores on PD voice data are largely leakage artifacts. Reframing an overdone dataset as a leakage or reproducibility audit is the one acceptable way to use it.

### Cited Findings
- UCI PD voice: a widely cited 96.67% Random Forest result was traced to oversampling and scaling before the train/test split — [Frontiers in Aging Neuroscience 2025](https://www.frontiersin.org/journals/aging-neuroscience/articles/10.3389/fnagi.2025.1672971/pdf)
- With sample-wise splits, the same subject lands in both train and test, giving near-100% accuracy. One reported result fell from 91.40% to 65.13% under leave-one-subject-out on the 31-subject dataset — [MDPI Symmetry 18(1):22](https://www.mdpi.com/2073-8994/18/1/22)
- Removing "inflationary effects" from sustained-vowel PD models cut performance by up to 30% — [PubMed 37100503](https://www.pubmed.gov/37100503/)
- Treating replicated recordings as independent inflates metrics — [SBC ERIGO paper](https://sol.sbc.org.br/index.php/erigo/article/download/32247/32047)
- CirCor also has several recordings per patient, so random splits there leak too — [arXiv 2507.07058](https://arxiv.org/html/2507.07058v1)
- Single-site, internal-split smartphone anemia work reporting 96% accuracy illustrates the "high accuracy, no external validation" pattern — [arXiv 2604.22964](https://arxiv.org/pdf/2604.22964)

### Inferences
- **Overdone, avoid as a primary contribution (background knowledge plus the leakage evidence above):** pneumonia chest X-ray CNN (Kermany/Kaggle); Pima diabetes; UCI PD voice classification; Wisconsin breast cancer; heart-disease UCI (Cleveland); brain-tumor MRI Kaggle 4-class; HAM10000 accuracy-chasing without fairness; COVID cough or CXR detection; "yet another CNN on APTOS DR grading"; and generic "LLM medical chatbot" projects.
- **Partly crowded:** PTB-XL multi-label classification as a pure accuracy contest (a 2026 arXiv comparative paper shows it is still heavily benchmarked, [arXiv 2609.12803](https://arxiv.org/pdf/2609.12803)). It is fine as one site in a cross-site study, not as the whole project.
- **Judge appeal:** reviewers and ISEF judges reward external validation, subject-wise CV, calibration and subgroup reporting. A project that shows a known model fails on a new site or subgroup, then fixes part of the failure, will stand out more than a higher accuracy number on a famous dataset.

### Gaps
- I found no single source that quantifies saturation (paper counts) for pneumonia X-ray or Pima diabetes. The "overdone" call for those is background knowledge, not a cited finding.
- Kaggle discussions of leakage were not fetched.
