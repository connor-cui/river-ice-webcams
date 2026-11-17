# Chagas ECG screening (PhysioNet Challenge 2025 data): verification notes

Checked 2026-11-16. Items marked (memory) were not re-verified this session.

## 1. Data access

| Dataset | Where | License | Size | Labels |
|---|---|---|---|---|
| CODE-15% | https://zenodo.org/records/4916206 | CC BY 4.0, open, no login | 345,779 exams / 233,770 patients; 46.3 GB (18 zip parts of HDF5, ~2.7 GB each) | Self-reported Chagas (weak); label zip is on the Challenge site. ~1.92% positive (Challenge paper Table 1) |
| SaMi-Trop | https://zenodo.org/records/4905618 | CC BY 4.0, open | 1,631 exams, 264.6 MB | All positive, serology-confirmed |
| PTB-XL | https://physionet.org/content/ptb-xl/ | CC BY 4.0, open (memory) | 21,799 ECGs, ~3 GB (memory) | All assumed negative (Europe, 1989-96), not tested |

- Format: CODE-15%/SaMi-Trop 400 Hz, 7.3 s or 10.2 s, zero-padded to 4096 samples; PTB-XL 500 Hz, 10 s.
- No credentialing needed for any of the three. No age restriction found on Zenodo or PhysioNet open-access pages. ISEF: de-identified public datasets are normally fine, but confirm with the SRC/IRB and keep the data-source documentation (human-subjects data).
- Hidden validation/test sets (REDS-II, SaMi-Trop 3, ELSA-Brasil) are NOT released. The Challenge paper says they have never been posted publicly. So there is no external test set available to a student.
- Sources: https://moody-challenge.physionet.org/2025/ ; https://arxiv.org/html/2510.02202

## 2. Novelty

**Challenge metric:** the share of all positives found in the top 5% of records ranked by predicted probability (TPR at the top 5%).

**Final leaderboard** (https://moody-challenge.physionet.org/2025/results/challenge_2025_results.tsv), mean over REDS-II / SaMi-Trop 3 / ELSA-Brasil:
1. Biomed-Cardio 0.323 (0.468 / 0.376 / 0.125). This was a ViT ECG foundation model pretrained with masked modeling on CinC2020, Chapman-Shaoxing and CODE-test, plus crop/shift augmentation and weighted sampling. https://cinc.org/2025/Program/accepted/19.html
2. DlaskaLabMUI 0.283
3. AIChagas 0.280
4. ISIBrno-AIMT 0.271
5. Ahus AIM 0.269 (biomarker-pretrained ensemble, arXiv 2604.09782)
- 111 teams took part and 41 had ranked entries. The median score fell 64% on ELSA-Brasil (0.279 to 0.100), an asymptomatic population recorded on different devices. Even so, the top models found roughly 3 times more positives than testing at random.

**Existing work (the field is crowded):**
- Many CinC 2025 noisy-label papers: soft labels, label-uncertainty management (CinC2025-100), semi-supervised learning on frozen ECGFounder, and a foundation-model high-confidence approach (CinC2025-477).
- Wen & Kang, Physiol. Meas. 47(9), Sept 2026: reliability-aware hierarchical learning that weights serology-confirmed labels above self-reports, with a spatio-temporal ECG foundation model. https://iopscience.iop.org/article/10.1088/1361-6579/ae98e0
- Single-lead work already exists: "Open-Heart" (CinC 2025 #315, Lead I, trained on PTB-XL + SaMi-Trop) and an InceptionTime transfer study that found a clear gap between single-lead and multi-lead.
- Jidling et al., PLOS NTD 2023: the model detects Chagas cardiomyopathy but is weak for infected patients without cardiomyopathy.
- No HS/ISEF Chagas ECG project found in searches (not exhaustive; check the Society for Science abstract database).

**Gaps found:**
- No systematic test of dataset-source shortcuts. Positives come only from Brazil (SaMi-Trop + CODE) and the extra negatives come from Europe at 500 Hz (PTB-XL), so a model can learn "which dataset" instead of "Chagas". The Challenge paper does not analyze this.
- Calibration and decision thresholds under weak labels have barely been studied.
- No cost-per-case-found analysis combining a top-5% ECG ranking with RDT confirmation.
- Single-lead work is thin and confounded (it uses PTB-XL negatives).

## 3. Impact facts

- WHO fact sheet (8 Apr 2026): "Approximately 8 million" infected; "more than 10 000 deaths every year"; "up to a third" of chronically infected develop cardiac alterations; more than 10,000 congenital cases a year. https://www.who.int/news-room/fact-sheets/detail/chagas-disease-(american-trypanosomiasis)
- PAHO: about 30% develop cardiac damage; 70-80% of chronic cases stay asymptomatic. https://www.paho.org/en/topics/chagas-disease
- Undiagnosed share: PAHO 2021 says "70% of people with Chagas don't know they're infected" (https://www.paho.org/en/news/13-4-2021-70-people-chagas-dont-know-theyre-infected). PAHO 2022 says fewer than 10% receive timely diagnosis and treatment (https://www.paho.org/en/news/13-4-2022-less-10-those-infected-chagas-disease-receive-timely-diagnosis-and-treatment). Unitaid: fewer than 10% diagnosed, about 1% treated. Use the PAHO wording and state which figure you mean.
- Costs: I found no WHO/PAHO per-test price. JOGH 2026 (Colombia) reports that a sequential RDT algorithm cut the cost per correct diagnosis from USD 24.79 (ELISA-based) to 8.39 (https://jogh.org/2026/jogh-16-03025). An RDT kit costs roughly $6, implied by an Emory thesis budget. Bolivian Chaco combined RDT+ECG screening cost under $10 per person. There is no clean per-ECG cost, so don't put an exact "serology vs ECG" number on the board without a primary source.

## 4. Feasibility (Colab, 3 months)

- CODE-15% at 46 GB does not fit comfortably on free Colab disk (about 100 GB, but it resets every session). Download 2-4 parts at a time, downsample to 100-250 Hz float16 and cache to Drive. A 12x1000 float16 record is about 24 KB, so 345k records come to about 8 GB, which is workable. Or use all positives plus a sampled set of negatives.
- Training a 1D ResNet on about 100k records per epoch is fine on a T4. Fine-tuning a foundation model (ECGFounder, ECG-FM) is feasible but slow; frozen embeddings plus a linear probe are the cheap route.
- Pitfalls:
  1. Source shortcut (PTB-XL negatives are from another country, era and sampling rate; SaMi-Trop positives are all from one cohort).
  2. CODE-15% has repeat exams per patient, so group the CV by patient.
  3. Zero-padding length (7.3 s vs 10.2 s) can leak the source.
  4. With about 2% prevalence and noisy negatives (undiagnosed positives), AUROC looks good but top-5% TPR is low.
  5. There is no external test set, so the student must build a held-out split from the public data (for example, a SaMi-Trop subset plus CODE patients).
  6. Leaderboard comparisons to 0.32 are not valid, because the hidden test set isn't available.

## 5. Verdict: GO WITH CHANGES

Drop the "beat the challenge" framing; that is impossible without the test set, and the area is saturated with 111 teams. Make shortcut control and screening utility the contribution.

**Research question:** Once dataset-source shortcuts are removed (Brazil-only training and evaluation: CODE-15% self-reports plus SaMi-Trop, with PTB-XL excluded or matched, same sampling rate and length, patient-grouped CV), how much Chagas signal remains in a single Lead I (smartwatch-equivalent) ECG compared with 12 leads, and does noisy-label correction (confident learning or soft labels anchored on serology-confirmed SaMi-Trop) improve top-5% TPR and calibration?

Secondary output: cost per positive case found when the top 5% by ECG get RDT confirmation, compared with testing everyone by RDT. Use the JOGH 2026 costs and state the assumptions.
