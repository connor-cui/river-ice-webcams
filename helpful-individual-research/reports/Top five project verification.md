# Top five project verification

Checked on 2026-11-16 for data access as a minor, novelty against 2024–2026 work, impact facts, and feasibility. Full notes with every source are in `research_notes/Top five project verification/`.

## Final ranking after verification

| Rank | Project | Verdict | Data a minor can get? | Crowded? | Main risk |
|---|---|---|---|---|---|
| **1** | **Methane super-emitter detection from satellites (MARS-S2L)** | Go with changes | Yes: open on Hugging Face, CC BY-NC-SA | No ISEF/STS finalist found; dataset authors list the gap as future work | ~100 GB dataset, so download a subset; Sentinel-2 only sees large plumes |
| 2 | Chagas screening from ECGs | Go with changes | Yes: CODE-15% and SaMi-Trop open on Zenodo, CC BY 4.0 | 111 challenge teams, but no ISEF projects found | 46 GB download; dataset-source shortcuts; hidden test set never released |
| 3 | Parkinson's vs. look-alike disorders (PADS) | Go with changes | Yes: open on PhysioNet, CC BY-NC-SA | One 2026 arXiv paper (likely leaky); close to the friend's topic | Only 28 essential-tremor patients; sex confounded; single site |
| 4 | Heart murmur on cheap stethoscopes (CirCor) | Go with changes | Yes: open, ODC-By | Yes: cross-dataset testing published Oct 2026; a Raspberry Pi murmur project already at ISEF | External datasets lack matching murmur labels |
| 5 | TB cough screening (CODA TB) | Weakest | Hard: Synapse is 18+ without a parent-signed addendum, plus identity validation (2–4 weeks) | A TB cough project won 1st in Global Health at ISEF 2024; 2026 paper already shows poor cross-site transfer | Only ~12–20 TB+ cases in some country folds |

## 1. Methane super-emitters (recommended)

**Impact (verified):**
- Methane caused about 30% of warming since pre-industrial times ([IEA Global Methane Tracker 2025](https://www.iea.org/reports/global-methane-tracker-2025)).
- Fossil fuels emit 124 Mt/yr, and about 70% of that can be cut with existing technology ([IEA GMT 2026](https://iea.blob.core.windows.net/assets/8a2639fd-7883-4fe7-bbe7-4f97bc39e2ff/GlobalMethaneTracker2026.pdf)).
- Ultra-emitters make up 8–12% of oil and gas methane (Lauvaux et al., *Science* 2022).
- Over 100 years, methane traps 29.8 times as much heat as CO₂ (IPCC AR6).

**Data:**
- [MARS-S2L](https://huggingface.co/datasets/UNEP-IMEO/MARS-S2L) from the UN Environment Programme's methane observatory has 87,929 Sentinel-2/Landsat image chips and 5,534 verified plumes.
- The plumes come from 1,315 sites in 12 regions, and each chip carries country, region and site fields.
- It ships as GeoTIFFs, so Earth Engine isn't needed. No age rule was found.

**Gap:**
- The [MARS-S2L paper](https://arxiv.org/html/2511.21777) splits its data by year, not by region.
- False-alarm rates vary by region, up to 0.15 in Syria.
- The paper lists foundation models and per-region thresholds as future work.

**Research question:**
> On an oil/gas region the detector never saw, how far does its false-alarm rate drift? Can a Prithvi-EO-2.0 encoder plus per-region threshold recalibration on plume-free background images (no new labels) hold false alarms at 5% without losing recall, compared with a U-Net trained from scratch, across leave-one-region-out folds?

**ML work:**
- Transfer learning from a NASA/IBM satellite foundation model (Prithvi) vs. a U-Net trained from scratch
- Leave-one-region-out cross-validation
- Calibrating false alarms using only background images

**Pitfalls:**
- Split by site as well as region, or the same site leaks across years.
- Only ~6% of chips contain a plume, so report the false-alarm rate at fixed recall, not accuracy.
- Prithvi expects band B8A but the dataset has B08.
- Data is thin for Russia, China, Australia and Argentina.

**Wording:** say "super-emitter detection," not "leak detection." Sentinel-2 only detects large plumes, about 1–2 t/h over desert and 5–12 t/h over mixed ground ([Gorroño 2023](https://amt.copernicus.org/articles/16/89/2023/)).

## 2. Chagas from ECGs

**Impact:**
- About 8 million people are infected and over 10,000 die each year, and up to a third develop heart disease ([WHO 2026](https://www.who.int/news-room/fact-sheets/detail/chagas-disease-(american-trypanosomiasis))).
- PAHO: 70% are unaware they're infected, and fewer than 10% get a timely diagnosis.

**Data:**
- CODE-15% has 345,779 ECGs from 233,770 patients (46 GB) and is open on [Zenodo](https://zenodo.org/records/4916206).
- SaMi-Trop has 1,631 blood-test-confirmed positives ([Zenodo](https://zenodo.org/records/4905618)).

**State of the art:**
- The 2025 PhysioNet Challenge winner found 32.3% of positives in its top 5% of ranked ECGs ([results](https://moody-challenge.physionet.org/2025/results/challenge_2025_results.tsv)).
- Methods for learning from wrong labels are already well covered.

**Research question:**
> Once dataset-source shortcuts are removed (Brazil-only data, matched sampling rate, patient-grouped CV), how much Chagas signal remains in a single smartwatch-style Lead I vs. 12 leads? Does noisy-label correction anchored on confirmed SaMi-Trop cases help?

Secondary output: cost per case found when the top 5% by ECG get a rapid test.

## 3. Parkinson's vs. look-alikes (PADS)

**Impact:**
- 37% of patients referred with an essential-tremor diagnosis didn't have it, and Parkinson's was the most common true diagnosis ([Jain 2006](https://pubmed.ncbi.nlm.nih.gov/16908735/)).
- Clinical Parkinson's diagnosis is 80.6% accurate overall and 73.8% when made mainly by non-experts ([Rizzo 2016](https://pubmed.gov/26764028/)).

**Data:**
- 469 participants: 276 with Parkinson's, 79 healthy, and 114 with look-alike disorders, including 28 with essential tremor.
- Open on [PhysioNet](https://physionet.org/content/parkinsons-disease-smartwatch/1.0.0/).
- The original paper's best result for Parkinson's vs. look-alikes is 72.4% balanced accuracy (69.2% from the smartwatch alone).

**Research question:**
> What is the smallest set of tasks and wrists that matches the full 11-task protocol within 3 points? On that short protocol, do frozen time-series foundation models (MOMENT, Chronos, TimesFM) beat hand-built tremor features, overall and by sex?

**Pitfalls:**
- Exclude the `effect_of_alcohol_on_tremor` column, which leaks the label.
- Split folds by subject.

## 4. Heart murmur (CirCor)

**Impact:**
- About 55 million people live with rheumatic heart disease, and about 360,000 die each year ([WHO](https://www.who.int/news-room/fact-sheets/detail/rheumatic-heart-disease)).
- Across African countries the median is 0.17 pediatric cardiologists per million people, against a benchmark of 2 ([Zühlke et al.](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12504779/)).

**Why it dropped:**
- Testing on a second dataset was published in October 2026 ([Kutlu & Çolak](https://doi.org/10.3390/jcm15208058)).
- An ISEF Raspberry Pi murmur project already exists.

**Remaining gap:** whether confidence scores stay trustworthy (calibration) on new stethoscopes and populations, combined with a model small enough for a cheap device.

## 5. TB cough (CODA TB)

**Impact:** TB is the leading single-agent infectious killer. In 2025, 10.6 million people fell ill and 1.13 million died ([WHO fact sheet](https://www.who.int/news-room/fact-sheets/detail/tuberculosis)).

**Why it ranks last:**
- Access needs Synapse validation, and Synapse is 18+ without a parent-signed addendum.
- Only half the data has labels.
- A TB cough project won at ISEF 2024.
- A 2026 paper already showed that cough embeddings cluster by recording device rather than by TB status.
