# TB cough screening (CODA TB DREAM) – verification notes

Checked 2026-11-16. About 15 searches and fetches. Numbers marked (unverified) came from secondary summaries.

## Verdict: GO WITH CHANGES

The data is real, small enough for Colab and well documented. But two things change the plan:
1. Access is slower than for an open dataset, and age is a real hurdle (see section 1). Start the paperwork this week.
2. "Cough models don't generalize across sites" was published in 2026 (Sci Rep, Peru; Zhang et al. arXiv, Aug 2026). The project can't claim that finding as new. It has to ask *why* the drop happens, and whether foundation-model embeddings fix it, inside a leave-one-country-out design.

**Recommended research question:**
> Under leave-one-country-out validation on CODA, do HeAR cough embeddings add TB discrimination beyond a clinical-variable baseline, once the country and device signal is controlled for (measured by within-country AUROC and a country-identity probe)? And does any gain hold for women and for people with HIV?

## 1. Data access

Source: Huddart et al., dataset paper, PMC10996751 / Sci Data 2024, DOI 10.1038/s41597-024-03972-z. https://pmc.ncbi.nlm.nih.gov/articles/PMC10996751/ ; portal www.synapse.org/TBcough

- **Access terms:** users "must become Certified and Validated users of Synapse", "submit an Intended Data Use Statement and agree to the Terms of Use of the dataset". No fee and no separate committee approval is described.
- **Certified** means a 15-question quiz, about 15–20 minutes.
- **Validated** means all of the following (https://docs.synapse.org/synapse-docs/synapse-user-account-types):
  - a public ORCID with some profile content
  - a complete profile (full name, current affiliation, city/country)
  - the Synapse Pledge
  - ONE identity attestation document, dated within the past month: a letter on letterhead from a signing official (you "cannot serve as your own signing official"), a notarized letter, or a professional license. A school ID badge is NOT accepted.
- **Age:** "Synapse users must be age 18 or older in order to accept the Terms of Service and to register for an account." There is an exception for ages 13–17 "for limited purposes" if a parent or guardian files the **Child Minor Addendum** (https://docs.synapse.org/synapse-docs/synapse-governance ; https://www.sagebase.org/trust-center).
  - So a minor CAN probably get access, but it needs a parent addendum, a validation letter (a school principal or science teacher on letterhead, or a notary), and an ORCID.
  - Budget 2–4 weeks.
  - Fallback: a mentor (an adult researcher) holds the access and the student works under the mentor's DUA. Check whether the DUA allows that.
  - Email Synapse/Sage ACT to confirm before committing.
- **Countries and counts (full set N=2,143; TB+ by microbiologic reference):**

  | Country | Participants | TB+ |
  |---|---|---|
  | India | 241 | 25 (10%) |
  | Madagascar | 234 | 103 (44%) |
  | Philippines | 388 | 40 (10%) |
  | South Africa | 275 | 52 (19%) |
  | Tanzania | 197 | 36 (18%) |
  | Uganda | 487 | 174 (36%) |
  | Vietnam | 321 | 122 (38%) |
  | **Total** | **2,143** | **553 (25.8%)** |

- **Splits:**
  - Training: 1,105 participants, 9,772 solicited coughs, plus 714,922 longitudinal coughs from 565 participants.
  - Held-out test: 1,038 participants, 9,062 coughs, labels withheld. Scoring was by Docker submission; check whether the queue is still open.
  - **So only about 1,105 people are usable locally.** That works out to roughly 10–15 TB+ per fold for India and the Philippines in a leave-one-country-out design, which means very wide CIs.
- **Clinical variables:** sex, age, height, weight, country, HIV (pos/neg/unknown), cough duration, prior TB, hemoptysis, heart rate, temperature, weight loss, fever, night sweats, smoking, Xpert results.
- **Alternative or extra datasets:**
  - TBscreen (Nairobi; Science Advances 2024), Zenodo 10431329. It is open but 395 GB and passive-cough heavy, so only a subset is practical. Some files were removed by consent. https://zenodo.org/records/10431329
  - Peru external set (303 adults, Lima): used in the Sci Rep 2026 paper. Availability not checked.
  - No open Zambia/CIDRZ cough dataset found.

## 2. Novelty

- **CODA TB DREAM results** (Yadav et al., OFID 2025, DOI 10.1093/ofid/ofaf572; preprint medRxiv 10.1101/2024.05.13.24306584):
  - 11 cough-only models: AUROC 0.69–0.74; best was 55.5% specificity at 80% sensitivity.
  - 6 cough+clinical models: AUROC 0.78–0.83; best was 73.8% specificity (95% CI 60.8–80.0) at 80% sensitivity.
  - The challenge target (≥80% sens / ≥60% spec) is weaker than WHO's triage TPP.
  - AUROC varied by country and was higher in males and in HIV-negative people. The fairness gap is already documented, so the project can't claim it as a finding; it should test whether the gap can be fixed.
- **External validation, Peru** (Sci Rep 2026, DOI 10.1038/s41598-026-50492-4, PubMed 42162050): the 11 CODA models scored AUROC 0.48–0.615 on 303 Lima adults, against 0.689–0.743 internally. The authors conclude the models generalize poorly. https://pubmed.ncbi.nlm.nih.gov/42162050/
- **Zhang, Teijeiro, Thevenot, Atienza** (arXiv 2608.25846, 26 Aug 2026), "Why ML-based cough models do not generalize": https://arxiv.org/abs/2608.25846
  - Three datasets (likely CODA, TBscreen and a Zambia set, per secondary summaries).
  - Within-dataset AUROC up to 0.755; external AUROC often below 0.6.
  - A clinical-only baseline transfers better (0.655–0.711).
  - Embeddings cluster by device and dataset, not by TB.
  - CODA predicted probability tracks country prevalence.
  - **No foundation models (HeAR) and no leave-one-country-out within CODA, per the abstract.**
- **HeAR** (Google, arXiv 2403.02522; HAI-DEF 2411.15128):
  - 313M two-second clips, MAE pretraining.
  - Claimed more robust to device shift.
  - Used for TB by Salcit/Swaasa.
  - No published HeAR + CODA leave-one-country-out result found.
- **Swaasa** (PMC10034902): single-site India; 90.4% sens / 84.7% spec. No cross-country test.
- **Gap left:**
  - Foundation embeddings (HeAR, plus general audio models such as BEATs/CLAP/PANNs) under leave-one-country-out within one protocol and device family.
  - A country-identity shortcut test.
  - Prevalence recalibration.
  - Subgroup gaps (sex, HIV) under country shift.
- **HS prior art:**
  - Nabulsi and Xu, "SCOMAE: Diagnosing TB from Cough Acoustics Using Supervised Contrastive Masked AutoEncoders". 1st place Global Health & Nutrition plus USAID award, Regeneron ISEF 2024 (USAID ISEF 2024 winners PDF). **Judges will have seen TB cough + MAE.**
  - Chandra Suda (Bentonville) TB cough ML app; claimed 94% sens / 87% spec on the primary dataset (Society for Science abstract 23822).
  - The new project must stand apart through generalization and fairness analysis, not raw accuracy.

## 3. Impact facts

- **WHO Global TB Report 2025 (2024 data;** https://www.who.int/news/item/12-11-2025-global-gains-in-tuberculosis-response-endangered-by-funding-challenges**):**
  - 10.7 million fell ill and "over 1.2 million" died (1.23M per secondary sources).
  - 8.3 million were newly diagnosed and treated, about 78% of those who fell ill, which implies a **gap of about 2.4 million** missed or unreported.
  - Rapid-test coverage was 54%, up from 48%.
- **WHO fact sheet dated 12 Nov 2026 (2025 data, Global TB Report 2026;** https://www.who.int/news-room/fact-sheets/detail/tuberculosis**):**
  - 10.6 million fell ill and 1.13 million died (including 137,000 people with HIV).
  - "TB is the world's leading cause of death from a single infectious agent and ranks 13th among all causes of death."
  - **Use the 2026 report numbers for ISEF 2027.** Pull the notified-cases figure from the 2026 report itself.
- **WHO TPP:**
  - The original community triage TPP (2014): minimum sensitivity >90% and specificity >70%; optimal >95% and >80% (https://www.who.int/tools/target-product-profile-database/item/defining-the-needs-for-next-generation-assays-for-tuberculosis-tuberculosis-diagnostic-find-5074 ; PMC7113842).
  - WHO released new **screening-test TPPs on 13 Aug 2025** with three categories: a single-step high-sens/high-spec test, a high-sens test in a two-step process, and a moderate-sens/high-spec test for hard-to-reach settings. The exact thresholds were not verified; read the WHO PDF. https://www.who.int/news/item/13-08-2025-who-releases-new-target-product-profiles-for-tuberculosis-screening-tests
  - No CODA model meets 90/70.

## 4. Feasibility (3 months, Colab)

- **Format:** WAV, about 0.5 s per cough fragment, captured by the Hyfe app on smartphones (phone models listed in Supplement 1). The solicited training set is about 0.43 GB, which fits Colab easily. The longitudinal set is 31.6 GB; skip it or subsample.
- **Model fit:** HeAR takes 2 s clips, so the 0.5 s coughs need padding. Check how HeAR handles that and how the HAI-DEF license is applied. Frozen embeddings plus logistic regression is cheap.
- **Pitfalls:**
  1. Access delay, especially for a minor. This is the critical path.
  2. Only the training half has labels, so leave-one-country-out folds are small (India/Philippines about 12–20 TB+), CIs are wide and a bootstrap is needed.
  3. Country confounds prevalence (10–44%), device and site, so pooled AUROC rewards guessing the country. Report within-country AUROC and run a country-ID probe.
  4. Aggregate many coughs per person and split at the participant level only.
  5. HIV-unknown and small HIV+ counts per country make the fairness estimates noisy.
  6. The clinical baseline may beat the audio model. That is a valid result; frame it in advance.
- **Timeline:**
  - Weeks 0–3: access.
  - Weeks 2–5: pipeline plus baselines.
  - Weeks 5–9: leave-one-country-out for HeAR and other encoders.
  - Weeks 9–12: fairness work, write-up.
