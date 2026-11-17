# Methane plume detection (Sentinel-2): project verification

Checked 2026-11-16. About 15 web searches and fetches. Numbers marked "unverified" come from summaries or from memory, not from a primary page I opened.

## 1. Data and labels

| Dataset | Sensor | Size / labels | Regions | License / access | Leave-region-out? |
|---|---|---|---|---|---|
| **MARS-S2L** (UNEP-IMEO), https://huggingface.co/datasets/UNEP-IMEO/MARS-S2L | Sentinel-2 L1C (B02,B03,B04,B08,B11,B12) + Landsat 8/9 TOA, 200x200 px GeoTIFF | ~87,929 images, 5,534 verified plumes, 1,315 emitter sites, ~100 GB including models | 12 geographic regions; metadata has `country`, `case_study`, `location_name`, `id_location`, `lat/lon`, `offshore`, `sector` | CC BY-NC-SA 4.0; open `hf download`, no gating seen | **Yes.** Group by country/region. Official split is temporal (2024 test), and only some test sites are unseen |
| **CH4Net** (Vaughan et al., AMT 2024), https://amt.copernicus.org/articles/17/2583/2024/ ; data at https://huggingface.co/av555 (av555/ch4net) | Sentinel-2 | 925 hand-annotated plume masks | 23 super-emitter sites, all in Turkmenistan | open (license not confirmed) | No. One region. Useful as an extra test domain or for pretraining |
| **STARCOP** (Ruzicka et al., Sci. Rep. 2023), https://zenodo.org/records/7863343 ; models at https://huggingface.co/isp-uv-es/starcop | AVIRIS-NG (+ simulated WV-3); zero-shot EMIT tests | airborne scenes, split by difficulty | mostly US (Permian etc.) | models CC BY-NC 4.0; Zenodo license not confirmed | Weak. Different sensor |
| **Carbon Mapper**, https://data.carbonmapper.org | AVIRIS-3, Tanager-1, EMIT | plume catalog (point list + images) | global | Jan 2026 ToS: limited, revocable, non-commercial license (https://carbonmapper.org/terms); account needed for API | Labels only. You would have to pair them with Sentinel-2 yourself |
| IMEO MARS / Eye on Methane | — | MARS-S2L is the public ML release of it | — | — | — |
| Orbio | Sentinel-2 commercial | no open labeled dataset found | — | — | — |

**Bottom line.** MARS-S2L makes a leave-region-out split possible (12 regions, country and site IDs). Coverage is skewed toward arid regions (Turkmenistan, Algeria, Middle East, Permian). There are few verified plumes from Russia, China, Australia or Argentina, so some held-out folds will be tiny. Use folds of countries grouped by region, and report the n per fold.

## 2. Novelty (2024–2026)

- **MARS-S2L paper**, arXiv 2511.21777 (v3, 24 Apr 2026), https://arxiv.org/html/2511.21777. U-Net; test year 2024. Unseen sites: recall 0.78 / FPR 0.08, against seen sites 0.79 / 0.07. Per-region FPR goes up to 0.153 in Syria and 0.11 in Venezuela. Threshold 0.98 gives FPR 0.01 but recall 0.58. **They did not hold out whole regions.** Their future work lists foundation models and *per-site/region threshold tuning*. That is exactly this gap.
- **CH4Net** (AMT 2024): temporal split within Turkmenistan only; 84% detection.
- **Deep transfer learning for O&G super-emitters**, ACP 25:4035 (2025), https://acp.copernicus.org/articles/25/4035/2025/. Cross-region transfer gives macro-F1 about 0.78 and finds plain CNNs degrade outside their training regions. **This is the closest prior work. Read it and position against it.**
- **AttMetNet**, arXiv 2512.02751: attention U-Net trained on 1,656 IMEO events. Architecture-focused.
- **Nature Comms 2024** (s41467-024-47754-y): synthetic-plume training with separated regions.
- **ESA AI4CH4** (Jun 2026), https://eo4society.esa.int/2026/06/09/tracking-methane-emissions-an-end-to-end-framework-using-eo-data-and-ai-foundation-models/: SAM plus vision-language models for plumes. Not a leave-region-out FPR study.
- **Gap remaining:** I found no paper doing *leave-region-out* evaluation with *calibrated false-alarm rates* (conformal or background-based thresholds) that also compares an EO foundation model (Prithvi-EO-2.0, whose 6 HLS bands map almost 1:1 to the MARS-S2L S2 bands) against a U-Net trained from scratch.
- **High-school projects:** I found no ISEF or Regeneron STS methane-satellite-ML finalist (search was not exhaustive; check the ISEF abstracts database). Related: a 2023 Australian SpaceBase Challenge student project on Sentinel-2 methane. STS 2024 had satellite ML for NO2, wildfire and logging.

## 3. Impact facts

- **Warming share:** methane accounts for about 30% of the rise in global temperature since the Industrial Revolution (IEA Global Methane Tracker 2025, https://www.iea.org/reports/global-methane-tracker-2025).
- **GWP:** IPCC AR6 WG1 Table 7.15 gives fossil CH4 GWP100 = 29.8, non-fossil 27.0 (confirmed via Muñoz 2024 ERL citing Forster et al. 2021). GWP20 is about 82.5 fossil / 80.8 non-fossil, which I did **not** confirm against a primary source. Check AR6 Ch.7 before citing it.
- **Fossil fuel methane:** 124 Mt/yr in 2025, split into oil 45, coal 43, gas 36 Mt (IEA GMT 2026, https://iea.blob.core.windows.net/assets/8a2639fd-7883-4fe7-bbe7-4f97bc39e2ff/GlobalMethaneTracker2026.pdf). Oil + gas = ~81 Mt. The energy sector (including bioenergy at 20 Mt) is >35% of anthropogenic CH4. Fossil fuels are "nearly one-third".
- **Abatable:** about 70% of fossil methane (~85 Mt) can be cut with existing technology, including three-quarters of oil and gas emissions (IEA GMT 2026). Satellites detected >5 Mt from very large O&G events in 2025.
- **Super-emitters:** ultra-emitters seen by TROPOMI = 8–12% (~8 Mt/yr) of global O&G production methane (Lauvaux et al., Science 375:557, 2022, doi:10.1126/science.abj4351).
- **Global Methane Pledge:** at least 30% below 2020 levels by 2030; ≥0.2 °C avoided warming by 2050 (GMP). About 160 governments signed, covering >60% of methane emissions (NewClimate, Jul 2026). The 2024 GMP showcase said 155 countries + EU. Current policies cut O&G methane only about 20% by 2030 (IEA).
- UNEP Global Methane Assessment "~0.5 °C" figure: **not verified** in this pass.

## 4. Feasibility

- **Sensitivity:** Sentinel-2 detects only large plumes. Detection limits are about 1–2 t/h over homogeneous desert and about 5–12 t/h over heterogeneous scenes such as the Permian (Gorroño et al., AMT 16:89, 2023, https://amt.copernicus.org/articles/16/89/2023/; Varon 2021 ~2 t/h). MARS-S2L gives 90% POD at 2.46 t/h for S2 and 2.18 t/h for Landsat, and notes this varies a lot by basin. So frame the project as **super-emitter detection**, not leak detection. The basin dependence is itself the research question.
- **Compute/data:** 200x200 chips, about 100 GB total. Pull a subset to Colab or Drive (S2 only, or per-region shards). A U-Net or Prithvi-EO-2.0-300M fine-tune on a few thousand chips fits a T4/L4. Leave-region-out folds × 2–3 models × a few seeds is fine in 3 months.
- **Earth Engine:** not needed. MARS-S2L ships GeoTIFFs. GEE noncommercial tiers are "Community" for students (https://developers.google.com/earth-engine/guides/noncommercial_tiers); I found no explicit 18+ rule, but it needs a Google Cloud project and ToS acceptance. A minor should have a parent or teacher own the project, or skip GEE. Planetary Computer / AWS S2 COGs are an alternative for any extra scenes.
- **Pitfalls:**
  1. Site leakage: the same `id_location` appears across years. Group by region/country *and* site.
  2. Label noise: negatives are "no verified plume", which is not proof of no emission.
  3. Class imbalance: ~6% positive. Report FPR at fixed recall and PR-AUC, not accuracy.
  4. Tiny folds for under-sampled regions.
  5. Clouds and bright or heterogeneous surfaces create false alarms (offshore, Venezuela).
  6. Prithvi expects HLS B8A, while MARS-S2L has B08. Minor band mismatch; document it.
  7. CC BY-NC-SA is fine for a fair; credit UNEP-IMEO.
  8. Don't try to reimplement a methane retrieval (MBMP) from scratch if MARS-S2L already provides inputs. Check what derived layers the dataset ships.

## 5. Verdict: GO WITH CHANGES

Changes from the candidate idea:
- Use MARS-S2L as the backbone dataset, not CH4Net, because CH4Net covers one region.
- Drop EMIT/STARCOP from the core; at most use them as a stretch goal.
- Pitch "super-emitter detection".
- Make calibration under region shift the headline contribution, not raw accuracy.
- Position against ACP 2025 transfer-learning and MARS-S2L's own unseen-site results.

**Recommended research question:** When a Sentinel-2 methane super-emitter detector is applied to an oil/gas region it never saw in training, how far does its false-alarm rate drift from the nominal rate set on training regions? And can an EO foundation-model encoder (Prithvi-EO-2.0), combined with label-free per-region threshold recalibration on plume-free background scenes, hold FPR at a 5% target while keeping recall, compared with a U-Net trained from scratch, across leave-one-region-out folds of MARS-S2L?
