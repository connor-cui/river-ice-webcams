# Project scoring matrix

The candidates from the research report "Novel conference research project ideas", scored 1–5 on eight criteria. The scores are judgment calls based on the research notes. They are not measured values. Ideas with weak real-world stakes, or ones that sound niche to judges and admissions readers, were cut (see the end of this file).

## Criteria and weights

| Criterion | Weight | What a 5 means |
|---|---|---|
| Idea quality | 15 | Serious real-world stakes, with a clear user (an agency, clinicians, patients) |
| Novelty | 15 | A gap named in 2024–2026 papers that nobody has filled, with little student competition |
| Award potential | 15 | Strong fit for an ISEF category, STS or JSHS, and matches what recent winners did |
| Technical depth | 15 | Real ML beyond a single model fit: transfer learning, foundation models, domain shift, label noise, uncertainty |
| Conference fit | 10 | An active, well-matched ML or domain workshop where it would be competitive |
| Venue availability | 10 | Deadlines you can still meet in 2027, with no ban on high schoolers |
| College-app signal | 10 | Reads as legitimate and serious, with a released artifact and an easy story |
| Feasibility | 10 | Data a minor can open, runs on Colab, done in 2–4 months, gives you a head start |

Score = 3 × (Quality + Novelty + Awards + Tech) + 2 × (Conf + Venues + College + Feasibility). The maximum is 100.

## Scores

| Rank | Project | Qual | Nov | Award | Tech | Conf | Venues | College | Feas | **Score** |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | River ice from gage webcams at unseen sites (current project) | 4 | 5 | 5 | 4 | 4 | 5 | 4 | 5 | **90** |
| 2 | Cross-site streamflow + dry-channel detection from the same cameras | 4 | 5 | 4 | 5 | 5 | 3 | 4 | 3 | **84** |
| 3 | Methane plumes on Sentinel-2, testing on unseen oil/gas basins | 5 | 4 | 4 | 4 | 5 | 4 | 5 | 2 | **83** |
| 4 | Parkinson's vs. look-alike disorders from a smartwatch (PADS) | 5 | 3 | 4 | 4 | 4 | 4 | 5 | 4 | **82** |
| 5 | TB cough screening tested on a held-out country (CODA TB) | 5 | 3 | 4 | 4 | 4 | 4 | 5 | 3 | **80** |
| 6 | ECG foundation models across countries, 12 leads down to 1 | 4 | 3 | 3 | 5 | 5 | 4 | 4 | 4 | **79** |
| 7 | Heart-murmur detection transferred to a new dataset, edge-sized model | 4 | 3 | 4 | 4 | 4 | 4 | 4 | 5 | **79** |
| 8 | Chagas screening from ECG with weak self-reported labels | 4 | 4 | 4 | 4 | 4 | 3 | 4 | 4 | **78** |
| 9 | EEG foundation models vs. simple baselines for Parkinson's | 4 | 4 | 3 | 5 | 4 | 4 | 4 | 3 | **78** |
| 10 | PurpleAir sensor calibration at unseen sites and during smoke | 4 | 4 | 4 | 3 | 4 | 4 | 4 | 4 | **77** |
| 11 | Hourly NO₂ from NASA TEMPO with whole cities held out | 4 | 4 | 4 | 3 | 4 | 4 | 4 | 3 | **75** |
| 12 | Wildfire next-day spread | 5 | 2 | 4 | 4 | 3 | 4 | 5 | 3 | **75** |
| 13 | Retinal photos: phone camera vs. clinic camera (BRSET→mBRSET) | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 1 | **74** |
| 14 | Skin-tone fairness audit of dermatology models (DDI) | 4 | 3 | 4 | 4 | 4 | 4 | 4 | 2 | **73** |
| 15 | Sidewalk accessibility mapping in a new city (Project Sidewalk) | 4 | 3 | 3 | 4 | 4 | 3 | 4 | 4 | **72** |
| 16 | Earthquake detectors (SeisBench) on unseen US networks | 3 | 4 | 3 | 3 | 3 | 4 | 3 | 5 | **69** |
| 17 | Depression from phone/wearable data across study years (GLOBEM) | 4 | 3 | 3 | 4 | 4 | 4 | 4 | 1 | **68** |

## The ML and coding behind each project

| Rank | Project | Core ML / coding work | Best conferences |
|---|---|---|---|
| 1 | River ice | Transfer learning: frozen DINOv2/CLIP probes vs. a fine-tuned CNN; domain generalization to unseen sites; confident-learning label-noise audit; physics-feature fusion (freezing degree days); site-bootstrap confidence intervals | ISEF EAEV, AGU Bright STaRS, CCAI @ ICLR/NeurIPS, JSHS, STS |
| 2 | Streamflow | Siamese/pairwise ranking network; domain generalization; few-shot adaptation (how many labels a new site needs); uncertainty calibration; camera-shift detection | CCAI, AGU, ISEF 2028, STS 2028 |
| 3 | Methane | Multispectral segmentation (U-Net vs. geospatial foundation models like Prithvi); leave-basin-out testing; false-alarm calibration; Google Earth Engine pipelines | CCAI, AGU, ISEF EAEV |
| 4 | PADS Parkinson's | Multichannel IMU time series; frozen time-series foundation encoders vs. handcrafted features; task ablation; subject-wise cross-validation; subgroup analysis by sex | ML4H, Time Series for Health, ISEF TMED/CBIO |
| 5 | TB cough | Audio spectrogram CNNs, transfer from pretrained audio models (e.g. HeAR, PANNs); leave-one-country-out; fairness by sex/HIV status | ML4H, ISEF TMED |
| 6 | ECG foundation models | Fine-tuning vs. linear probes on ECG foundation models; cross-dataset generalization; lead-reduction ablation; from-scratch 1D CNN baseline | ML4H, Computing in Cardiology |
| 7 | Heart murmur | Audio CNN; cross-dataset transfer; probability calibration; quantization/pruning for edge devices | Computing in Cardiology, ISEF EBED |
| 8 | Chagas | Learning with noisy labels (co-teaching, loss correction); 1D CNN/transformer on ECG | Computing in Cardiology, ML4H |
| 9 | EEG Parkinson's | EEG foundation models (e.g. LaBraM) vs. small CNNs; leave-subject-out and cross-dataset testing | ML4H, ISEF CBIO |
| 10 | PurpleAir | Gradient boosting/neural calibration; spatial holdout; distribution shift during smoke events | AGU, CCAI |
| 11 | TEMPO NO₂ | Spatiotemporal regression (GBMs, possibly graph networks); leave-city-out; satellite data processing | AGU, CCAI |
| 12 | Wildfire spread | Spatiotemporal segmentation (ConvLSTM/U-Net); metric sensitivity analysis | CCAI, ISEF EAEV |
| 13 | Retinal camera shift | Domain adaptation between camera types; retinal foundation models (RETFound) | MICCAI workshops, ML4H |
| 14 | Dermatology fairness | Foundation-model probes; subgroup metrics; cheap debiasing (reweighting, augmentation) | MICCAI FAIMI, ML4H |
| 15 | Sidewalks | Image classification of street views; cross-city transfer | ACM ASSETS posters, CCAI |
| 16 | Earthquakes | Inference with pretrained pickers (PhaseNet, EQTransformer); signal processing; little training | AGU, SSA |
| 17 | GLOBEM depression | Multimodal time series; domain generalization across years | ML4H |

## Removed ideas

These were cut because their stakes are weak or hard to explain, they sound niche, or they have no usable data:

- Bird-sound models under recorder-site shift
- Satellite-image foundation-model comparison (a benchmark with no clear user)
- Metric audit of AI weather models (too abstract)
- PPG pulse models under motion (a technical tweak, weak story)
- HVAC fault detection in buildings
- Leakage audit of Parkinson's voice results (critiques others' work, builds nothing)
- Smartphone anemia screening (no open data)
- TESS light-curve anomaly detection (crowded at the student level)

## Notes

- Only #1 starts with a working pipeline. Everything from #3 down starts from zero three months before regional fairs. That matters more than the few points between #2 and #5.
- #3 (methane) scored high on stakes, but labeled plume data and the Earth Engine setup were not checked in depth. Verify that data before choosing it.
- Feasibility scores of 1–2 mean the data needs credentials or agreements (PhysioNet credentialing, a Stanford agreement) that may not be open to a minor.
- The ISEF form-timing and AI-disclosure issues in the main report apply to whichever project you choose.

## Impact-first ranking (current)

The student wants a project with clear, obvious human or community impact, even if others work in the same area. River ice and the streamflow follow-up were dropped: their benefit (cleaner streamflow records) is real but too indirect. In this ranking, "Quality" is rescored as **human impact**, and the weights change to put it first.

| Criterion | Weight |
|---|---|
| Human impact | 25 |
| Award potential | 15 |
| Technical depth | 15 |
| Novelty | 10 |
| Conference fit | 10 |
| College-app signal | 10 |
| Feasibility | 10 |
| Venue availability | 5 |

Score = 5 × Impact + 3 × (Award + Tech) + 2 × (Novelty + Conf + College + Feas) + 1 × Venues. The maximum is 100.

| Rank | Project | Impact | Nov | Award | Tech | Conf | Venues | College | Feas | **Score** |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Heart-murmur detection on cheap stethoscopes (CirCor, children in Brazil) | 5 | 3 | 4 | 4 | 4 | 4 | 4 | 5 | **85** |
| 2 | Parkinson's vs. look-alike disorders from a smartwatch (PADS) | 5 | 3 | 4 | 4 | 4 | 4 | 5 | 4 | **85** |
| 3 | Methane leaks from satellites, tested on unseen oil/gas basins | 5 | 4 | 4 | 4 | 5 | 4 | 5 | 2 | **85** |
| 4 | Chagas screening from ECGs with unreliable labels | 5 | 4 | 4 | 4 | 4 | 3 | 4 | 4 | **84** |
| 5 | TB cough screening tested on a country left out | 5 | 3 | 4 | 4 | 4 | 4 | 5 | 3 | **83** |
| 6 | Retinal screening with phone cameras vs. clinic cameras | 5 | 4 | 4 | 4 | 4 | 4 | 4 | 1 | **79** |
| 7 | Wildfire next-day spread | 5 | 2 | 4 | 4 | 3 | 4 | 5 | 3 | **79** |
| 8 | PurpleAir smoke-sensor calibration for communities | 4 | 4 | 4 | 3 | 4 | 4 | 4 | 4 | **77** |
| 9 | Hourly NO₂ in unmonitored neighborhoods (TEMPO) | 4 | 4 | 4 | 3 | 4 | 4 | 4 | 3 | **75** |
| 10 | ECG AI tested across countries | 3 | 3 | 3 | 5 | 5 | 4 | 4 | 4 | **75** |
| 11 | Skin-tone fairness in skin-disease AI | 4 | 3 | 4 | 4 | 4 | 4 | 4 | 2 | **74** |
| 12 | Sidewalk accessibility for wheelchair users | 4 | 3 | 3 | 4 | 4 | 3 | 4 | 4 | **74** |
| 13 | EEG AI for Parkinson's | 3 | 4 | 3 | 5 | 4 | 4 | 4 | 3 | **73** |
| 14 | Earthquake detection on unseen networks | 4 | 4 | 3 | 3 | 3 | 4 | 3 | 5 | **72** |
| 15 | Depression from phone and wearable data | 4 | 3 | 3 | 4 | 4 | 4 | 4 | 1 | **69** |

The top five are within two points of each other. Choose among them by data access and personal interest, not by score. The disease-burden facts behind the impact scores (TB deaths, Chagas underdiagnosis, essential-tremor misdiagnosis) come from general knowledge and still need checking against WHO and published sources.
