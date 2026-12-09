# Operational ("product-grade") readiness for an environmental-monitoring ML tool, mapped to the river-ice camera classifier

Scope note for the report writer: the project facts below (BA 0.941 on 39 unseen gages, calibration, conformal set, review flag, HMM daily record, laptop-only scripts, website without the model) come from the brief, not from web sources. A quick look at the project folder (`D:/Connor's_Drive/ml-final project`) found a `.git` folder, `tests/` (test_core.py, test_depth_phenology.py, test_v1_uncertainty.py), `requirements-lock.txt`, `docs/model_card_v1.md` and saved `.joblib` model files under `models/`. I did not open them, so how good they are is not checked. Statuses below use those facts plus the brief.

## Q1. Readiness frameworks (MLTRL, NASA TRL, NOAA R2O and AI strategy, ML Test Score, Sculley) and where this tool sits

### Takeaway
On every framework the tool is a validated research prototype, not an operational system: about MLTRL 4 (proof of concept on real data), NOAA RL 4-5, NASA TRL 4-5, and an ML Test Score of 0 ("more of a research project"), because the score is the minimum across four sections and the monitoring section is empty when nothing runs live. To go up, the tool first needs a named user and agreed requirements (MLTRL 5 / NOAA transition plan), then a pipeline that runs on live HIVIS images with monitoring.

### Cited Findings

**MLTRL (Lavin et al. 2022)**
- Citation: Lavin A. et al., "Technology readiness levels for machine learning systems," *Nature Communications* 13:6039 (2022), doi:10.1038/s41467-022-33128-9 — [PMC9585100](https://pmc.ncbi.nlm.nih.gov/articles/PMC9585100); preprint [arXiv:2101.03989](https://arxiv.org/abs/2101.03989)
- Levels 0-9: 0 First principles; 1 Goal-oriented research; 2 Proof of Principle; 3 System development; 4 Proof of Concept; 5 ML "capability"; 6 Application development; 7 Integrations; 8 Mission-ready; 9 Deployment — [PMC9585100](https://pmc.ncbi.nlm.nih.gov/articles/PMC9585100)
- Level 2 graduation: analyses must be "well-documented and reproducible"; Level 3: code must reach "prototype-caliber" with tests and documentation, and reviewers check software practices and version control — [PMC9585100](https://pmc.ncbi.nlm.nih.gov/articles/PMC9585100)
- Level 4 gate: "Demonstrate the utility towards one or more practical applications"; needs real, representative data; review checks data quality, validity, availability, security/privacy — [PMC9585100](https://pmc.ncbi.nlm.nih.gov/articles/PMC9585100)
- Level 5: product requirements drafted and agreed with stakeholders; "Graduation from Level 5 should be difficult" — [PMC9585100](https://pmc.ncbi.nlm.nih.gov/articles/PMC9585100)
- Level 6: "product-caliber" code; gate covers SLA/SLO requirements, data-pipeline specs, an ethics revisit, robustness to distribution change between development and deployment — [PMC9585100](https://pmc.ncbi.nlm.nih.gov/articles/PMC9585100)
- Level 7: integration into production; critical-scenario and data-slice tests, a "golden dataset," metamorphic and data-intervention tests; the paper suggests the ML Test Score rubric as the scorecard — [PMC9585100](https://pmc.ncbi.nlm.nih.gov/articles/PMC9585100)
- Level 8: shadow, canary, A/B, blue/green tests; "mechanisms for automatically logging data distributions alongside model performance once deployed"; decision is "go or no-go for deployment" — [PMC9585100](https://pmc.ncbi.nlm.nih.gov/articles/PMC9585100)
- Level 9: maintenance; "Monitoring for data quality, concept drift, and data drift is crucial"; recurring reviews can send the system back down a level ("switchbacks") — [PMC9585100](https://pmc.ncbi.nlm.nih.gov/articles/PMC9585100)
- "The TRL of the system is the lowest level of its constituent parts"; TRL Cards document each level, with ethics reported at all stages; datasets and models should be versioned (semantic versioning, datasheets) from Level 1 — [PMC9585100](https://pmc.ncbi.nlm.nih.gov/articles/PMC9585100)
- MLTRL is framed as a lighter version of NASA's process, which the authors call overkill for most ML work — [arXiv:2101.03989](https://arxiv.org/abs/2101.03989)

**NASA TRL**
- TRL 4: several components tested together; TRL 5: breadboard testing in as-realistic-as-possible conditions; TRL 6: fully working prototype; TRL 7: prototype demonstrated in the operating environment; TRL 8: "flight qualified"; TRL 9: "flight proven" — [NASA](https://www.nasa.gov/directorates/somd/space-communications-navigation-program/technology-readiness-levels/)

**NOAA R2O (NAO 216-105B) and NOAA AI Strategy**
- NOAA Readiness Levels: RL4 "Successful evaluation ... in a laboratory"; RL5 "... in relevant environment"; RL6 "Demonstration of a prototype ... in relevant or test environment"; RL7 "Prototype ... demonstrated in an operational or other relevant environment"; RL8 "Finalized ... tested, and shown to operate or function as expected"; RL9 "deployed and used routinely" — [NOAA NAO 216-105B](https://noaa.gov/node/6165)
- "Operations" means mission activities that are sustained, systematic, reliable and robust, backed by an institutional commitment to deliver specified products — [NAO 216-105B](https://noaa.gov/node/6165)
- Transition plans are recommended beyond RL4. They must contain activities, milestones, success/acceptance criteria, funding including future operating costs, named researchers, operators and end users, a communication mechanism, and an update process. RL8 requires operator/user approval — [NAO 216-105B](https://noaa.gov/node/6165); procedural [Handbook (2017)](https://sciencecouncil.noaa.gov/wp-content/uploads/2022/07/Handbook_NAO216-105B_03-21-17-1.pdf)
- NOAA Weather Program Office: transition plans grow more detailed, with more involvement from the operator, as readiness rises — [WPO 3-phase best practices v2.0](https://wpo.noaa.gov/wp-content/uploads/2024/07/Best-Practices-for-a-3-Phase-Framework-of-Transition-Plans_Version-2.0.pdf)
- NOAA AI Strategy (Feb 2020), Goal 3 "Accelerate the Transition of AI Research to Applications": Obj 3.1 funds R2O for AI research that "shows improved skill, performance, and computational and cost efficiency"; Obj 3.3 calls for annually updated guidelines on "training data, training practices, and evaluation of model performance to ensure the integrity, reliability, and credibility" of AI products; Obj 2.4 uses testbeds and proving grounds for "pre-operational evaluation" — [NOAA AI Strategy PDF](https://repository.library.noaa.gov/view/noaa/56880/noaa_56880_DS1.pdf)

**ML Test Score (Breck et al. 2017)**
- Breck, Cai, Nielsen, Salib, Sculley, "The ML Test Score: A Rubric for ML Production Readiness and Technical Debt Reduction," IEEE Big Data 2017; 28 tests drawn from 36 production systems — [Google Research](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/); [PDF](https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/aad9f93b86b7addfea4c419b9100c6cdd26cacea.pdf)
- Four sections of 7 tests. Data: schema of feature expectations, all features useful, feature cost, meta-requirements, privacy controls, new features quick to add, feature code tested. Model: spec reviewed, offline metrics correlate with real impact, hyperparameters tuned, staleness impact known, simpler model not better, quality sufficient on all important slices, inclusion tested. Infra: reproducible training, unit-tested model spec, integration-tested pipeline, quality validated before serving, debuggable, canaried, can roll back. Monitor: dependency-change notification, data invariants hold, no training/serving skew, models not too stale, numerically stable, no compute regressions, no prediction-quality regression — [PDF](https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/aad9f93b86b7addfea4c419b9100c6cdd26cacea.pdf)
- Scoring: 0.5 point per test run manually with documented results, 1 point if automated and repeated; sum per section; final score = minimum of the four. Bands: 0 "More of a research project than a productionized system"; (0,1] serious reliability holes possible; (1,2] first pass at productionization; (2,3] reasonably tested; (3,5] suitable for mission-critical; >5 exceptional — [PDF](https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/aad9f93b86b7addfea4c419b9100c6cdd26cacea.pdf)
- Model 6 suggests release thresholds per slice (e.g., error for slice x < 5%); Infra 7 says rollback should be practiced when nothing is on fire; Monitor 7 notes labels are often late, so you check prediction bias/calibration and use periodic human labels of logged inputs — [PDF](https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/aad9f93b86b7addfea4c419b9100c6cdd26cacea.pdf)

**Hidden technical debt (Sculley et al. 2015)**
- Sculley et al., "Hidden Technical Debt in Machine Learning Systems," NIPS 28 (2015): ML systems carry large ongoing maintenance costs. Named risk factors include boundary erosion, entanglement, hidden feedback loops, undeclared consumers, data dependencies, configuration issues, changes in the external world, and system-level anti-patterns — [NeurIPS proceedings](https://papers.nips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html)

### Inferences
- **MLTRL ~4.** Level 4 fits: utility is shown on real, representative data (39 unseen gages). Level 3 is likely met too, since the project has git, tests, a lockfile and a model card. Level 5 is not met: no stakeholder-agreed product requirements, and no USGS or other operator has said what accuracy, latency or coverage it needs. The website does not run the model, so it does not add an integrated component. Under the lowest-component rule, the system stays at 4.
- **NOAA RL 4-5.** Evaluation on held-out historical HIVIS images from unseen gages is arguably a "relevant environment" (RL5). RL6-7 would need a prototype running on live images in a test or operational setting.
- **NASA TRL 4-5,** for the same reasons. TRL 6 would mean a working end-to-end prototype on the live feed.
- **ML Test Score = 0** under the minimum rule. Several Data, Model and Infra tests are probably half-met by hand (slice evaluation by gage, simpler-baseline comparison, reproducible training, a held-out validation gate). The Monitor section scores zero because nothing serves predictions. I have not audited the code, so treat this as an estimate.
- Sculley's "changes in the external world" and "data dependencies" are the biggest risks here. The input is a third-party camera feed (USGS NIMS) the student does not control. Camera re-aims, swaps or new image formats would arrive without notice.

### Gaps
- I could not open NOAA's newer AI technical guidelines (Obj 3.3 deliverable), so I can't say whether NOAA has published concrete AI acceptance criteria. The OMD AI/ML Modeling Strategy 2026-2031 exists ([NOAA repository](https://repository.library.noaa.gov/view/noaa/73582)) but I did not read it.
- The Sculley fetch returned only the abstract-level list. Sub-items in the full paper (e.g., CACE, glue code, pipeline jungles, monitoring "action limits") are not verified here.
- USGS has no published ML readiness framework that I found. These frameworks come from NOAA, NASA and industry and are applied here by analogy.

## Q2. Operational needs for environmental ML, mapped to this tool

### Takeaway
An operational camera classifier needs a scheduled pipeline from the live image feed, input-quality gating (night, fog, lens snow), drift monitoring and alerts, human review, versioned models with rollback, documentation, and a feedback channel. The tool already has the modelling pieces (calibration, conformal sets, review flag, HMM smoothing). Almost all of the running-system pieces are missing.

### Cited Findings (requirement definitions)
- **Data pipeline and schema:** encode input expectations in a schema and check them at training and serving time (Data 1, Monitor 2) — [Breck et al. PDF](https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/aad9f93b86b7addfea4c419b9100c6cdd26cacea.pdf); MLTRL 6 requires data-pipeline specs and SLA/SLO requirements — [PMC9585100](https://pmc.ncbi.nlm.nih.gov/articles/PMC9585100)
- **Input feed facts:** most HIVIS cameras update hourly or more often; NIMS is the system that distributes USGS camera imagery, and HIVIS is its public front end — [USGS World Water Day story, Mar 2024](https://www.usgs.gov/news/featured-story/world-water-day-how-usgs-using-imagery-data-water-science); HIVIS had >1,000 active webcams by May 2026 and links to NIMS API docs — [USGS, May 2026](https://www.usgs.gov/mission-areas/water-resources/news/1000-cameras-and-counting)
- **Drift monitoring:** monitor data quality, concept drift and data drift; log input distributions alongside performance once deployed — [PMC9585100](https://pmc.ncbi.nlm.nih.gov/articles/PMC9585100); compare training and serving feature statistics, with tuned alert thresholds (Monitor 3) — [Breck et al.](https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/aad9f93b86b7addfea4c419b9100c6cdd26cacea.pdf)
- **Staleness / seasonal change:** know how quality degrades as the model ages, and alert on model or feature age (Model 4, Monitor 4) — [Breck et al.](https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/aad9f93b86b7addfea4c419b9100c6cdd26cacea.pdf). RIce-Net trained on 2023 and tested on 2024 images plus an unseen station, i.e. a cross-season, cross-site check — [USGS pub page](https://www.usgs.gov/publications/rice-net-integrating-ground-based-cameras-and-machine-learning-automated-river-ice)
- **Prediction-quality monitoring without fresh labels:** track prediction bias/calibration by slice and have humans periodically label logged inputs (Monitor 7) — [Breck et al.](https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/aad9f93b86b7addfea4c419b9100c6cdd26cacea.pdf)
- **Slice quality:** quality must be good enough on every important slice, with per-slice release thresholds (Model 6) — [Breck et al.](https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/aad9f93b86b7addfea4c419b9100c6cdd26cacea.pdf); MLTRL 7 requires critical-scenario and data-slice tests plus a golden dataset — [PMC9585100](https://pmc.ncbi.nlm.nih.gov/articles/PMC9585100)
- **Versioning / rollback / canary:** version code, models and data — [PMC9585100](https://pmc.ncbi.nlm.nih.gov/articles/PMC9585100); canary new models; be able to roll back quickly and practice it (Infra 6-7) — [Breck et al.](https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/aad9f93b86b7addfea4c419b9100c6cdd26cacea.pdf); MLTRL 8 shadow/canary testing — [PMC9585100](https://pmc.ncbi.nlm.nih.gov/articles/PMC9585100)
- **Alerting:** dashboards plus automatic alerts when metrics drift; dependency-change notifications (Monitor 1) — [Breck et al.](https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/aad9f93b86b7addfea4c419b9100c6cdd26cacea.pdf)
- **Documentation:** TRL Cards, datasheets for datasets, ethics notes at every level — [PMC9585100](https://pmc.ncbi.nlm.nih.gov/articles/PMC9585100)
- **Sustained operation / uptime:** "operations" means sustained, reliable, robust activity with institutional commitment, and transition plans must budget future operating costs — [NAO 216-105B](https://noaa.gov/node/6165)
- **User/operator involvement:** transition teams include end users; RL8 needs operator/user approval — [NAO 216-105B](https://noaa.gov/node/6165)

### Checklist mapped to the river-ice classifier

Statuses: **Met** = exists now; **Partial** = some pieces exist; **Missing** = needed and absent; **N/A (scope)** = outside the stated scope, but the scope limit itself must be enforced or documented.

| # | Requirement (source) | Status | Notes |
|---|---|---|---|
| 1 | Validation on representative, unseen data, sliced by site (MLTRL 4; ML Test Score Model 6) | **Met** | BA 0.941 on 39 unseen gages. Per-gage slice thresholds, as release gates, would close it fully. |
| 2 | Compared with a simpler baseline (Model 5) | **Likely met** | Logistic probe on frozen features is already simple. Confirm a trivial baseline (e.g., month or temperature only) was reported. |
| 3 | Calibrated probabilities and uncertainty (Monitor 7 calibration-bias check) | **Met** | Calibration and 95% conformal sets exist. Note: conformal coverage holds only under exchangeability, so it needs re-checking under drift (inference). |
| 4 | Human-in-the-loop review route (NAO 216-105B user involvement; Monitor 7 human labels) | **Partial** | A certified review flag exists. There is no queue, reviewer UI or record of reviewer decisions. |
| 5 | Temporal consistency / daily product (operational record) | **Met (offline)** | HMM daily ice record exists but runs only offline. |
| 6 | Reproducible training, versioned code/model/data (Infra 1; MLTRL 1-3) | **Partial** | git, lockfile and saved .joblib models exist. Not checked: data snapshot versioning, model version IDs inside outputs. |
| 7 | Unit and integration tests (Infra 2-3; MLTRL 3) | **Partial** | tests/ folder exists. No end-to-end pipeline test on live images. |
| 8 | Model documentation (TRL Card / model card; datasheet) | **Partial** | `docs/model_card_v1.md` exists. A datasheet for the image set and an MLTRL-style card listing the scope limits would complete it. |
| 9 | Scheduled ingestion from the live feed (NIMS/HIVIS) with retries (MLTRL 6 pipeline spec) | **Missing** | Runs only as scripts on a laptop; the website shows a live image but does not score it. |
| 10 | Input schema / bad-input gate: night, fog, lens snow or ice, glare, frozen or duplicate frames, missing images (Data 1, Monitor 2) | **Missing** | Out of scope for classification, but an operational tool must still *detect and abstain* on these, not label them. The conformal set or an out-of-distribution score could act as the abstain trigger (inference). |
| 11 | Scope enforcement: northern-US, daylight, Nov-Apr, binary | **Partial/N/A (scope)** | Documented as limits. Needs code-level guards (time-of-day/sun-angle filter, season and region checks) so out-of-scope requests return "no call". |
| 12 | Drift detection: camera re-aim or zoom, new cameras, season change, snow-covered banks (MLTRL 9; Monitor 3-4) | **Missing** | E.g., per-camera embedding-distance alarms against a reference frame; tracking the ice-rate per camera against climatology. |
| 13 | Prediction-quality monitoring after deployment (Monitor 7) | **Missing** | Could compare against USGS ice qualifiers once records are approved, months later (see Q3). |
| 14 | Alerting and dashboard (Breck Sec. V) | **Missing** | Nothing runs, so nothing alerts. |
| 15 | Canary / shadow mode before trust (MLTRL 8; Infra 6) | **Missing** | Natural next step: score live images in shadow for a season and compare later with USGS records. |
| 16 | Rollback to the previous model (Infra 7) | **Missing** | Saved models exist, but there is no serving layer to roll back. |
| 17 | Latency / SLA or SLO (MLTRL 6) | **Missing (undefined)** | No user has stated a latency need. Hourly images and a daily HMM record suggest hours, not seconds, would be enough (inference). |
| 18 | Uptime, hosting, operating budget, owner (NAO 216-105B "sustained"; future operating costs) | **Missing** | Laptop-only, single maintainer. Breck's Monitor 4 warns about models a single engineer retrains once or twice a year. |
| 19 | Named end user and agreed requirements (MLTRL 5; NOAA transition plan) | **Missing** | The largest gap for moving past MLTRL 4. |
| 20 | User feedback channel | **Missing** | E.g., "wrong label" report on the website, saved for retraining. |
| 21 | Dependency-change notice (Monitor 1) | **Missing** | Watch NIMS API and HIVIS changes; a platform migration is under way (NWISWeb being decommissioned in favour of Water Data for the Nation, see Q3). |
| 22 | Privacy / ethics notes (Data 5; MLTRL ethics) | **Partial / low risk** | Images show public river sites. HIVIS images sometimes show people, e.g., USGS staff in a webcam image ([USGS](https://www.usgs.gov/media/images/webcam-image-two-hydrologic-technicians-streamgage-04015330-knife-river-near-two)); worth one line in the model card. |
| 23 | Partial-ice fraction | **N/A (scope)** | Binary only. RIce-Net does produce an ice-coverage fraction, so a USGS user may expect it ([USGS pub page](https://www.usgs.gov/publications/rice-net-integrating-ground-based-cameras-and-machine-learning-automated-river-ice)). |

### Inferences
- The classifier already has the parts that are hard to add later: calibration, conformal sets, abstain/review logic and temporal smoothing. What it lacks is "system" plumbing, which Breck and Sculley say makes up most of production ML effort.
- Bad-input handling is the most important safety item, because the tool is scoped to daylight and no fog. In operations, out-of-scope images will still arrive every hour. The product needs a "no call" output, and abstaining must count as a valid result.

### Gaps
- I found no peer-reviewed source that lists failure rates of USGS webcams (night frames, fogged lenses, camera moves). The size of the bad-input problem is unquantified here.
- I did not find drift-detection methods published for river cameras specifically. The drift items above are general ML practice applied to this case.
- The Flow Photo Explorer page (a USGS deep-learning tool for relative streamflow from timelapse photos) loaded only a JavaScript shell, so I could not check its stated limits — [USGS FPE](https://www.usgs.gov/apps/ecosheds/fpe/)

## Q3. USGS context: ice-affected records, HIVIS/NIMS, NGWOS, USGS ML statements, and what a USGS user would need

### Takeaway
USGS staff already use webcam images to judge ice effects on discharge, and USGS has said it plans to use AI/ML for ice cover and ice jams. A USGS-affiliated group published RIce-Net (2025), a camera-based ice flag that is "well-aligned" with USGS flags. Ice decisions in the official record are made by people and applied later. So a student ice flag is best framed as decision support (a provisional, early hint for reviewers), not as a record qualifier. It would need to be checked against approved USGS records and RIce-Net before a USGS user could trust it.

### Cited Findings
- **Ice handling today:** when ice makes the stage-discharge relation unreliable, discharge values are typically removed ("screened") from data and graphs; USGS then estimates flow with flow routing, regression and under-ice measurements; stage may still be valid — [USGS NJ Water Science Center](https://www.usgs.gov/centers/new-jersey-water-science-center/how-does-ice-rivers-and-streams-affect-usgs-streamflow-data)
- Daily discharges in periods of significant and minimal ice effect are estimated and published in the Annual Water-Data Report for that water year — [USGS water-year summary help](https://waterdata.usgs.gov/ma/nwis/wys_rpt) (page notes it is being retired in 2026 in favour of Water Data for the Nation)
- **"Ice-Affected" web flag:** "Data are not being accurately transmitted due to the presence of ice." USGS hydrologic technicians apply web flags, which may be removed "when data are reviewed and corrected." Related "Backwater" flag (ice jams among causes) withholds discharge until corrected — [USGS Water Data blog, 2021, updated Oct 2026](https://waterdata.usgs.gov/blog/webflags)
- **Qualifier codes:** "e" means a value "edited or estimated by USGS personnel" (per search summary of the current code table); an older USGS remark list used "A" for ice-affected — [USGS uv_rmk_cd code page](https://help.waterdata.usgs.gov/codes-and-parameters/instantaneous-value-qualification-code-uv_rmk_cd); [USGS Ohio archive](https://webarchive.library.unt.edu/eot2008/20081108032616/http:/oh.water.usgs.gov/education_flags_and_remarks.htm). Caution: I did not open the current table; verify before quoting codes.
- **Provisional vs approved:** "Realtime data ... are provisional data that have not been reviewed or edited"; data "usually published within 6 months of the end of the water year (Sept 30)" (page last modified 2013, so treat the timing as historical) — [USGS provisional statement](https://water.usgs.gov/provisional.html)
- **Timing of ice qualification:** USGS "qualifies affected water-level measurements and inferred streamflow by ice conditions at a date later" than the measurement (motivation for automated near-real-time flags) — [RIce-Net USGS pub page](https://www.usgs.gov/publications/rice-net-integrating-ground-based-cameras-and-machine-learning-automated-river-ice)
- **Webcams in ice work today:** "During winter webcam images are useful for determining the effect of ice on streamflow discharge computations." Also used to judge whether ice is safe for field measurements and whether ice jams are forming — [USGS image caption, Knife River MN](https://www.usgs.gov/media/images/webcam-image-two-hydrologic-technicians-streamgage-04015330-knife-river-near-two)
- **HIVIS/NIMS:** HIVIS images are used to spot equipment problems, check remote measurements and support visual analysis. Users include USACE (dam operations), state DOTs (road and bridge decisions) and local governments (evacuations). About 136,000 users in 2024; >1,000 active webcams (May 2026); HIVIS is "part of the larger National Imagery Management System (NIMS)" — [USGS, May 2026](https://www.usgs.gov/mission-areas/water-resources/news/1000-cameras-and-counting); HIVIS timelapse shows "growth and recession of ice conditions" at Rock River, WI — [USGS HIVIS tool page](https://www.usgs.gov/tools/hydrologic-imagery-visualization-and-information-system-hivis)
- **USGS statements on ML for cameras:** USGS plans to use AI and ML "to detect ice jams and harmful algal blooms" and to estimate streamflow, water depth, and ice and snow coverage (March 2024) — [USGS World Water Day story](https://www.usgs.gov/news/featured-story/world-water-day-how-usgs-using-imagery-data-water-science); imagery "enables innovative research, such as machine learning models for detecting river ice" — [USGS, May 2026](https://www.usgs.gov/mission-areas/water-resources/news/1000-cameras-and-counting)
- **RIce-Net (direct prior work):** Ayyad, Temimi (listed as "Temini" on the page), Abdelkader, Henein, Engel, Lotspeich, Eggleston (2025), "RIce-Net: Integrating ground-based cameras and machine learning for automated river ice detection," *Environmental Modelling & Software* (page lists "Environmental Engineering & Software"), doi:10.1016/j.envsoft.2025.106454. Binary classifier → segmentation → ice fraction → automatic near-real-time ice flag. Trained on 2023 NIMS images from selected stations, tested on 2024 and on an unseen station; "RIce-Net ice flags are well-aligned with those reported by USGS." The abstract gives no headline metrics or deployment status — [USGS pub page](https://www.usgs.gov/publications/rice-net-integrating-ground-based-cameras-and-machine-learning-automated-river-ice)
- **NGWOS:** USGS program for "high-resolution, real-time data" in reference basins (Delaware 2019, Upper Colorado 2020, Illinois 2021, Willamette 2022, Trinity-San Jacinto 2023). It supports new sensing (non-contact stage and velocity, LSPIV, thermal imagery) and helped build HIVIS. The page does not make AI/ML or river ice a core goal — [USGS NGWOS](https://www.usgs.gov/mission-areas/water-resources/science/usgs-next-generation-water-observing-system-ngwos)
- **Estimation methods context:** 17 ice-affected estimation methods were evaluated; index-velocity, adjusted-rating and uniform-flow were the most promising analytical ones; subjective techniques were less consistent than analytical ones at some sites — [USGS WSP 2378](https://pubs.usgs.gov/wsp/2378/report.pdf); [Walker 1991](https://pubs.usgs.gov/publication/70016656)

### Inferences (what a USGS user would need before trusting an ice flag)
- **Agreement with USGS's own record:** per-gage agreement (and timing of onset and breakup) with approved ice-affected periods, not only image-level BA against hand labels. The HMM daily record is the right unit for this comparison.
- **Benchmark against RIce-Net:** the obvious comparison. A USGS reviewer will ask what this adds (e.g., frozen foundation features with no per-site training, calibrated and conformal uncertainty, a certified review flag).
- **Clear abstention:** explicit "no call" for night, fog, lens problems and out-of-season images, so hydrographers never get a confident wrong flag.
- **Labelling as provisional and advisory:** the official ice decision is a human, after-the-fact call. The tool should say "possible ice, review" and never claim to qualify data. This matches USGS's own provisional-data language.
- **Per-camera reliability history:** hydrographers work site by site, so they would want each camera's track record and a drift alarm when a camera moves.
- **Timeliness:** value comes from being earlier than the official qualification. A daily or hourly output tied to the HIVIS update rate would show that.

### Gaps
- I did not find the current USGS Techniques and Methods or Office of Surface Water memo that sets the internal review and approval schedule for ice-affected records. The "6 months after water year" figure is from a 2013 page.
- I found no USGS statement that RIce-Net or any camera ML ice flag is used in production record computation. Deployment status is unknown.
- I did not confirm the current NWIS/WDFN ice qualifier code. The "A = ice affected" code is from an archived district page.
- The RIce-Net page did not give headline accuracy numbers or station count. The full paper (Elsevier) would be needed for a numeric comparison with BA 0.941.

## Q4. Minimum viable operational version (student project) vs a true operational system

### Takeaway
A realistic student "MVO" is a shadow-mode service. A scheduled job pulls the latest HIVIS image for a fixed set of in-scope cameras, gates out bad or out-of-scope frames, scores them, logs everything with model version, and shows calibrated, abstaining, clearly provisional ice calls on the website, with a basic drift and health check. That takes the tool to roughly MLTRL 6-7 in miniature (NOAA RL6). A true operational system (MLTRL 8-9, NOAA RL8-9) also needs an operator who signs off, an SLO and on-call ownership, funded hosting, canary/rollback processes and continued validation against approved USGS records. A student project cannot supply these alone.

### Cited Findings
- MLTRL 6-7 requires product-caliber code, pipeline specs, SLA/SLO, integration and slice tests; MLTRL 8 adds shadow/canary tests and a go/no-go decision; MLTRL 9 is ongoing monitoring and maintenance — [PMC9585100](https://pmc.ncbi.nlm.nih.gov/articles/PMC9585100)
- NOAA RL6 = prototype demonstrated in a relevant or test environment; RL7 = in an operational environment; RL8 requires operator/user approval; "operations" requires institutional commitment and budgeted operating costs — [NAO 216-105B](https://noaa.gov/node/6165)
- ML Test Score bands: (1,2] "first pass at basic productionization"; (3,5] "appropriate for mission-critical systems" — [Breck et al.](https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/aad9f93b86b7addfea4c419b9100c6cdd26cacea.pdf). The authors note systems at different stages "may reasonably aim to be at different points along this scale" — same source
- NOAA uses testbeds and proving grounds for "pre-operational evaluation" — [NOAA AI Strategy](https://repository.library.noaa.gov/view/noaa/56880/noaa_56880_DS1.pdf)

### Inferences (proposed tiers; my synthesis from the sources above)
- **MVO (student, achievable):**
  1. Scheduled job (cron or GitHub Actions) fetching HIVIS/NIMS images for in-scope cameras.
  2. Bad-input gate: sun angle or timestamp, blur or brightness checks, duplicate-frame check, plus abstaining on large conformal sets.
  3. Scoring with model version and input hash logged to a file or small database.
  4. Website shows the score, conformal set and "provisional, research only" banner.
  5. Per-camera drift check (embedding distance to a reference frame).
  6. Health page (last successful run).
  7. "Report wrong label" link.
  8. Model card updated with scope limits and a one-page MLTRL-style card.
  9. End-of-season comparison with approved USGS records.
  - Target: ML Test Score around (1,2] and MLTRL 6-7 in miniature.
- **True operational system (beyond student scope):**
  - A named operator (e.g., a USGS Water Science Center) with agreed requirements and a transition plan.
  - SLOs and an on-call owner.
  - Redundant hosting and a budget.
  - Automated canary and rollback.
  - Labelled-data refresh each season.
  - Formal sign-off at RL8.
  - Integration into hydrographer workflow tools, not just a website.
  - Possibly night or fog handling and partial-ice output to match RIce-Net's capability.
- Running the MVO for a full Nov-Apr season in shadow mode, then scoring it against USGS's later ice qualifications, would be the strongest single piece of evidence for the project. It directly answers the "flags are applied at a later date" problem that motivates RIce-Net.

### Gaps
- I found no published example of a student or academic river-camera classifier being handed over to USGS operations, so the handoff path is unclear.
- I did not find NIMS API terms of use or rate limits. Check them before building automated ingestion.
