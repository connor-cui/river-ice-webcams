# Threats to validity, limitations and future work for a river-ice webcam classifier paper

<!-- AI-assisted (Claude research subagent), 2026-12-07. Notes for a report writer. Project facts come from the
project's own docs (cited by path); outside facts are cited by URL. Inferences are marked as such. -->

Project context used (from `docs/results_summary.md`, `docs/depth_results.md`, `docs/winter_2026_27_protocol.md`,
`docs/methods_plan.md`; `docs/methods_diagnosis.md` does not exist in the project): frozen DINOv2 probe, labels are
USGS crew field-visit notes ("Ice - Cover" vs clear), 246 dev gages / 1,350 photos, locked test 39 gages / 209 photos
(BA 0.941 [0.901, 0.975]), winter 2022-23 (256 photos, 230 from dev gages), fresh set 108 photos; site-grouped
folds with 10 km gage groups; label-error estimates alpha = P(photo open | label ice) 0.127 (8/63) and beta 0.015
(5/323) from Claude's blind photo verdicts, not yet human-checked; pre-registered 2026-27 confirmation scored after
2027-05-31; northern-US cameras, daylight noon frames, Nov-Apr.

## 1. Threats to validity specific to this design, and how strong papers handle each

### Takeaway
The biggest threats are (a) a noisy reference (crew notes, 8-13% of ice labels contradict the photo) that both caps
and biases measured accuracy, (b) a 39-gage test set that has been looked at several times, and (c) narrow scope
(northern US, daylight, Nov-Apr, gages that happen to have cameras). Strong papers handle these by validating any
automated reference against humans, reporting scores against a cleaned subset alongside the raw label, blocking
splits by space and time, and confirming on a truly fresh sample, which this project has already pre-registered.

### Cited Findings
**Label noise and its effect on measured accuracy**
- Test-set label errors average at least 3.3% across 10 common benchmarks (6% in the ImageNet validation set); model
  rankings can flip when mislabeled test examples are only a few percent more common (ResNet-18 overtakes ResNet-50
  on corrected ImageNet with ~6% more mislabeled examples). The authors recommend judging models on correctly labeled
  test sets for noisy real-world data. — [Northcutt, Athalye & Mueller, NeurIPS 2021 Datasets & Benchmarks](https://arxiv.org/abs/2103.14749)
- In that study only 54% of algorithmically flagged candidates were confirmed as errors by humans, i.e. automatic
  flags must be human-validated. — [Northcutt et al. 2021](https://arxiv.org/abs/2103.14749)
- This project: confident learning underestimated the crew-note error rate about 4-6x (alpha 0.035 on dev OOF vs
  0.127 from photo verdicts), so a model-only noise estimate would understate the problem. — `docs/depth_results.md` (section B)
- This project: the "ceiling" vs the USGS label is 0.966 on the locked test, leaving 0.025 of room above v1, while
  the smallest detectable v2 - v1 difference at 80% power is 0.042; so label noise plus test size makes small model
  gains unmeasurable. — `docs/results_summary.md` ("Why the held-out gains are hard to see")
- The USGS label itself is a field-visit note, and USGS states ice effects on a gage are heterogeneous (ice on the
  control raises stage; ice upstream can lower it while the control stays clear), so "ice-affected" for the record is
  not the same as "ice visible in the camera frame". — [USGS New Jersey WSC: How does ice affect streamflow data](https://www.usgs.gov/centers/new-jersey-water-science-center/how-does-ice-rivers-and-streams-affect-usgs-streamflow-data)

**AI-made verdicts as a reference**
- Generative-AI annotation must be validated against human labels; across 27 replicated tasks GPT-4 performance was
  "highly contingent" on dataset and task, and 9 of 27 tasks had precision or recall below 0.5. — [Pangakis, Wolken & Fasching 2023](https://arxiv.org/abs/2306.00176)
- A 2025 follow-up found automated annotations "significantly diverge from human judgment" in many scenarios despite
  prompt tuning, and calls human validation labels essential for evaluation. — [Pangakis & Wolken, ICWSM 2025](https://ojs.aaai.org/index.php/ICWSM/article/view/35883)
- This project already flags that the photo verdicts are Claude's and "not yet checked by a person"; a 311-photo
  human blind audit is partly done. — `docs/results_summary.md`, `docs/depth_results.md`

**Test-set reuse (adaptive overfitting)**
- Tuning on the test set breaks the independence assumption behind generalization guarantees; fresh replication test
  sets for CIFAR-10/ImageNet showed 3-15% / 11-14% accuracy drops, mostly from distribution shift rather than
  adaptivity, and model rankings were preserved. — [Recht et al., ICML 2019](https://proceedings.mlr.press/v97/recht19a.html)
- Similar models' predictions limit the damage from test-set overuse. — [Mania et al., "Model Similarity Mitigates Test Set Overuse"](https://par.nsf.gov/servlets/purl/10146068)
- This project: the locked test and winter 2022-23 have each been scored more than once (v1/v2 second looks, depth
  round, methods round "disclosed as a reused test"); the 2026-27 winter is pre-registered as the only clean test. — `docs/winter_2026_27_protocol.md`, `docs/methods_plan.md`

**Spatial / temporal autocorrelation and leakage**
- Random CV underestimates error when data have spatial, temporal or hierarchical dependence; block CV should be used
  whenever such structure exists, but blocking can also force extrapolation and overstate error. — [Roberts et al. 2017, Ecography](https://www.biometrie.uni-freiburg.de/mitarbeiter/dormann/roberts-et-al-2017-ecography.pdf)
- Leakage affected at least 294 papers across 17 fields; correcting it erased claimed advantages of complex models.
  The authors propose "model info sheets" to document leakage checks. — [Kapoor & Narayanan, Patterns 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856/)
- This project measured the effect directly: grouped 0.903 vs random 0.917 for DINOv2, and a photo-blind model 0.50
  grouped vs 0.73 random; 0 shared image/site/group/camera/visit between dev and test; nearest dev gage 10.25 km. — `docs/results_summary.md`, `docs/depth_results.md` (section 0)
- Remaining temporal dependence: winter 2022-23 is a new winter but 230 of 256 photos are from dev gages, so it tests
  time, not place. — `docs/depth_results.md`

**Selection bias (which gages have cameras and crew visits)**
- Crews measure under ice only "when it is safe to do so", after checking ice is thick enough. — [USGS NJ WSC](https://www.usgs.gov/centers/new-jersey-water-science-center/how-does-ice-rivers-and-streams-affect-usgs-streamflow-data)
- The CRREL ice-jam database authors warn that recorded events certainly happened but absence of a record does not
  mean absence of an event, a general reminder that agency records sample conditions non-randomly. — [CRREL Ice Jam Database summary (archived)](https://webarchive.library.unt.edu/eot2008/20090109022901/http:/www.crrel.usace.army.mil/icejams/page2.htm)

**Geographic, seasonal and lighting scope**
- Yang et al. found the largest recent river-ice declines in the Tibetan Plateau, eastern Europe and Alaska, regions
  outside this dataset. — [Yang, Pavelsky & Allen, Nature 2020](https://www.nature.com/articles/s41586-019-1848-1)
- Breakup is the hazardous period for ice jams (sudden release floods communities "with little warning"). — [NOAA NESDIS](https://www.nesdis.noaa.gov/news/leo-satellites-monitor-river-ice-and-keep-communities-safe)
- This project has only 7 Mar-Apr ice-labelled photos in the label-noise breakup check, so breakup-period accuracy
  and label quality are not shown. — `docs/depth_results.md` (section B)

**Camera changes / dataset shift**
- RIce-Net (USGS/Stevens) tested transfer to a station not used in training, treating new-camera transfer as a
  core evaluation. — [Ayyad et al. 2025, Environmental Modelling & Software (Stevens record)](https://researchwith.stevens.edu/en/publications/rice-net-integrating-ground-based-cameras-and-machine-learning-fo/)

### Inferences
- Report every headline number two ways: vs the USGS label (all photos) and vs the human photo label on clear photos,
  plus a partial/unusable stratum. Northcutt-style practice; the project already does this with AI verdicts, so the
  human audit is what turns it into a defensible reference.
- Present the AI verdicts as a screening tool whose agreement with Connor's blind labels is itself measured (Cohen's
  kappa, confusion matrix on the 311 audited photos). Without that, a reviewer will treat "0.975 vs photo" as
  unvalidated.
- Test reuse: be explicit about how many times each set was looked at, label numbers from reused sets "second look",
  and make the pre-registered 2026-27 result the confirmatory claim. Recht et al. suggest rankings are usually stable
  under reuse, which supports reporting v1 > month/FDD as robust but v2 > v1 as unconfirmed.
- Selection bias (inference, no direct source): crew visits are scheduled and safety-gated, so very thin ice, jams,
  and dangerous breakup days are likely under-represented in labels; cameras are placed at gages USGS chose, likely
  larger or more important rivers. The paper should state the target population as "USGS camera gages in the
  northern conterminous US on visit days", not "rivers".
- Camera changes: a per-camera breakdown (or date-of-camera-change flag) and a statement that the model is frozen and
  zero-shot on new cameras would address this; the locked test is already all-new cameras.
- A Kapoor-style "model info sheet" or leakage checklist in the appendix would cheaply pre-empt the leakage question,
  since the project has the evidence (0 shared items, permutation control 0.496).

### Gaps
- No published rate of disagreement between USGS crew ice notes and photos was found; the project's own 8-13% appears
  to be new evidence.
- No source quantifying where USGS cameras are placed (river size, region) relative to all ice-affected gages; a
  comparison would need USGS NIMS metadata.
- RIce-Net full text (metrics, station count, limitations) was not accessible (pubs.usgs.gov returned 403); only the
  abstract-level description was available.

## 2. Operational relevance: how USGS handles ice-affected records, and how a classifier helps

### Takeaway
USGS screens ice-affected unit values, marks them "Ice" or estimated ("e"), and later estimates daily discharge by
hand from under-ice measurements, regression, routing and comparisons with nearby stations and climate. Deciding
*when* ice is present is the trigger for that workflow and is currently done days late; a USGS-led group (RIce-Net)
already frames camera-based ice flagging as the use case, so the paper should position itself as a larger,
site-held-out evaluation of that idea and compare with it.

### Cited Findings
- USGS status code "Ice" means "Value is affected by ice at the measurement site"; daily value code "e" means the value
  was "edited or estimated by USGS personnel". — [USGS status codes](https://help.waterdata.usgs.gov/codes-and-parameters/instantaneous-and-daily-value-status-codes); [Daily value qualification codes](https://help.waterdata.usgs.gov/codes-and-parameters/daily-value-qualification-code-dv_rmk_cd)
- Ice-affected gages may be "stuck" until spring thaw, and Water Science Centers may mask suspect values from display
  until reviewed. — [USGS FAQ: about masking data](https://help.waterdata.usgs.gov/faq/surface-water/about-masking-data)
- The new USGS daily-values API carries a qualifier field flagging values that may be ice-impacted or estimated. — [USGS daily API schema](https://api.waterdata.usgs.gov/ogcapi/v0/collections/daily/schema?f=html)
- When ice makes discharge unreliable, values are "typically removed" and screened; USGS estimates flow by flow
  routing, regression and direct under-ice measurements made when safe (drilling through ice). — [USGS NJ WSC](https://www.usgs.gov/centers/new-jersey-water-science-center/how-does-ice-rivers-and-streams-affect-usgs-streamflow-data)
- USGS evaluated 17 methods for estimating ice-affected streamflow; subjective methods (discharge ratio,
  hydrographic-and-climatic comparison) were about as accurate as the best analytical method. — [USGS OFR 90-554](https://pubs.usgs.gov/publication/ofr90554); [WSP 2378, Melcher & Walker 1992](https://pubs.usgs.gov/wsp/2378/report.pdf)
- Automated alternatives exist for the discharge step, e.g. an extended Kalman filter using stage and air temperature
  (Holtschlag & Grewal 1998) and a dynamical-systems approach comparing 11 analytical methods. — [USGS WSP 2473 and related](https://pubs.usgs.gov/wsp/2473/report.pdf)
- Note on TM 3-A8 (Turnipseed & Sauer 2010, "Discharge Measurements at Gaging Stations"): it is the USGS standard for
  discharge measurement; the catalog contents found do not show an ice section, so its ice guidance was not verified
  here. — [USGS TM 3-A8](https://pubs.usgs.gov/publication/tm3A8)
- RIce-Net (Ayyad, Temimi, Abdelkader, Henein, Engel, Lotspeich, Eggleston; Stevens + USGS; Environmental Modelling &
  Software 190:106454, 2025): USGS adjusts ice-affected water-level and streamflow data "often only days later";
  RIce-Net classifies NIMS camera images as ice-affected, segments them to estimate ice-cover fraction, and generates a
  near-real-time ice flag; trained on 2023 images from selected stations, tested on 2024 images and one held-out
  station; flags "well-aligned" with USGS. — [Stevens record](https://researchwith.stevens.edu/en/publications/rice-net-integrating-ground-based-cameras-and-machine-learning-fo/); [USGS record](https://pubs.usgs.gov/publication/70265885); [HydroShare data/weights](https://hydroshare.org/resource/ff4e9c4e87ef4d7d923efe77f5ed2b83/)
- Ice-jam forecasting: NWS Chicago relies on volunteer spotters to report "extent of ice cover, ice cover trends, and
  location of ice jams" because jams "may occur away from river gauges". — [NWS Chicago river ice spotter network](http://www.weather.gov/lot/river_ice_spotter_network)
- NOAA calls continuous local monitoring essential for timely ice-jam alerts and uses VIIRS satellite river-ice maps
  that complement, not replace, ground observations. — [NOAA NESDIS 2025](https://www.nesdis.noaa.gov/news/leo-satellites-monitor-river-ice-and-keep-communities-safe)
- The CRREL Ice Jam Database holds roughly 13,000-15,000 US events across 42-43 states, and ice-jam damages are
  commonly estimated at over $100 million per year (an older estimate). — [CRREL database summary (archived)](https://webarchive.library.unt.edu/eot2008/20090109022901/http:/www.crrel.usace.army.mil/icejams/page2.htm); [NOAA ice jam page (archived)](https://webarchive.library.unt.edu/web/20090509082803/http:/www.nws.noaa.gov/floodsafety/ice_jam.shtml)

### Inferences
- The concrete operational task is a per-gage, per-day "ice present?" flag that tells a hydrographer when to switch a
  record into ice-affected handling and when to switch back. The project's frozen Learn-then-Test review flag (7.7% of
  photos sent to a person, selective error 0.035) maps naturally onto "auto-accept most days, send uncertain days to
  the hydrographer" (`docs/depth_results.md`, section A). This is the strongest operational story the project already
  has evidence for.
- RIce-Net is the closest prior work and a reviewer will ask for the comparison. Differences the paper can claim:
  site-grouped evaluation on 39 unseen gages (vs one held-out station), hundreds of gages, a pre-registered fresh
  winter, explicit label-noise audit, and certified abstention. RIce-Net has partial-ice segmentation, which this
  project lacks.
- Ice-jam relevance is indirect: daily noon frames at gage sites cannot see jams away from gages; the honest claim is
  "camera gages can act as automated ice spotters for situational awareness", not jam forecasting.
- Measure review workload saved, e.g. fraction of camera-days that could be auto-labelled at a stated error rate,
  and how many days earlier/later the model's ice-on/off dates fall vs the USGS "Ice"/"e" qualifier runs.

### Gaps
- No public USGS statement was found quantifying hydrographer time spent on ice-affected record review, or a formal
  USGS/NOAA requirement for automated ice detection (RIce-Net's abstract is the closest statement of need).
- The exact USGS internal ice-affected workflow (e.g. Office of Surface Water memos, AQUARIUS procedures) was not
  found in public sources.
- Water Survey of Canada's ice ("B" backwater) flag documentation was not reached.

## 3. Future-work directions the field would value, with who would use them

### Takeaway
The field's open needs are: multi-winter prospective validation, transfer beyond the northern US (Alaska, Canada,
Europe, where ice loss is fastest), partial-ice/coverage estimation, coupling ice state to discharge estimation, and
open benchmarks. Several of these are where USGS (RIce-Net, NIMS), NOAA/NWS and cold-regions researchers are already
heading.

### Cited Findings
- Partial ice / coverage fraction: RIce-Net segments ice-flagged images to estimate the fraction of ice coverage. — [Ayyad et al. 2025](https://researchwith.stevens.edu/en/publications/rice-net-integrating-ground-based-cameras-and-machine-learning-fo/)
- CNN segmentation of surface ice concentration from river images (two ice types) exists in prior work. — [Singh et al. 2019, arXiv](https://arxiv.org/abs/1901.04412v2)
- An Alberta thesis used a rooftop public camera over five freeze-up seasons with a hybrid deep-learning algorithm for
  surface ice concentration and ice pan sizes. — [U. Alberta thesis](https://era.library.ualberta.ca/items/1facec79-c8bd-4c0d-98da-6e8beeb70e36/download/623192ff-6676-40ec-8f58-233f422ddee5)
- Canadian work is moving to ML for breakup prediction (SAR + ML, Churchill River) and ice thickness for provincial
  flood forecasting (2026 ISPRS Annals). — [ISPRS Annals XI-M-1-2026-79](https://isprs-annals.copernicus.org/articles/XI-M-1-2026/79/2026/isprs-annals-XI-M-1-2026-79-2026.pdf); [ISPRS Annals XI-M-1-2026-61](https://isprs-annals.copernicus.org/articles/XI-M-1-2026/61/2026/isprs-annals-XI-M-1-2026-61-2026.pdf)
- Alaska and remote regions are where surface measurements are most limited and satellites are "especially valuable". — [NOAA NESDIS](https://www.nesdis.noaa.gov/news/leo-satellites-monitor-river-ice-and-keep-communities-safe)
- Discharge integration: USGS has a long line of ice-affected discharge estimation methods (17 compared; Kalman filter
  using stage and temperature), all of which need to know when ice is present. — [USGS OFR 90-554](https://pubs.usgs.gov/publication/ofr90554); [WSP 2473](https://pubs.usgs.gov/wsp/2473/report.pdf)
- Benchmark release: corrected test labels published as a public resource (labelerrors.com) is the model for
  releasing a noise-audited benchmark. — [Northcutt et al. 2021](https://arxiv.org/abs/2103.14749)
- CCAI frames impact as a "pathway to impactful deployment", asking how work "can be deployed or implemented in
  practice", and treating stakeholders and partnerships as part of the problem. — [CCAI Innovation Grants 2022 call](https://climatechange.ai/calls/innovation_grants_2022); [CCAI Innovation Grants 2024 call](https://climatechange.ai/calls/innovation_grants_2024); [Donti, "Pathway to Impact" lecture slides (PDF, text not extractable here)](https://ai4climateaction.github.io/files/09-PathwayToImpact.pdf)

### Inferences (who would use each direction, and how)
| Direction | Primary users | How they would use it |
|---|---|---|
| Multi-winter prospective validation (2026-27 then later winters, scored once each) | Reviewers; USGS before any operational trial | Evidence that accuracy holds across winters with different weather, not just one |
| Live monitor (daily per-gage ice probability + abstention flag) | USGS Water Science Center hydrographers; NWS forecasters | Trigger/end ice-affected record handling sooner; situational awareness alongside spotters and VIIRS |
| Ice-on / ice-off date extraction (temporal smoothing of daily calls) | Hydrologists; climate scientists | Compare to USGS "Ice"/"e" qualifier runs; build new phenology records at camera gages |
| Partial ice / coverage fraction | USGS (matches RIce-Net), ice-jam researchers | Distinguish border ice / frazil / full cover, which matter differently for ratings and jams |
| Integration with discharge estimation | USGS record computation | Use ice state as an input to the discharge-ratio or Kalman-filter style estimators |
| Active learning for crews | USGS field offices | Ask crews to label the photos the model is least sure about; cuts label noise where it matters |
| More regions (Alaska, Canada WSC cameras, Europe) | Cold-regions science; NOAA Alaska | Test transfer where ice loss is fastest and observations are scarcest |
| Nighttime / IR frames, breakup period | NWS (breakup floods happen fast) | Cover the hazard window the current noon-only, Nov-Apr design under-samples |
| Dataset release as a benchmark (photo IDs, USGS labels, human audit labels, splits) | ML and hydrology researchers | A noise-audited, site-grouped benchmark; lets RIce-Net and others be compared on the same split |

### Gaps
- Could not read the CCAI "Pathway to Impact" slides' text (PDF did not extract), so only the grant-call wording is
  cited.
- No source found on USGS plans to operationalize RIce-Net or any camera ice flag network-wide.
- No published active-learning study for USGS crews was found.

## 4. Climate relevance: river-ice phenology trends and why daily ice records matter

### Takeaway
River ice is declining globally (Landsat: -2.5 percentage points over ~three decades; about 6 fewer ice days per
1 deg C of warming), long in-situ ice records show earlier breakup, and US gage records themselves (USGS ice-affected
days) have been used as phenology data showing about 20 fewer ice days in New England. Observing networks have been
shrinking, so automated daily camera records could help keep phenology series going.

### Cited Findings
- Yang, Pavelsky & Allen (Nature 577, 2020): from 400,000+ Landsat images (1984-2018), global river-ice extent fell by
  a mean 2.5 percentage points; projected ice duration declines 6.10 +/- 0.08 days per 1 deg C of global warming;
  biggest declines on the Tibetan Plateau, eastern Europe and Alaska. — [Nature](https://www.nature.com/articles/s41586-019-1848-1); [NASA Earth Observatory](https://science.nasa.gov/earth/earth-observatory/rivers-are-getting-less-icy-146310/); [Eos](https://eos.org/articles/river-ice-is-disappearing)
- Newton & Mullan (The Cryosphere 2021): 3,510 series from 678 Northern Hemisphere lakes and rivers (NSIDC database);
  open-water days increased 0.63 d per decade 1931-2005; breakup earlier, freeze-up more variable; trends track
  regional air temperature. — [The Cryosphere 15, 2211-2234](https://tc.copernicus.org/articles/15/2211/2021/)
- Hodgkins, Dudley & Huntington (Climatic Change 2005): ice-affected flow days fell significantly at 12 of 16 northern
  New England rivers; ~20 fewer days 1936-2000 on the nine longest records; last spring ice-affected date ~11 days
  earlier, correlated with March-April air temperature (r = -0.73). — [USGS publication](https://www.usgs.gov/publications/changes-number-and-timing-days-ice-affected-flow-northern-new-england-rivers-1930-2000)
- Ice-affected days per water year at New England gages range from 0 to 171 (Allagash River). — [USGS OFR 03-245](https://pubs.usgs.gov/of/2003/ofr03-245/index.html)
- Coastal Maine gages show earlier ice-off and fewer ice days. — [Dudley & Hodgkins, USGS](https://www.usgs.gov/publications/trends-streamflow-river-ice-and-snowpack-coastal-river-basins-maine-during-20th-0)
- GCOS lists lakes (including lake ice) as an Essential Climate Variable; an older GCOS parameter sheet says a 4-7 day
  shift in freeze-up/break-up corresponds to ~1 deg C, and that observing networks were contracting in Canada and
  Russia. — [Lake ice ECV context, Sci Data 2022](https://link.springer.com/10.1038/s41597-022-01889-z); [GCOS TOPC parameter sheet](https://cryos.ssec.wisc.edu/igos/docs/gcos-vars/TOPC_lakefreeze.doc); [GCOS ECV table](https://gcos.wmo.int/en/essential-climate-variables/table/)
- Visible satellite ice mapping is limited by cloud cover. — [GCOS TOPC parameter sheet](https://cryos.ssec.wisc.edu/igos/docs/gcos-vars/TOPC_lakefreeze.doc)

### Inferences
- The climate pitch should be modest and specific: daily ground-level ice state at hundreds of camera gages fills the
  gap between sparse Landsat revisits (cloud-limited) and labour-intensive visual records; it does not itself measure
  trends (only ~4 winters of camera data).
- USGS "Ice"/"e" qualifier runs are already a phenology proxy (Hodgkins et al.), so a classifier that reproduces ice
  on/off dates from photos could extend or cross-check that proxy where crews visit rarely.
- Daily resolution matters because breakup is the fastest-changing and most temperature-sensitive event, and also the
  flood-hazard window.

### Gaps
- No national (all-US) update of ice-affected-day trends after 2000 was found.
- No current quantitative figure on the decline of in-situ ice observing networks was found (GCOS statement is old).

## 5. What can be done before submission vs stated as future work

### Takeaway
Most validity threats can be reduced before submission with work the project already has the data for: finish and
report the human blind audit (with agreement vs the AI verdicts), add per-camera and per-month breakdowns, a
leakage checklist, a RIce-Net comparison paragraph, and an operational "review workload" analysis. Fresh-winter
confirmation (scored after 31 May 2027), new regions, partial-ice, discharge integration, live deployment and active
learning are future work.

### Cited Findings
- Human validation of automated labels is the expected standard. — [Pangakis et al. 2023](https://arxiv.org/abs/2306.00176)
- Correctly labelled test sets are recommended for noisy benchmarks. — [Northcutt et al. 2021](https://arxiv.org/abs/2103.14749)
- Leakage documentation ("model info sheets"). — [Kapoor & Narayanan 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856/)
- Block CV where dependence exists. — [Roberts et al. 2017](https://www.biometrie.uni-freiburg.de/mitarbeiter/dormann/roberts-et-al-2017-ecography.pdf)
- 2026-27 scoring is locked until after 2027-05-31. — `docs/winter_2026_27_protocol.md`

### Inferences
**Before submission (data already in hand):**
1. Finish the 311-photo human blind audit; report human-vs-AI verdict agreement (kappa, confusion), human-based
   alpha/beta with CIs, and BA vs human label on clear photos. Replace "AI verdict" numbers or show them only as a
   validated screen.
2. A "looks ledger" table: every held-out set, how many times scored, and which numbers are confirmatory vs
   exploratory.
3. Leakage / dependence checklist (already measured: grouped vs random gap, 0 shared items, permutation control,
   nearest-gage distance, look-alike scenes).
4. Per-camera and per-month error breakdowns, and an explicit note on breakup-period sample size (7 Mar-Apr ice
   photos in the noise check).
5. Scope statement: target population = USGS camera gages, northern conterminous US, daylight noon frames, crew-visit
   days, Nov-Apr; no night, no Alaska/Canada, no jams away from gages.
6. Related-work positioning against RIce-Net (scale, site-held-out test, noise audit, abstention vs their segmentation).
7. Operational analysis that needs no new labels: auto-accept vs review fraction at the frozen Learn-then-Test
   threshold; optionally, ice-on/off dates from daily unlabelled frames vs USGS daily "Ice"/"e" qualifier runs on dev
   gages (the qualifiers are already downloaded per `docs/methods_plan.md`), reported as descriptive.
8. Dataset/code release plan (photo URLs or IDs, labels, audit labels, splits) so the benchmark is reusable.

**State as future work (cannot be done before submission):**
- Pre-registered 2026-27 confirmation (scoring after 2027-05-31), then further winters.
- Transfer to Alaska, Canada (Water Survey of Canada), Europe; nighttime/IR frames.
- Partial-ice coverage estimation (segmentation, as in RIce-Net).
- Coupling ice state to discharge estimation methods.
- Live deployment with USGS hydrographers / NWS offices and measured workload saved; active learning with crews.

### Gaps
- Whether a target venue expects the 2026-27 result before acceptance is unknown (venue not specified).
