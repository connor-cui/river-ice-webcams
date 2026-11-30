# Temporal ice-state series and freeze-up / breakup phenology from per-photo river-ice classifier scores

Scope: turn per-photo ice/open-water scores (USGS NIMS webcams, ~300 cameras, hourly daylight frames) into a daily ice-state series and ice-on / ice-off dates per camera per winter, and validate them. Researched 2026-11-30. About 22 tool calls; some items below are marked unverified or listed as gaps.

## 1. Sequence models: which one is standard and most defensible?

### Takeaway
The most defensible minimal method is a two-state HMM over daily aggregated, calibrated probabilities, decoded by forward-backward to get daily posteriors (and Viterbi for dates), with "sticky" transitions. A 2026 Cryosphere-discussion preprint uses exactly this design for lake-ice phenology and it beat a fixed-threshold baseline by about 3x on date error. PELT change-point detection is the established tool in the PhenoCam transition-date pipeline and works as a secondary baseline. A threshold-plus-persistence rule should be the naive baseline.

### Cited Findings
- **The closest precedent (HMM over per-scene ice probabilities):** Azarderakhsh, Tuttle, Munsi, McNulty, Glennon, Wiltse, McIntyre and Rose, "All-weather lake-ice phenology from Sentinel-1 and reanalysis thermodynamics: a validated, transferable method applied to 131 Adirondack lakes" (EGUsphere preprint egusphere-2026-6116, under review for *The Cryosphere*). It is not peer-reviewed yet. — [EGUsphere](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-6116/)
  - Pipeline: per-scene radar features, cumulative freezing and thawing degree-days, seasonal harmonics and lake morphometry go into a ridge logistic regression. That gives a per-scene ice probability, and a two-state HMM with degree-day-gated transitions turns each season's probability sequence into freeze-up and break-up dates. — [EGUsphere](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-6116/)
  - Each event gets a resolution bound of half the revisit interval that brackets it. This is a useful idea for handling camera outages. — [EGUsphere](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-6116/)
  - Validation is leave-one-lake-out over 13 lakes and 79 lake-seasons of observer records. Freeze-up MAE is 11.5 d and break-up MAE 8.3 d, against 36.1 d and 23.4 d for a fixed-threshold baseline. The threshold baseline left 89% of break-ups unresolved. — [EGUsphere](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-6116/)
  - Ablation tests by dropping each source. A meteorology-only model declared ice in all four documented no-freeze Lake George winters; the fused model did so in one. No-freeze winters are a valuable negative test. — [EGUsphere](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-6116/)
- **PELT in a camera-phenology pipeline (PhenoCam, Richardson et al. 2018, *Scientific Data* 5:180028):** the green-chromatic-coordinate series is fit with cubic smoothing splines, with the smoothing chosen by an AIC variant. Outliers more than 4 SD above or 2 SD below are removed iteratively (up to 20 times). Activity cycles are found as change points with PELT (penalty 0.5, minimum segment length 14 days), which allows more than one cycle per year. Transition dates are where the spline crosses 10%, 25% and 50% of the amplitude. Uncertainty comes from the spline's 1.96σ interval, with a floor of ±1 d (1-day data) or ±3 d (3-day data), and it widens across gaps. — [Richardson et al. 2018, PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC5848786)
- **Bayesian online change point (BOCPD):** Adams and MacKay (2007) compute the posterior over run length (time since the last change), assuming independent parameters across segments. The method is modular across data types. — [arXiv 0710.3742](https://arxiv.org/abs/0710.3742). Its naive cost grows quadratically with series length (per [Gundersen's notes](https://www.gregorygundersen.com/blog/2019/08/13/bocd/)), which doesn't matter for about 200 days per winter.
- **Webcam lake-ice work** (Section 2) derives ice-on/off dates by aggregating per-image results over time, not with a formal sequence model. Prabha et al. say the coarser indicators "can easily be derived" from the time series of ice maps. — [arXiv 2002.07875](https://arxiv.org/abs/2002.07875)

### Inferences
- **Recommended model.** For each camera and day d:
  - Average the per-frame logits from daylight frames, or take the median probability. Keep n_frames_d.
  - Treat day d as missing if n_frames_d is 0. The HMM forward-backward pass then simply skips the emission for that day.
  - Emissions: use the calibrated daily probability p_d (Platt or isotonic, fit on crew-visit labels from training rivers only). Plug it in as a likelihood ratio, p_d/π divided by (1−p_d)/(1−π), where π is the training prior. This is the standard "hybrid HMM" trick for turning a discriminative classifier's posteriors into scaled likelihoods.
  - Optional temperature: if the frames in a day are correlated, temper the emission (raise it to a power below 1) so ten near-identical frames don't count as ten independent votes.
- **Transitions:** sticky, e.g. P(stay) of 0.97–0.99, so the expected dwell time is 33–100 days in the transition matrix. Fit by EM per region, or fix it and run a sensitivity check. An optional third "freeze-thaw / partial" state, or season-dependent (day-of-year or degree-day gated) transitions as in Azarderakhsh et al., stops ice switching on in July.
- **Why the HMM is more defensible than change-point methods for this product:**
  1. It gives a daily posterior P(ice | all data), which is the "daily ice state" product itself, with uncertainty.
  2. It handles missing days without imputation.
  3. It naturally allows several freeze/thaw cycles.
  4. A reviewer can check it, since it has 2–3 parameters.
- **Where an HSMM helps:** a hidden semi-Markov model with explicit duration distributions (e.g. ice spells of at least N days) suppresses short false ice runs better than a geometric dwell. But it adds complexity, and the gain over a well-chosen sticky HMM plus a minimum-duration post-rule is probably small. Treat it as an ablation, not the main method.
- **Defining the dates from the decoded path (fix these in advance):**
  - Ice-on (freeze-up) = first day of the first ice run of at least k days (e.g. k = 5–10), or the first day posterior P(ice) > 0.5 is sustained for k days.
  - Ice-off (breakup) = the day after the last day of the last ice run of at least k days.
  - Also report "first ice" and "last ice", and the count of ice days in the season, since rivers often have several cycles.
- **Baselines to report:**
  - (a) raw daily threshold at 0.5, using the first and last ice day;
  - (b) threshold plus k-day persistence (the "MODIS-style" rule);
  - (c) PELT on daily logits (e.g. Python `ruptures`, or R `changepoint`);
  - (d) the HMM;
  - (e) optionally an HSMM or BOCPD.
- The project found that a neighbour-day median didn't improve per-photo accuracy. That is consistent with the HMM's value lying mainly in coherent dates and uncertainty, not in per-photo accuracy. Frame the paper around that.

### Gaps
- I did not retrieve a citable source for the exact MODIS lake-ice phenology threshold-persistence rules (e.g. Kropáček et al. or Šmejkalová et al. style "fully frozen / break-up start" fraction thresholds). Search The Cryosphere or Remote Sensing of Environment for "MODIS lake ice phenology" if the rule needs a citation.
- I did not verify ML papers that justify scaling posteriors by priors (hybrid HMM/ANN; Bourlard and Morgan, 1994) with a link. This is well known in speech recognition but uncited here.
- No source found that compares HSMM and HMM for ice phenology specifically.

## 2. Prior work on ice phenology from cameras and satellites

### Takeaway
Webcam ice work is mostly on Swiss lakes (ETH Zurich group: Xiao et al. 2018, Tom et al. 2020, Prabha et al. 2020) and targets the GCOS ±2-day accuracy for ice-on/off. River ice phenology at scale comes from MODIS, Landsat and Sentinel-1 for Alaska, Canada and the Arctic, with typical date errors of about 5–16 days. That makes ±2 d (GCOS) an aspirational goal and about 5–10 d a realistic baseline for a webcam product. No prior work found does river ice phenology from a large US webcam network, which is a gap this project fills.

### Cited Findings
- **Xiao et al. (2018), ISPRS Annals:** first webcam lake-ice detection. Per-image ice-on vs ice-off discrimination, obtained by accumulating per-pixel results, was 100% correct on their test data, "making it possible to precisely recover freezing and thawing dates". — [ISPRS Annals IV-2/311/2018](https://isprs-annals.copernicus.org/articles/IV-2/311/2018/)
- **Prabha et al. (2020), "Lake ice monitoring with webcams and crowd-sourced images":** per-pixel water/ice/snow/clutter segmentation with DeepLab v3+ and a variant called Deep-U-Lab. It generalises across winters and lakes, better than Tom et al. (2019), and reaches 60% IoU on crowd-sourced images. Ice-on/off is derived from the time series of maps. — [arXiv 2002.07875](https://arxiv.org/abs/2002.07875); [ISPRS Annals V-2-2020/549](https://isprs-annals.copernicus.org/articles/V-2-2020/549/2020/)
- **Tom et al. (2020), *Remote Sensing* 12:3555:** machine-learning ice extent and ice-on/off dates for Swiss Alpine lakes from VIIRS, MODIS and RGB webcams. The target is daily resolution with ±2 days accuracy for ice-on/off, per GCOS. — [Remote Sensing 12(21):3555 PDF](https://mdpi-res.com/d_attachment/remotesensing/remotesensing-12-03555/article_deploy/remotesensing-12-03555.pdf); [DOAJ](https://doaj.org/article/0bad2400a00e42f3aa70b83780243380)
- **MODIS, Alaska and Canada rivers wider than 150 m (2000–2017):** reach-specific near-infrared thresholds give breakup and freeze-up for all such reaches. Breakup validated against Landsat for 10 Alaskan reaches gave 96.1% overall accuracy (κ = 0.92). — [AGU 2018 abstract](https://ui.adsabs.harvard.edu/abs/2018AGUFM.C43C1783D). Related thesis trends: North Slope breakup −0.67 d/yr (p<0.05) and West Central −0.63 d/yr (p<0.10), with regional timing dominated by teleconnections. — [core.ac.uk thesis](https://core.ac.uk/download/225546062.pdf)
- **Automated MODIS Arctic river breakup** (EGU 2016 abstract) and the related Cryosphere 2016 paper — [ADS](https://ui.adsabs.harvard.edu/abs/2016EGUGA..18..313C/abstract); [DOAJ](https://doaj.org/article/833653ff2a7c4d738b30c09f294ba42c)
- **Harmonized pan-Arctic MODIS river-ice phenology 2000–2024** (Yukon, Mackenzie, four Siberian rivers), ESSD 18:2703 (2026). Versions report MAE of about 10.8 d (freeze-up) and 11.4 d (breakup) against in situ records. Another version reports 10.5 d and 16.0 d against Landsat river-section phenology; check the final published numbers. A referee questioned whether NDSI changes reflect snowmelt on land, and noted that narrow or braided rivers are hard. — [ESSD 18/2703/2026](https://essd.copernicus.org/articles/18/2703/2026/); [preprint essd-2025-607](https://essd.copernicus.org/preprints/essd-2025-607)
- **Sentinel-1 across Alaska** (Blaskey, Harlan, Musselman): 97% validation accuracy for ice presence; out-of-sample RMSE of 5.3 d for breakup and 15.0 d for freeze-up with machine learning. Freeze-up is consistently harder than breakup. — [ESS Open Archive preprint](https://essopenarchive.org/doi/full/10.22541/essoar.172954196.61576186/v1); [IAHR 2024](https://iahr.org/library/info?pid=30364)
- **Engram et al. (2024), *Remote Sensing of Environment*:** dual-pol Sentinel-1 open-water vs ice mapping on 12 reaches of 8 Alaska rivers (including the Yukon and Tanana), October–January. — [UAF GI news](https://www.gi.alaska.edu/news/new-radar-analysis-method-can-improve-winter-river-safety)
- **Lake-ice LSTM:** daily Northern Hemisphere lake ice simulated from Landsat-trained deep learning. The derived ice-on/off agreed well with two independent phenology datasets. — [USGS pubs 70270412](https://pubs.usgs.gov/publication/70270412)
- **"Beaton et al.":** I found nothing under that name for river-ice phenology (the search returned the Sentinel-1 Alaska work above). Treat the citation as unverified or misremembered.

### Inferences
- Freeze-up error is usually larger than breakup error in satellite studies (15 vs 5.3 d; 11.5 vs 8.3 d). Expect the same with webcams, since freeze-up on rivers is gradual: border ice, then frazil pans, then bridging. Breakup is often abrupt and mechanical.
- The paper's novelty: an hourly, ground-level, multi-hundred-site US river network, which sits between sparse observer records and coarse or cloud-limited satellites. It can also validate satellites on rivers narrower than 150 m.

### Gaps
- No Nenana Ice Classic primary source was fetched. It is a single-site (Tanana at Nenana) breakup time series since 1917, also in the APRFC database and NSIDC per the [EPA indicator documentation](https://www.epa.gov/sites/production/files/2021-03/documents/river-ice_td.pdf). Use it only as climate context unless a NIMS camera exists there.
- PhenoCam-style river ice cameras (e.g. a "RiverCam" network) were not searched.

## 3. Independent validation sources and exact access

### Takeaway
The best dense validation source for US NIMS sites is the USGS daily-values qualifier "Ice" on discharge (parameter 00060, statistic 00003) at the same gage. It covers almost every camera, but it describes ice affecting the stage-discharge rating, not visible surface ice, and it is assigned during record review. Use it as a correlated reference, not ground truth. For Alaska, the APRFC breakup database and the ORNL ABoVE Landsat stages dataset provide true breakup dates. The NSIDC G01377 database is mostly lakes with older records. For border rivers, the HYDAT "B" (ice conditions) symbol plays the same role as USGS "Ice".

### Cited Findings

#### USGS daily values, new API (use this; the legacy service is retiring)
- Base URL `https://api.waterdata.usgs.gov/ogcapi/v1`, collection `/collections/daily`, items at `/collections/daily/items`, schema at `/collections/daily/schema?f=json`. — [daily schema](https://api.waterdata.usgs.gov/ogcapi/v0/collections/daily/schema?f=html)
- Fields:
  - `time_series_id`
  - `monitoring_location_id` (format `USGS-<site_no>`, e.g. `USGS-02238500`)
  - `parameter_code` (5-digit)
  - `statistic_id` (e.g. `00003` = mean)
  - `time` (RFC 3339 / intervals / ISO 8601 durations)
  - `value` (string)
  - `unit_of_measure`
  - `approval_status` ("Provisional" / "Approved")
  - `qualifier` (e.g. ice impacting a sensor, or estimated)
  - `last_modified`

  — [daily schema](https://api.waterdata.usgs.gov/ogcapi/v0/collections/daily/schema?f=html)
- `qualifier` must be requested explicitly when using the `properties=` parameter. In v0 CSV it came back as a JSON array; check the v1 release notes when parsing CSV. — [API v1 release blog](https://waterdata.usgs.gov/blog/api-v1-release/); [efficiency docs](https://api.waterdata.usgs.gov/docs/ogcapi/efficiency)
- Example query (constructed, not tested): `https://api.waterdata.usgs.gov/ogcapi/v1/collections/daily/items?monitoring_location_id=USGS-<site>&parameter_code=00060&statistic_id=00003&time=2023-10-01/2024-06-30&properties=time,value,qualifier,approval_status&f=json&limit=10000`. An API key (`api_key=`) raises rate limits; `DEMO_KEY` appears in the docs. — [efficiency docs](https://api.waterdata.usgs.gov/docs/ogcapi/efficiency)
- R client: `dataRetrieval::read_waterdata_daily()` returns a `qualifier` column. — [dataRetrieval docs](https://water.code-pages.usgs.gov/dataRetrieval/reference/read_waterdata_daily.html). Python: the `dataretrieval` package has the equivalent `waterdata` functions (not verified here).
- Migration guide from the legacy services: [api.waterdata.usgs.gov/docs/ogcapi/migration](https://api.waterdata.usgs.gov/docs/ogcapi/migration)

#### USGS legacy WaterServices (retiring)
- `https://waterservices.usgs.gov/nwis/dv/?sites=...&parameterCd=00060&statCd=00003&startDT=YYYY-MM-DD&endDT=...&format=json|rdb|waterml,2.0`. — [dv-service docs](https://waterservices.usgs.gov/docs/dv-service/_print)
- WaterServices is to be decommissioned in Q1 2027, with one bulletin giving February 22, 2027. A 2-second delay starts Nov 16, 2026, rising to 10 s on Jan 11, 2027, with redirects and outages around Jan 27 and Feb 15, 2027. `/dv` is replaced by `/daily`. — [USGS blog: waterservices decom](https://waterdata.usgs.gov/blog/api-waterservices-decom); [degradation post](https://waterdata.usgs.gov/blog/wdfn-waterservices-degradation/); [GovDelivery bulletin](https://content.govdelivery.com/accounts/USDOIGS/bulletins/42b03d7). **Build on the OGC API now.**

#### Code meanings
- Status code `Ice` means "Value is affected by ice at the measurement site." The legacy help page now redirects into api.waterdata.usgs.gov. — [status codes (redirecting)](https://help.waterdata.usgs.gov/codes-and-parameters/instantaneous-and-daily-value-status-codes)
- Daily remark codes: `e` = edited or estimated by USGS personnel and write protected; `&` = computed from affected unit values; `E` = computed from estimated unit values. — [dv_rmk_cd](https://help.waterdata.usgs.gov/codes-and-parameters/daily-value-qualification-code-dv_rmk_cd)
- In practice, ice-affected daily discharge often shows as estimated, or the provisional value is suppressed with status "Ice". USGS explains that when ice affects the stage-discharge relation the values are typically removed ("screened"), and winter flows are estimated by flow routing, regression and under-ice measurements. — [USGS NJ WSC explainer](https://www.usgs.gov/centers/new-jersey-water-science-center/how-does-ice-rivers-and-streams-affect-usgs-streamflow-data); [USGS web flags blog](https://waterdata.usgs.gov/blog/webflags)
- The NWIS reference list of stream control conditions (e.g. ice cover, anchor ice, shore ice) recorded with field measurements is a second ice signal tied to crew visits. — [NWIS Control Conditions list](https://water.usgs.gov/XML/NWIS/4.11/ReferenceLists/ControlConditionsList.html)
- The `field-measurements` collection exists in the new API and probably carries control-condition info per visit (not verified). — [field-measurements schema](https://api.waterdata.usgs.gov/ogcapi/v0/collections/field-measurements/schema)
- USGS methods literature on ice-affected records: Melcher and Walker (1992), WSP 2378, which evaluated 17 estimation methods; it finds subjective techniques comparable to analytical ones on average but less consistent. — [WSP 2378](https://pubs.usgs.gov/wsp/2378/report.pdf); [Walker 1991](https://pubs.usgs.gov/publication/70016656)

#### NSIDC G01377, Global Lake and River Ice Phenology Database v1
- Freeze and thaw/breakup dates for 865 Northern Hemisphere lakes and rivers. 542 have records longer than 19 years (370 in North America), 249 longer than 50 years, and 66 longer than 100 years. — [NSIDC G01377](https://nsidc.org/data/g01377/versions/1); [data.gov](https://catalog.data.gov/dataset/global-lake-and-river-ice-phenology-database-version-1-82c88)
- The river count is not broken out in the search results. Most records are lakes and many end in the 1990s–2000s, so overlap with NIMS webcam years (about 2020+) is likely tiny.

#### Alaska
- **NWS APRFC Breakup Database:** `https://www.weather.gov/aprfc/breakupDB?site=<id>`. Browse by region, then river, then location; it gives a breakup dates table with start and end year selectors. No bulk export is documented on the page. — [APRFC breakupDB](https://www.weather.gov/aprfc/breakupDB?site=469). Previous-season summaries are at [BreakupSummaryPrev](https://www.weather.gov/aprfc/BreakupSummaryPrev). Spring outlook PDFs use medians for 1980–2023 at sites with 5 or more years. — [RVAAK 2024-05-25](https://www.weather.gov/media/aprfc/BreakupProducts/RVAAK_ACR_20240525.pdf)
- **ABoVE "River Ice Breakup and Freeze-up Stages, Yukon River Basin, Alaska, 1972–2016"** (Brown, Brinkman, Verbyla 2019): day of year of breakup and freeze-up stages for Yukon and Tanana reaches, visually interpreted from Landsat. It is a single 56 KB CSV, DOI [10.3334/ORNLDAAC/1697](https://doi.org/10.3334/ORNLDAAC/1697). It ends in 2016, so it is only useful for climatology checks. — [Earthdata](https://www.earthdata.nasa.gov/data/catalog/ornl-cloud-river-ice-breakup-freezeup-1697-1)

#### CRREL Ice Jam Database (USACE ERDC-CRREL)
- About 15,000 US ice-jam records with river, location, HUC, **USGS gage number**, jam type and date, browsable by map or text query. — [archived CRREL page](https://webarchive.library.unt.edu/eot2008/20090109022901/http:/www.crrel.usace.army.mil/icejams/page2.htm); [CRREL CR99-02](https://coldregionsresearch.tpub.com/CR99_02/CR99_020007.htm)
- Still referenced as live by the Montana state site. — [Montana MSL ice jams](https://msl.mt.gov/geoinfo/water_information_system/river_hazards/ice_jams)
- The current URL was **not confirmed** by search. Verify the live host (commonly cited as `icejam.sec.usace.army.mil`) before relying on it.
- Use: a jam date at a NIMS gage proves ice was present (event-level positives, especially breakup).

#### Canada, HYDAT (for border rivers such as the Red River of the North, St. Lawrence and Saint John)
- The WSC CSV symbol column codes are A = partial day, **B = ice conditions**, D = dry, E = estimated. — [WSC CSV help](https://wateroffice.ec.gc.ca/download/csv_help_e.html)
- The WSC FAQ describes an "ICE" grade (code 10) as ice conditions possibly causing backwater that affects the stage-discharge relation. — [WSC FAQ](https://wateroffice.ec.gc.ca/contactus/faq_e.html)
- OGC API access: `https://api.weather.gc.ca/collections/hydrometric-daily-mean`. — [MSC GeoMet hydrometric-daily-mean](https://api.weather.gc.ca/collections/hydrometric-daily-mean?lang=en)

### Inferences
- **How USGS "Ice" differs from visible ice (main pitfall).** "Ice" marks rating-curve effects, judged from stage behaviour, field measurements and nearby temperatures. It:
  - can start before full visible cover (anchor ice or frazil raising the stage);
  - can persist after the surface looks open (downstream jams causing backwater, or the hydrographer's conservative end date);
  - is often assigned or revised during annual record review, so very recent winters may be provisional or incomplete.

  Expect systematic offsets of days to weeks. Report bias (signed mean error) separately from MAE, and say the reference measures a related but different quantity. Compare only approved water years where possible (`approval_status = Approved`).
- **Small-stream caveat:** some gages lose the "Ice" flag for parameters other than discharge, or report stage only. Filter to sites whose discharge series carries `Ice` in at least some winters.
- **Hierarchy of references:**
  1. Held-out human labels of webcam frames, which measure the actual target. Have a person label one frame per day across complete winters for about 20–30 cameras on held-out rivers. This is the gold standard and is cheap: about 150–200 labels per winter-camera, and only the transition weeks need dense labelling.
  2. USGS `Ice` qualifier (dense and nationwide, but a proxy).
  3. Event-level checks: APRFC breakup dates and CRREL jams.
  4. Satellite products (MODIS or Sentinel-1) where the river is wide enough.

### Gaps
- The exact list of possible `qualifier` values in the new API daily collection (e.g. whether the string is `ICE`, `Ice`, or code arrays such as `["ICE","ESTIMATED"]`) was not retrieved. Query a known northern gage for a recent winter and look at the distinct values before writing parsers.
- No USGS policy document found that states how the start and end of ice-affected periods are chosen, or the typical review lag. I found no reliable source quantifying the lag.
- APRFC site IDs and the breakup definition (first movement vs ice-out) are not documented on the fetched page; check its "High Water Level Terminology" link.
- I did not verify how many of the ~300 NIMS cameras sit at Alaska APRFC breakup sites or at CRREL jam gages.

## 4. How to evaluate

### Takeaway
Report two levels: (a) daily-state agreement (balanced accuracy, F1 or kappa on days with valid frames, against held-out human daily labels and against USGS "Ice"), and (b) event-date error (MAE and signed bias in days for ice-on, ice-off and season duration), with event detection rates. Use leave-river-out splits and a site-clustered bootstrap for confidence intervals, plus explicit rules for partial winters, missing data and multiple cycles.

### Cited Findings
- Leave-one-site-out cross-validation plus ablation is the design used by the HMM lake-ice precedent. — [Azarderakhsh et al. preprint](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-6116/)
- "Unresolved event" rates matter: the threshold baseline left 89% of breakups unresolved. Always report the detection rate alongside MAE. — [same](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-6116/)
- Gap-aware date uncertainty: a half-revisit-interval bound (Azarderakhsh et al.), or a spline confidence interval that widens over gaps (PhenoCam). — [EGUsphere](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-6116/); [PhenoCam PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC5848786)
- The GCOS target for ice-on/off is ±2 days at daily resolution. — [Tom et al. 2020](https://mdpi-res.com/d_attachment/remotesensing/remotesensing-12-03555/article_deploy/remotesensing-12-03555.pdf)
- No-freeze winters as a false-positive test: the four Lake George winters. — [EGUsphere](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-6116/)

### Inferences (protocol)
- **Units:** camera × winter (Oct 1 to Jun 30, or water year). Splits are by river or site, as in the classifier evaluation. Calibration and HMM hyperparameters are fit only on training rivers.
- **Daily-state metrics:**
  - balanced accuracy and Cohen's κ for the HMM posterior argmax against references;
  - Brier score and reliability for daily P(ice);
  - for comparability, also report the per-photo result to show the HMM doesn't hurt.
- **Date metrics:**
  - For each event type: MAE, median absolute error, signed bias, and the share within ±2, ±5 and ±10 days.
  - Detection: precision and recall of events (an event matches if within a tolerance window, e.g. 15 d).
  - False ice-on in no-ice winters or sites.
- **Multiple freeze-thaw cycles:**
  - Define primary ice-on as the start of the longest, or first sustained (k days or more), ice run, and final ice-off as the end of the last sustained run.
  - Also score "number of ice runs" and total ice days, which is robust to ambiguous multiple cycles.
  - Match reference runs to predicted runs one-to-one (Hungarian matching on date distance) for a secondary multi-event score.
- **Partial or intermittent winters:**
  - Flag as "censored" any winter where the camera starts after freeze-up or ends before breakup, or where a gap of more than G days (e.g. 7) brackets the event.
  - Report the event as an interval [last open day observed, first ice day observed] and score it as correct if the reference falls inside. Report the interval width, as in the half-revisit bound.
- **Missing frames:**
  - Night is handled by daily aggregation.
  - Outages: the HMM skips emissions. Report the share of days with no frames, and stratify error by gap length.
  - Also stratify by snow-covered vs bare ice, and by fog or glare if metadata allow.
- **Uncertainty:**
  - Use a site-clustered (block) bootstrap: resample rivers or cameras with replacement, recompute MAE and κ, and give 95% CIs. Resampling individual days or photos understates the variance because errors are strongly autocorrelated within a site.
  - Use a paired bootstrap for method comparisons (HMM vs threshold).
- **Sensitivity:** vary k (persistence days), the HMM stay probability and the emission temperature, and show date MAE is stable. This defends against "tuned to the test set" criticism.

### Gaps
- No published benchmark found for webcam river-ice date error against USGS ice qualifiers, so there is no external number to compare with. That is itself a contribution.

## 5. Climate relevance (Climate Change AI framing)

### Takeaway
River ice is shrinking measurably. Yang, Pavelsky and Allen (2020, *Nature*) report a 2.5-percentage-point global decline over 1984–2018 and project 7.3 to 16.7 fewer ice days by late century, with Alaska and the northeastern US among the hotspots. Ground-level, daily, many-site phenology is exactly the observation gap that satellites (cloud-limited, unable to see narrow rivers) leave, and it matters for ice-jam flood hazard and northern transport.

### Cited Findings
- **Yang, Pavelsky and Allen (2020), "The past and future of global river ice", *Nature*, doi:10.1038/s41586-019-1848-1:**
  - over 400,000 clear-sky Landsat images (1984–2018);
  - mean global decline of 2.5 percentage points in river ice extent;
  - their model cut bias 87% relative to the 0 °C isotherm approach;
  - projected mean ice duration falls 16.7 d (RCP 8.5) or 7.3 d (RCP 4.5) for 2080–2100 vs 2009–2029;
  - about 6.10 ± 0.08 days of ice loss per 1 °C;
  - largest historical declines in the Tibetan Plateau, eastern Europe and Alaska; future declines largest in the Rocky Mountains, northeastern US, eastern Europe and Tibet.

  — [MODIS science team abstract](https://modis.gsfc.nasa.gov/sci_team/pubs/abstract_new.php?id=39816); [UNC news](https://www.unc.edu/posts/2020/01/02/new-study-estimates-the-global-extent-of-river-ice-loss-as-earth-warms/)
- The study focused on relatively large rivers, and small rivers are also strongly affected. That is the niche where webcams at USGS gages add value. — [Eos](https://eos.org/articles/river-ice-is-disappearing)
- The EPA climate indicator "Ice breakup in two Alaskan rivers" (Tanana at Nenana and Yukon at Dawson) uses Nenana Ice Classic, APRFC and NSIDC records. — [EPA indicator technical documentation](https://www.epa.gov/sites/production/files/2021-03/documents/river-ice_td.pdf); [EPA Alaskan rivers indicator](https://19january2025snapshot.epa.gov/climate-indicators/alaskan-rivers)
- Alaska breakup trends from MODIS: about −0.6 d/yr in some regions. — [thesis](https://core.ac.uk/download/225546062.pdf)
- Ice and ice-affected streamflow are a known problem for USGS discharge records, since winter flows are estimated. — [USGS NJ WSC](https://www.usgs.gov/centers/new-jersey-water-science-center/how-does-ice-rivers-and-streams-affect-usgs-streamflow-data)

### Inferences
- **CCAI framing:**
  1. Monitoring a climate indicator (GCOS lists lake ice as an essential climate variable; river ice phenology is analogous) at about 300 sites at once.
  2. Operational value: an ice-state flag could help hydrographers time ice-affected periods sooner (a "decision support for streamflow records" angle), and could help ice-jam flood awareness.
  3. Cheap reuse of existing public infrastructure.
- Don't claim trends: NIMS imagery covers only a few winters. Frame the paper as a baseline, a method, and validation for future trend detection.

### Gaps
- I did not confirm whether GCOS formally lists river ice (vs lake ice) as an ECV product; the ±2 d requirement is cited for lake ice.

## 6. Recommendation: the most defensible minimal pipeline for a workshop paper

### Takeaway
Daily-aggregate calibrated scores, decode with a two-state sticky HMM (forward-backward for daily posteriors, Viterbi plus k-day persistence for dates), and compare against threshold and threshold-plus-persistence baselines (optionally PELT). Validate on (i) human daily labels for about 20–30 held-out camera-winters and (ii) USGS `Ice` qualifiers via the new OGC `/daily` API for all cameras. Report daily κ / balanced accuracy, date MAE and bias with detection rates, and site-clustered bootstrap CIs.

### Cited Findings
- The HMM-over-probabilities design beat fixed thresholds by about 3x in date MAE in the closest precedent. — [EGUsphere 2026-6116](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-6116/)
- PELT with a minimum segment length is an accepted camera-phenology change-point baseline. — [PhenoCam PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC5848786)
- The OGC daily API is the only future-proof USGS access, since legacy WaterServices retire in early 2027. — [USGS blog](https://waterdata.usgs.gov/blog/api-waterservices-decom)
- Realistic error ranges from satellites are 5–16 d, against a ±2 d GCOS goal. — [Blaskey et al.](https://essopenarchive.org/doi/full/10.22541/essoar.172954196.61576186/v1); [ESSD 2026](https://essd.copernicus.org/articles/18/2703/2026/); [Tom et al. 2020](https://mdpi-res.com/d_attachment/remotesensing/remotesensing-12-03555/article_deploy/remotesensing-12-03555.pdf)

### Inferences (concrete pipeline; all CPU-feasible)
1. **Score:** use existing embeddings plus the classifier, embedding new frames on Colab T4 only for missing winters.
2. **Calibrate:** fit isotonic or Platt calibration on training-river crew-visit labels.
3. **Aggregate daily:** take the mean logit over daylight frames. Record n_frames, and drop frames flagged dark, foggy or obstructed if a quality score exists.
4. **Decode:** run the two-state HMM with the scaled-likelihood emission, tempered for correlated frames. Use stay probability 0.98 (sensitivity range 0.95–0.995) and EM on training rivers only. Optionally gate ice transitions by month, or by freezing degree-days from a gridded temperature product (e.g. Daymet or PRISM), which the precedent shows reduces false ice.
5. **Extract events:**
   - ice-on and ice-off with a k = 7 day persistence rule on the posterior;
   - censoring intervals around gaps;
   - number of ice runs and total ice days.
6. **Validate:**
   - (a) human daily labels on held-out rivers (gold);
   - (b) the USGS `qualifier` containing ice on 00060 daily mean, approved years, as a proxy;
   - (c) spot checks against APRFC breakup dates (Alaska cameras) and CRREL jams.
7. **Report:**
   - a table of methods × {daily κ, Brier, ice-on MAE/bias, ice-off MAE/bias, detection rate, false ice-on in no-ice winters}, with 95% site-clustered bootstrap CIs;
   - a figure of example camera-winters showing raw scores, the HMM posterior, and reference bars.

### Expected pitfalls
- **Reference mismatch:** USGS `Ice` measures hydraulics, not appearance, and is assigned in review, so expect bias. Don't call the gap between the two "error" without the human-label set.
- **Provisional data:** recent winters may lack ice qualifiers or be revised. Filter by `approval_status`.
- **Snow on the bank, or a snow-covered camera lens:** these can look like ice, and fog or glare can look like water. Daily aggregation reduces this but correlated multi-day weather (a week of fog) defeats it. The HMM only helps if the errors are short.
- **Partial ice (border ice, frazil):** the binary state is ambiguous during freeze-up, which is the main reason freeze-up error is larger everywhere. Consider a three-state model, or report freeze-up as an interval.
- **Camera moves, repositioning or zoom changes** mid-winter cause step changes in scores. A change-point detector on the embeddings themselves can flag them.
- **Leakage:** tuning k or the stay probability on test rivers. Fix them on training rivers and report sensitivity.
- **Autocorrelation:** day-level bootstrap gives CIs that are too narrow. Use site clustering.
- **Day boundaries:** use local solar or local standard time, not UTC, when binning hourly frames into days.
- **Legacy API shutdown:** code against `api.waterdata.usgs.gov/ogcapi/v1` now; WaterServices slows from Nov 16, 2026 and shuts in Q1 2027.

### Gaps
- The exact string format of ice qualifiers in the new API, and the per-site coverage of `Ice` flags across the ~300 NIMS gages, need an empirical pull.
- No source quantifies the typical offset between USGS ice-affected periods and visible ice. The paper could measure it, which is a secondary contribution.
