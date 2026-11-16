# Let USGS field notes label river ice

Connor's best plan has a gate at each step, and the first gate is a count. He should spend **Nov 17–22, 2026 on paperwork and reading only**: the Research Plan plus Forms 1, 1A and 1B must be signed and dated before he downloads anything. On the first day of experimentation he should then measure the one number that decides whether the project works: **how many USGS field visits with an ice or clear `control_condition` have a webcam photo within an hour**. If that count clears a threshold he writes into his plan in advance, he builds a binary Ice-Cover-vs-Clear dataset on his laptop. He then trains a ladder of models on Colab: a freezing-degree-day (FDD) baseline, then a frozen CNN plus logistic regression, then a fine-tuned CNN (LP-FT), then an image+FDD fusion model. Every model is scored with site-grouped cross-validation, a locked set of held-out sites used exactly once, and site-level bootstrap confidence intervals. Finishing data work by **Dec 20** leaves time before regional registration deadlines, which in the examples found fall between **Jan 10 and Feb 28, 2027**, and well before the **Apr 12** cutoff for affiliated fairs. The project is worth doing because no ISEF project in 2022–2026 has done camera-based river-ice classification. The closest research model, RIce-Net, trained at selected stations and tested transfer on just one unseen station. That leaves free labels from USGS field notes, many held-out sites and a physics baseline as a defensible contribution. Three things remain unknown: the real paired-visit yield, the full `control_condition` vocabulary, and when "experimentation" legally begins for a computational project. The AI-run pilot (17 visits, about 13 of 17 labels correct) only showed the idea is feasible. It is not Connor's data, and he must redo it himself.

## Five forms, dated before the first download

The 2026–27 International Rules require five documents for every project: **Form 1 (Checklist for Adult Sponsor), Form 1A (Student Checklist), the Research Plan/Project Addendum, Form 1B (Approval Form) and Form 2A (Student Support Disclosure)** ([Rules 2026–27, p.5](https://www.trine.edu/science-fair/ISEF%20Rules%202026-2027.pdf)). Four of them must exist before experimentation. The adult sponsor completes Form 1 "BEFORE experimentation", the student completes Form 1A "BEFORE experimentation", and the plan "must be written BEFORE experimentation". On Form 1B, the student and parent signature lines read "(Must be prior to experimentation.)" ([Rules, pp.30–33](https://www.trine.edu/science-fair/ISEF%20Rules%202026-2027.pdf)). Form 2A is new this year and "can be filled out before or after experimentation" ([Rule Modifications 2026–27, p.3](https://sspcdn.blob.core.windows.net/files/Documents/SEP/ISEF/2027/Rules/FINAL-Rule-Modifications-for-2026-27.pdf)). Two form names also changed this year. The old Form 1C is now **Form 2C**, and the Qualified Scientist form is now **Form 2B**. Older guides that still say "1C" are out of date.

The project does **not** need SRC prior approval. Prior approval applies only to human participants, vertebrate animals, hazardous biological agents and tissue ([Rules p.5 #4](https://www.trine.edu/science-fair/ISEF%20Rules%202026-2027.pdf)), and studies of publicly available pre-existing datasets are exempt from human-participant review ([Rules p.8](https://www.trine.edu/science-fair/ISEF%20Rules%202026-2027.pdf)). On Form 1A, Connor should answer item 7 "No" with a tentative start date and tick "publicly available" in item 10. The SRC still has to review every project "after experimentation and before competition" ([Rules p.22](https://www.trine.edu/science-fair/ISEF%20Rules%202026-2027.pdf)), and it checks "research dates, and pre-approval dates." A signature dated after the first notebook entry containing data is exactly the kind of error it catches. **Form 2C** is needed only if work is "conducted or mentored either virtually or on site" at an institution or any site other than home, school or field ([Rules p.5 #10](https://www.trine.edu/science-fair/ISEF%20Rules%202026-2027.pdf)). A university or USGS scientist advising Connor by video call would probably trigger it. Using Colab alone should not, though the rules do not address cloud tools directly. Continuation projects need Form 7, which does not apply here, and no research done before January 2026 may be included ([Rules p.3 #4](https://www.trine.edu/science-fair/ISEF%20Rules%202026-2027.pdf)).

The Research Plan now has **seven required parts**: Rationale; Research Question/Hypotheses/Expected Outcomes; List of Materials; Procedures; Risk and Safety; **Data Analysis**; and Bibliography ([Rule Modifications p.1](https://sspcdn.blob.core.windows.net/files/Documents/SEP/ISEF/2027/Rules/FINAL-Rule-Modifications-for-2026-27.pdf)). The only instruction for Data Analysis is "Describe the procedures you will use to analyze the data/results" ([Rules p.32](https://www.trine.edu/science-fair/ISEF%20Rules%202026-2027.pdf)). The plan cannot change once Connor has competed, and "the approved research plan must include any and all phases of the project to be conducted" ([Rules p.5 #8](https://www.trine.edu/science-fair/ISEF%20Rules%202026-2027.pdf)). So his Data Analysis section should name, in his own words, every analysis he might run:

- the label mapping and the photo-matching time window
- the quality filters
- the rule and random seed for choosing held-out sites
- the grouped cross-validation scheme
- the metrics and baselines
- the bootstrap confidence intervals
- the go/no-go thresholds and their fallbacks
- optional "stretch" analyses, such as the RIce-Net weights comparison or the 3-class analysis, labelled as optional

Changes made before the fair go into an addendum. Changes after the fair are not allowed.

Generative AI is a disqualification risk if handled carelessly. "The inappropriate use of Artificial Intelligence (AI)" is grounds to fail to qualify, and a student "may not use generative AI to write the research plan, abstract, poster or to create citations" ([Rules p.3](https://www.trine.edu/science-fair/ISEF%20Rules%202026-2027.pdf)). Form 2A asks which AI tools were used, on which parts of the project, together with an "AI Prompt Log containing the prompts and responses", or a summary if no log exists ([Rules p.34](https://www.trine.edu/science-fair/ISEF%20Rules%202026-2027.pdf)). This affects how Connor treats the AI-run pilot. During planning, an AI assistant paired 17 USGS field visits with webcam photos and judged about **13 of 17 labels clearly correct**; 13 of 16 Minnesota Ice-Cover visits had a photo within 30 minutes. That pilot told everyone the idea is feasible. It is **not Connor's data**. It happened before his forms existed and was not done by him. He should not reuse its files, should mention it in Form 2A as AI help in the feasibility stage, keep a prompt log from day 1, and repeat the pairing himself as his own week-1 pilot gate.

The rules do not define **when "experimentation" begins** for a purely computational project on public data. It could be the first download, the first exploratory look at the data, or the first model run. Connor should email the regional fair's SRC chair on Day 1 and file the reply in his notebook. Until he has an answer, the safe line is this. Reading documentation and papers, signing up for the API key and looking at public HIVIS camera pages the way anyone reads a website count as background research. Saving API records or images, running scripts against the data services and building any data table count as data collection. The plan can still be written with confidence before any data is touched, because the earlier audit already confirmed that the labels and the camera archive exist.

## Count the paired visits before collecting anything else

The first experimental question is not "does the CNN work?" but "**how big is the dataset?**" The estimates in the research disagree by more than a factor of ten. The modelling notes assumed roughly 300–1,500 images from 30–60 cameras. A rough calculation in the data-pipeline notes gives about 2,000–4,000 paired visits, with ice classes making up 25–45%. The earlier feasibility audit estimated 700–1,400 ice-labeled visits plus a similar number of clear visits, and set a **kill threshold of fewer than ~150 ice-labeled frames**, below which this stops being a CNN project. Two facts bound the answer. On the label side, USGS logged **4,084 "Ice - Cover", 2,684 "Ice - Shore" and 223 "Ice - Anchor" discharge measurements at 2,668 sites** between October 2023 and April 2026 ([USGS field-measurements API](https://api.waterdata.usgs.gov/ogcapi/v0/collections/field-measurements/items?control_condition=Ice%20-%20Cover&parameter_code=00060&f=json)). On the camera side, a planning snapshot of the [NIMS camera list](https://api.waterdata.usgs.gov/docs/nims) had about 1,422 cameras. Of those, **589 have a USGS site number, are not hidden and sit at latitude ≥ 42° or in Alaska**: Wisconsin 250, Minnesota 83, New York 62, Alaska 39 and the rest spread across other states. Only 241 of the 589 existed before October 2023, and 384 before October 2024. Visits are sparse at any one site: the Rum River gage had 24 visits from late 2023 to 2026, about 10 a year. The camera history therefore limits the dataset more than the label history does.

The order of work follows from this. The plan is laid out so that each step writes a file the next step reads, and any step can be re-run on its own. Everything except model training fits on the 5.8 GB laptop if images are loaded one at a time rather than all at once.

| Step | What it produces | Purpose / gate |
|---|---|---|
| 1. API key (can be requested during the paperwork week) | Key stored in a Windows environment variable, never in code or git | Without a key, the shared limit ran out during planning (HTTP 429) |
| 2. Hand exploration, ~1 hour, first experimentation day | Notebook table of 5 visits matched to photos by hand | Builds the intuition the scripts depend on, and checks the UTC/local-time conversion |
| 3. Camera list | `cameras.json`, then a filtered cold-region camera table | Defines the sites the project can use |
| 4. Labels | Raw field-measurement pages, then one row per visit | Deduplicated to one row per `field_visit_id`; Nov–Apr only |
| 5. Intersection count | Visits at camera sites, by class and winter | **Gate G1a**: is the threshold in the plan met? |
| 6. Pilot pairing, one state and one winter (MN 2024–25) | About 50 pairs, viewed as a contact sheet | **Gate G1b**: photo found for ≥ 60% of visits, labels agree with the photo ≥ 75% |
| 7. Full pairing and 720-px download | `manifest.csv`, image folder | Can be resumed after interruption; runs unattended |
| 8. Quality filter and overlay crop | QC columns plus a pass/fail flag | Removes night, fog and blank frames |
| 9. Temperature and AFDD | One CSV per weather station; AFDD joined to each visit | Physics baseline input |
| 10. Lock the held-out sites, then the CV folds | Split column committed to git | Must happen before any model sees an image |
| 11. Package for Colab | One zip of pre-resized images plus the manifest | Upload to Drive |

### Getting and using the API key

Sign up at **https://api.waterdata.usgs.gov/signup/**. The key is issued through api.data.gov, arrives by email and needs no approval step ([USGS agent integration guide](https://api.waterdata.usgs.gov/docs/agents/index.html.md)). It can be sent either as an `api_key=` URL parameter or as an `X-Api-Key` header. The header is better because it "keeps it out of logged URLs." The USGS migration guide warns that "If you're going to make more than a few queries per hour, you'll need to provide an API key" ([USGS migration guide](https://api.waterdata.usgs.gov/docs/ogcapi/migration)). Limits are counted per IP address per hour ([dataretrieval-python intro](https://doi-usgs.github.io/dataretrieval-python/examples/USGS_WaterData_Introduction_Examples.html)). During planning, requests without a key came back as HTTP 429 with `X-Ratelimit-Limit: 1000` on the data API and 2000 on NIMS, and a `Retry-After` of about 7 minutes. No official limit for keyed use was found ([USGS API keys doc](https://api.waterdata.usgs.gov/docs/ogcapi/keys/)). Connor's first keyed call should therefore print the `X-RateLimit-Limit` and `X-RateLimit-Remaining` headers, and his scripts should wait the full `Retry-After` time whenever they get a 429. Because the repository will be on GitHub, the key belongs in an environment variable set once with `setx`, and nowhere in the code.

### Field measurements: the label source

By hand, Connor should open the collection in a browser with `f=html` (readable) or `f=csv` (opens in Excel) ([OGC API docs](https://api.waterdata.usgs.gov/docs/ogcapi/)). For example: `https://api.waterdata.usgs.gov/ogcapi/v0/collections/field-measurements/items?f=html&monitoring_location_id=USGS-05286000&time=2024-11-01/2025-04-30&properties=time,control_condition,reading_type,field_visit_id&api_key=KEY`. The columns that matter are `monitoring_location_id`, `field_visit_id`, `time` (always UTC), `control_condition`, `reading_type`, `parameter_code`, `approval_status` and `measurement_rated`. Any returned property can also be used as a filter. `limit` goes up to **50,000** rows per page, and `bbox`, `properties` and `skipGeometry` are supported ([dataRetrieval argument list](https://rdrr.io/pkg/dataRetrieval/man/read_waterdata_field_measurements.html)).

By script, Connor has two options:

- **Filtered queries.** Make one call per `control_condition` value per winter per bounding box, for example `bbox=-125,41,-66,49.5` plus a separate Alaska box. That is about 32 calls plus extra pages.
- **Site-list queries.** Query by `monitoring_location_id` for the camera sites, in chunks of at most 250 IDs, with no condition filter. This also captures null and unusual values, which are worth reporting.

Either way, the script must follow the `rel="next"` link until no link remains, rather than building page offsets itself, because the links carry an opaque cursor ([OGC API docs](https://api.waterdata.usgs.gov/docs/ogcapi/)). The query that actually worked during planning used `time=` rather than the generic `datetime=` and ran on the `/ogcapi/v0/` path. The migration guide moves endpoints to `/ogcapi/v1/` ([migration guide](https://api.waterdata.usgs.gov/docs/ogcapi/migration)). Use v1 first and fall back to v0 if it returns 404.

Three cleaning rules matter:

- **One visit produces several records.** At Rum River, 80 records came from 24 visits, with reading types `ReferencePrimary`, `MeanGageHeight` and `Discharge`. Keep one row per `field_visit_id`, and drop any visit whose records disagree about the condition.
- **Watch for placeholder times.** Old records sometimes carry date-only times that land on local midnight. Drop any visit at exactly 00:00 local time.
- **Restrict every class to November–April.** If clear visits came from summer, the model could learn the season instead of the ice.

The full `control_condition` vocabulary is **unverified**, because the [schema page](https://api.waterdata.usgs.gov/ogcapi/v0/collections/field-measurements/schema?f=html) returned 429 during planning. Values actually observed so far are "Clear", "Ice - Cover", "Ice - Shore", "Ice - Anchor", "Debris - Light/Moderate/Heavy", "Vegetation - Light/Moderate", "Scour control changed" and null ([USGS 04086600 records](https://api.waterdata.usgs.gov/ogcapi/v0/collections/field-measurements/items?monitoring_location_id=USGS-04086600&f=json&limit=200); [Measurements examples](https://doi-usgs.github.io/dataretrieval-python/examples/USGS_WaterData_Measurements_Examples.html)). The legacy code list is at [help.waterdata.usgs.gov](https://help.waterdata.usgs.gov/codes-and-parameters/rating-control-condition-code-control_type_cd).

The label-mapping decision belongs in the plan. **Control condition describes the hydraulic control section, which may not be in the camera's view.** That gap is the main source of label noise. The cleanest primary target is **"Ice - Cover" = ice versus Nov–Apr "Clear" = open**. "Ice - Shore" is genuinely ambiguous: a camera may show a band of shore ice, or nothing at all. It is better run as a pre-registered secondary analysis (score shore-ice images with the binary model, or merge them into ice as a sensitivity check) than mixed into the main labels. "Ice - Anchor" is rare and can be merged into ice or dropped. Debris and vegetation visits are excluded.

### NIMS camera list: the site list

By hand, Connor can look at any camera in HIVIS, the public map viewer at https://apps.usgs.gov/hivis ([HIVIS doc](https://api.waterdata.usgs.gov/docs/nims/hivis/)). Per-camera pages have the form `https://apps.usgs.gov/hivis/camera/MN_RUM_RIVER_NEAR_ST_FRANCIS_MN`. The viewer's controls could not be inspected during planning, because the page is drawn by JavaScript.

By script, `GET https://api.waterdata.usgs.gov/nims/v0/cameras` returns every camera in one JSON array and uses the same key ([NIMS API docs](https://api.waterdata.usgs.gov/docs/nims)). Filter by site with `siteId=05286000`: the NWIS number without the "USGS-" prefix, and the parameter is not called `nwisId`. Useful fields include `camId`, `nwisId`, `lat`, `lng`, `tz`, `stateAbrv`, `createdDate`, `hideCam`, `smallDir` (the 720-px folder) and `ingest.intr` (the capture interval: 60 minutes for most cameras, 15 or 5 for some). Two traps:

- **One site can have several cameras.** The AI pilot kept only the first camera per site. Connor's version should pair each visit with every camera at the site, keep the photo with the smallest time gap, and record `camId`.
- **`createdDate` can differ from the first image.** Check real winter coverage by listing one image per camera per winter on S3.

### S3 image archive: the photos

By hand, the bucket can be listed in a browser with no login. For example: `https://usgs-nims-images.s3.amazonaws.com/?list-type=2&prefix=720/MN_RUM_RIVER_NEAR_ST_FRANCIS_MN/&start-after=720/MN_RUM_RIVER_NEAR_ST_FRANCIS_MN/MN_RUM_RIVER_NEAR_ST_FRANCIS_MN___2025-01-14T14-00-00Z.jpg&max-keys=20`. This returns XML with `Key`, `LastModified` and `Size`. Adding a `Key` to the bucket URL opens that image. The bucket has five top-level folders: `720/`, `overlay/`, `temp/`, `thumbnail/` and `timelapse/`. One frame in each size:

| Folder | Pixels | Size |
|---|---|---|
| `overlay/` | 2688×1520 | ~485 KB |
| `720/` | 720×407 | ~56 KB |
| `thumbnail/` | 300×170 | ~10 KB |

Use `720/` throughout. **Filename times are UTC.** For one Minnesota frame, the burned-in overlay read 10:00:02 CST for a key stamped `16-00-02Z`, and S3 `LastModified` trailed every filename time by 10–55 seconds. This is confirmed on one camera only. Sequences have gaps (for example 17:00, 18:00 and 20:00 UTC missing on one January day), and capture schedules vary: Rum River records daylight hours only, Kinnickinnic records around the clock, and one Alaska camera takes one image a day.

**The hand check Connor should do for at least five visits:**

| Step | Action |
|---|---|
| 1 | Find a visit in the API HTML view and note its UTC time |
| 2 | Convert to local time (CST = UTC−6, CDT = UTC−5, AKST = UTC−9) |
| 3 | Build the S3 listing URL with `start-after` set to the visit time minus 60 minutes |
| 4 | Open the closest image and confirm that the overlay clock matches the conversion and the scene matches the label |
| 5 | Log site, visit time, image key, time gap, label and "agree?" in the notebook |

By script, the same procedure is applied to every visit:

- List all images within ±60 minutes of the visit and pick the smallest gap.
- Record the signed gap and the number of candidate images.
- Treat pairs within 30 minutes as the high-confidence subset.
- Make requests one at a time, or with at most 4–8 threads, roughly 1–2 per second, and retry on S3 "SlowDown" errors.

This took about 1.1 seconds per visit during planning. **The bucket has no AWS Open Data registry entry**, so anonymous listing is an undocumented convenience. The documented route is NIMS `/listFiles`, which takes the key, `after`/`before` filters and up to 50,000 file names per call ([NIMS API docs](https://api.waterdata.usgs.gov/docs/nims)). For 4,000 images, storage is about 220 MB, and the S3 matching takes about 75 minutes on one thread.

### Iowa Environmental Mesonet: the physics input

Iowa Environmental Mesonet (IEM) daily summaries for airport (ASOS) weather stations are free, need no key, return CSV and were current to the planning date. A request looks like `https://mesonet.agron.iastate.edu/cgi-bin/request/daily.py?network=MN_ASOS&stations=ANE&sts=2024-10-01&ets=2024-10-05&var=max_temp_f&var=min_temp_f&format=csv`. The service asks for **sequential requests with a 2-second sleep** ([IEM daily.py help](https://mesonet.agron.iastate.edu/cgi-bin/request/daily.py?help)). Station lists with coordinates and archive start dates are at `https://mesonet.agron.iastate.edu/geojson/network/MN_ASOS.geojson`.

The plan:

- Match each site to the nearest station within 50 km whose archive starts by October 2022.
- Request each station once for 2022-10-01 to 2026-04-30. About 200 stations at 2 seconds each takes about 7 minutes.
- If IEM fails, use NOAA GHCN-Daily through the [NCEI Access Data Service](https://www.ncei.noaa.gov/access/services/data/v1?dataset=daily-summaries&stations=USW00014922&startDate=2025-01-01&endDate=2025-01-03&dataTypes=TMAX,TMIN,TAVG&units=metric&format=csv). It also needs no key. Its TAVG column came back empty, so compute the daily mean from TMAX and TMIN.
- Do not use Daymet as the main source. Its data end on 2025-12-31, so it cannot cover winter 2025–26.

**Freezing degree days** are the daily (0 − mean air temperature) in °C summed over the season. Stefan's law ties ice thickness to √AFDD, with a coefficient of about 0.12–0.15 for "an average river with snow" ([USACE CRREL TN04-3](https://webarchive.library.unt.edu/eot2008/20090109023326/http://www.crrel.usace.army.mil/techpub/CRREL_Reports/reports/TN04-3.pdf)). The method is poor for ice thinner than about 10 cm ([MDPI Water 11(10):2058](https://www.mdpi.com/2073-4441/11/10/2058)). Choices the plan should name in advance:

- **Two AFDD versions:** a never-decreasing sum from Oct 1, and a "net" sum that thaw days reduce, floored at zero.
- **Which day's value to use:** the visit day or the day before. The day before avoids using same-day weather.
- **A gap rule:** fill gaps of up to 2 days, and drop a site-winter if more than 5% of days are missing.

### Quality filters and shortcut removal

USGS burns a two-line text overlay into the top-left of every image and a logo into the top-right, in roughly the **top 25 rows of a 720 image**. Connor should crop those rows before training so the network cannot read the date. Starting thresholds for automatic quality checks, to be tuned on about 100 hand-viewed frames:

| Check | Reject if |
|---|---|
| Mean grey level | below 40 (dark or night) |
| Laplacian variance (OpenCV) | below about 100 (blur, fog, lens drops) |
| Grey standard deviation | below 15 (blank) |
| File size | below 15 KB |

A sunny ice frame scored mean 117.5 and Laplacian variance 2265. Optionally, Connor can draw one river-only box per camera, about a minute each. The same box later serves the Grad-CAM shortcut test.

### Documentation to read, in this order

| Document | What to get from it |
|---|---|
| [OGC API overview](https://api.waterdata.usgs.gov/docs/ogcapi/) | Paging via `next`, formats, filtering on any property |
| [API keys](https://api.waterdata.usgs.gov/docs/ogcapi/keys/) | Header vs parameter, rate-limit headers |
| [Migration guide](https://api.waterdata.usgs.gov/docs/ogcapi/migration) | v1 paths; field-measurements replaces the old measurements service |
| [field-measurements schema](https://api.waterdata.usgs.gov/ogcapi/v0/collections/field-measurements/schema?f=html) | Authoritative field list, including `control_condition` |
| [dataRetrieval field-measurements reference](https://rdrr.io/pkg/dataRetrieval/man/read_waterdata_field_measurements.html) | Plain-language argument list: limit, bbox, properties, time |
| [dataretrieval-python examples](https://doi-usgs.github.io/dataretrieval-python/examples/USGS_WaterData_Measurements_Examples.html) | Working Python patterns |
| [NIMS API](https://api.waterdata.usgs.gov/docs/nims) and [HIVIS doc](https://api.waterdata.usgs.gov/docs/nims/hivis/) | `/cameras`, `/listFiles`, image folders |
| [Control-condition codes](https://help.waterdata.usgs.gov/codes-and-parameters/rating-control-condition-code-control_type_cd) | Legacy code meanings |
| [IEM daily.py help](https://mesonet.agron.iastate.edu/cgi-bin/request/daily.py?help) | Parameters and the 2-second rule |
| [USGS: how ice affects streamflow data](https://www.usgs.gov/centers/new-jersey-water-science-center/how-does-ice-rivers-and-streams-affect-usgs-streamflow-data) | Why ice flags matter |
| [CRREL TN04-3](https://webarchive.library.unt.edu/eot2008/20090109023326/http://www.crrel.usace.army.mil/techpub/CRREL_Reports/reports/TN04-3.pdf) | AFDD and Stefan background |

## A frozen CNN plus logistic regression comes first, not last

With a few hundred to a few thousand noisy labels from dozens of cameras, the evidence favours **simple frozen-feature models first**. In a study of 10 distribution-shift datasets, full fine-tuning beat a linear probe by about 2% in-distribution but lost by about **7% out-of-distribution**. LP-FT (linear probe first, then fine-tune) was about 1% better in-distribution and about **10% better out-of-distribution** than plain fine-tuning ([Kumar et al., ICLR 2022](https://arxiv.org/abs/2202.10054)). An unseen camera is a distribution shift. Backbones that score higher on ImageNet also transfer better (r = 0.99 for fixed features, 0.96 for fine-tuning) ([Kornblith et al., CVPR 2019](https://arxiv.org/abs/1805.08974)).

That gives a ladder in which each rung runs on the same site-grouped folds:

| Rung | Model | Role |
|---|---|---|
| 0 | Majority class | The floor any model must beat |
| 1 | FDD-only logistic regression | Physics baseline |
| 2 | Frozen ImageNet CNN (ResNet-18 or ConvNeXt-Tiny) + logistic regression | Fast first image model; this is also the first stage of LP-FT |
| 3 | ResNet-18 or ConvNeXt-Tiny, LP-FT | Headline CNN |
| 4 | Image + FDD fusion | Tests whether physics adds information |

Frozen [DINOv2](https://arxiv.org/abs/2304.07193) or CLIP embeddings are a worthwhile optional comparison. If a ViT probe wins, that is a legitimate finding, but the "CNN" in the title should then be stated honestly. Ice versus open water is largely a texture difference, which suits ImageNet CNN features. The same texture bias ([Geirhos et al. 2019](https://arxiv.org/abs/1811.12231)) also makes snowy banks a tempting shortcut. Full fine-tuning of ViTs on this little data is best skipped.

**Evaluation is where the project earns its points**, because fixed-camera models are known to fail at new locations. Camera-trap classifiers generalize poorly to unseen sites ([Beery et al., ECCV 2018](https://arxiv.org/abs/1807.04975)). Lake-ice webcam segmentation dropped from about 87% mIoU on the same camera to about **71% across cameras and 69% across winters** ([Prabha et al. 2020](https://arxiv.org/abs/2002.07875)). The design has three parts:

- **A locked test set.** About 20% of sites, chosen by a rule and seed written into the plan, applied as soon as the manifest exists and before any model sees an image, then committed to git and used **exactly once**.
- **Development cross-validation.** On the remaining sites, `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)` with sites as groups. The scikit-learn documentation notes that stratification is only "best-effort" when there are few large groups ([sklearn docs](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html)).
- **An inner grouped split** of each training fold, used for early stopping, the logistic-regression C and the decision threshold. The threshold is chosen to maximise balanced accuracy on the inner split and is never tuned on test folds.

Sites that share a bridge or a camera view should be merged into one group. Near-duplicate frames from the same site and day should be cut down to one or two.

The training recipe is standard rather than novel:

- **Input:** resize to 256 px on the short side, crop to 224, after cropping the overlay and ideally to the river box.
- **Safe augmentations:** random-resized crop with scale ≥ 0.6, horizontal flip, mild brightness and contrast jitter, ±5° rotation.
- **Augmentations to avoid:** hue shifts (ice and water differ partly in colour), heavy blur (it erases texture), vertical flips, MixUp and CutMix.
- **Optimiser and schedule:** AdamW; head learning rate about 1e-3 for about 5 epochs, then unfreeze with backbone learning rate about 1e-4; cosine decay; 20–30 epochs with patience 5; mixed precision on the T4.
- **Imbalance:** class-weighted cross-entropy *or* a weighted sampler, never both.

For **label noise**, three tools are realistic for a student:

- Label smoothing of 0.1 ([Müller et al. 2019](https://arxiv.org/abs/1906.02629); [Lukasik et al. 2020](https://arxiv.org/abs/2003.02819)).
- After the first cross-validation run, rank training images by out-of-fold loss, or use `cleanlab` ([Northcutt et al. 2021](https://arxiv.org/abs/1911.00068)), look at the top ~10% and count how many automatic labels were wrong. This gives a *measured* noise rate for the poster.
- A small eye-checked test subset of 100–200 images. Noisy test labels cap the accuracy that can be measured.

This is an audit, not hand-labeling the dataset. Co-teaching ([Han et al. 2018](https://arxiv.org/abs/1804.06872)) is probably not worth its complexity at this size.

**Report:**

- balanced accuracy and macro-F1 as primary metrics
- ROC-AUC, PR-AUC for the ice class, per-class recall and a pooled confusion matrix
- a per-site accuracy dot plot
- the forecast-verification scores Earth-science judges know (hit rate, false-alarm ratio, CSI), which TorSight used ([ISEF abstract 28342](https://abstracts.societyforscience.org/Home/FullAbstract?ProjectId=28342))

Confidence intervals should come from a **site-level bootstrap**: resample sites 1,000–2,000 times and recompute the pooled metric. Model comparisons should bootstrap the *paired difference* on the same resampled sites. Resampling individual images instead gives falsely narrow intervals, because images from one camera are correlated. Re-running with three seeds addresses training randomness. Two extra checks make strong poster panels:

- a **temporal check**: train on earlier winters, test on 2025–26
- a **leakage demonstration**: the same model scored with random-image splits versus site splits, showing how much random splitting inflates scores

Grouped cross-validation for structured data ([Roberts et al. 2017](https://doi.org/10.1111/ecog.02881)) and the leakage taxonomy ([Kapoor & Narayanan 2023](https://doi.org/10.1016/j.patter.2023.100804)) are the citations for both.

**Fusion** should be as simple as possible. Concatenate the frozen image embedding (optionally reduced by PCA to about 32 dimensions inside each fold) with standardised AFDD, and fit logistic regression. Then check that the AFDD coefficient is not zero. Stacking the image model's out-of-fold probability with AFDD is more interpretable but needs nested folds. End-to-end fusion inside the CNN head is fiddly, because the network can learn to ignore a single number. FDD-only, image-only and fused models must use the same folds and the same tuning budget, and results split by AFDD regime (early freeze-up and thaw versus deep winter) show *where* the camera adds information. No published river-ice camera study fusing image features with FDD turned up, which supports the novelty claim but was not an exhaustive search.

**Shortcut checks** use the `grad-cam` package with target layer `model.layer4[-1]` for ResNet-18 ([pytorch-grad-cam](https://github.com/jacobgil/pytorch-grad-cam); [Selvaraju et al. 2017](https://arxiv.org/abs/1610.02391)). Three quantitative tests go beyond pretty heatmaps:

- the **fraction of heatmap energy inside the river box**, compared between correct and wrong predictions
- a **masking test**: grey out everything outside the river and re-score
- the **false-positive rate on open-water images with snowy banks**

All three map onto the shortcut-learning framing in [Geirhos et al. 2020](https://arxiv.org/abs/2004.07780). The masking test also works for the frozen-probe models, where Grad-CAM does not apply directly.

**On Colab:**

- Pre-resize the images to about 320 px, zip them to Drive, and unzip to `/content` at the start of each session. Reading thousands of small files from mounted Drive is slow, though this was not measured.
- Cache embeddings and out-of-fold predictions to Drive, and save a checkpoint after every fold, because sessions disconnect.
- Append one row per model, fold and seed to a results CSV.
- Fix seeds following [PyTorch's reproducibility notes](https://pytorch.org/docs/stable/notes/randomness.html).

A rough, unbenchmarked budget is **5–10 GPU-hours** in total, including debugging. One ResNet-18 run on about 1,200 images should take minutes.

## RIce-Net is the paper judges will ask about

The reading list is ordered by what a judge is most likely to raise. The RIce-Net abstract already covers "USGS qualifies ice later than the measurement" and "transfer to a station not in training" ([OpenAlex record](https://api.openalex.org/works/doi:10.1016/j.envsoft.2025.106454)). Connor must therefore cite it up front and present his work as answering its open question: do camera ice classifiers transfer across many stations, and can USGS's existing field notes replace hand labels? The ISEF abstract database has **zero** 2022–2026 hits for "river ice camera" topics. The one real river-ice project, an Arctic thaw-date analysis, won a 2023 First Award plus NOAA and National Geographic special awards ([abstract 23864](https://abstracts.societyforscience.org/Home/FullAbstract?projectId=23864)), so Earth and Environmental Sciences judges value the subject.

| Priority | Work | Access | What to take |
|---|---|---|---|
| 1 | Ayyad et al. 2025, *RIce-Net*, Env. Modelling & Software 190:106454 ([USGS pubs](https://pubs.usgs.gov/publication/70265885); [code](https://github.com/stevensismart/RIce-Net); [data/weights](http://www.hydroshare.org/resource/ff4e9c4e87ef4d7d923efe77f5ed2b83)) | Listed as hybrid open access ([Semantic Scholar](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1016/j.envsoft.2025.106454?fields=title,openAccessPdf)); download the PDF yourself | The direct precedent: NIMS cameras, classify then segment, tested on one held-out station. Read its methods, limitations and future work yourself; its backbone and metrics were not verified |
| 2 | Prabha et al. 2020, lake ice with webcams ([arXiv](https://arxiv.org/abs/2002.07875)) | Open | The expected drop across cameras (~71%) and winters (~69%) |
| 3 | Beery et al. 2018, *Recognition in Terra Incognita* ([arXiv](https://arxiv.org/abs/1807.04975)) | Open | Why sites must be held out |
| 4 | Kumar et al. 2022, LP-FT ([arXiv](https://arxiv.org/abs/2202.10054)) and Kornblith et al. 2019 ([arXiv](https://arxiv.org/abs/1805.08974)) | Open | Justification for linear probe first, then LP-FT; choice of backbone |
| 5 | Selvaraju et al. 2017, Grad-CAM ([arXiv](https://arxiv.org/abs/1610.02391)); Geirhos et al. 2020, shortcut learning ([arXiv](https://arxiv.org/abs/2004.07780)) | Open | Vocabulary and method for the shortcut tests |
| 6 | USGS ice-affected streamflow: [NJ WSC explainer](https://www.usgs.gov/centers/new-jersey-water-science-center/how-does-ice-rivers-and-streams-affect-usgs-streamflow-data); Melcher & Walker [WSP 2378](https://pubs.usgs.gov/wsp/2378/report.pdf) | Free | Why ice flags matter: ice-affected flows are screened and estimated |
| 7 | Chapman et al. 2024, *PLOS Water* ([DOI](https://doi.org/10.1371/journal.pwat.0000106)) | Open | Precedent for combining camera images with USGS gage data |
| 8 | Northcutt et al. 2021, confident learning ([arXiv](https://arxiv.org/abs/1911.00068)); Song et al. 2022 survey ([arXiv](https://arxiv.org/abs/2007.08199)) | Open | How to find mislabeled automatic labels |
| 9 | Kapoor & Narayanan 2023 ([DOI](https://doi.org/10.1016/j.patter.2023.100804)); Roberts et al. 2017 ([DOI](https://doi.org/10.1111/ecog.02881)) | Open / journal | Leakage checklist; why to use grouped cross-validation |
| 10 | CRREL TN04-3 ([archive](https://webarchive.library.unt.edu/eot2008/20090109023326/http://www.crrel.usace.army.mil/techpub/CRREL_Reports/reports/TN04-3.pdf)) | Free | Stefan/AFDD physics for the baseline and the interview |
| 11 | Optional: IceHrNet ([arXiv](https://arxiv.org/abs/2310.00310)); Singh et al. ([arXiv](https://arxiv.org/abs/1901.04412)); MDPI *Water* 16(1):58 ([link](https://mdpi.com/2073-4441/16/1/58)) | Open | The wider river-ice imaging literature, mostly segmentation |

To find newer work, Connor can use Google Scholar's "Cited by" on RIce-Net. As of November 2026 it had 5–6 citing works, none a multi-station camera classifier. One, CrowdICE (2026), was not read and should be checked for overlap ([Semantic Scholar citations](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1016/j.envsoft.2025.106454?fields=citations.title)). Every reference should be found and checked by hand. The rules call AI-generated citations "known to hallucinate" ([Rules p.32](https://www.trine.edu/science-fair/ISEF%20Rules%202026-2027.pdf)).

## Four gated weeks, then three months of writing and forms

The gates below turn the plan into decisions that can be made in advance. The thresholds are Connor's to set and write into his plan. The values shown are the ones the research supports as reasonable starting points.

| Gate | When | Pass condition | If it fails |
|---|---|---|---|
| G0 | By Nov 22 | Plan finished; Forms 1, 1A and 1B signed and dated; SRC chair asked when experimentation begins; repository and notebook started | Do not start data work; push the calendar back day by day |
| G1a | ~Nov 24 | Ice and clear visits at camera sites exceed the plan's minimum (the audit's floor: ~150 ice-labeled frames) | Drop to a looser time window (±60 min) and add Ice-Shore; if still short, use the pre-registered fallback of daily `ESTIMATED` discharge flags as noisier labels |
| G1b | ~Nov 25 | Pilot pairing: photo found for ≥ 60% of visits; label agrees with photo ≥ 75% on ~50 pairs | Restrict to the ≤ 30-min, daytime, quality-checked subset; add river-box crops |
| G2 | ~Dec 6 | FDD baseline and frozen-CNN probe evaluated on grouped folds; probe beats majority class; pipeline reruns from the repo | Stay with the frozen-feature models as the main result; drop LP-FT |
| G3 | ~Dec 13 | Protocol frozen; locked held-out sites scored once; bootstrap intervals computed | Report honestly whichever model wins; no re-tuning on the test set |
| G4 | ~Dec 20 | Figures and draft paper done; clean-clone rerun works; experimentation end date recorded | Use the 2–3 buffer days; cut the stretch analyses |

**Day 1 (Tuesday, Nov 17)** contains no data work.

| Task | Why |
|---|---|
| Read the [2026–27 International Rules](https://www.trine.edu/science-fair/ISEF%20Rules%202026-2027.pdf) and the regional fair's own page; note its registration deadline, fair date and whether it requires a data book or paper | Regional deadlines vary from Jan 10 to Feb 28 in the examples found, and fairs may add requirements ([Rules p.4](https://www.trine.edu/science-fair/ISEF%20Rules%202026-2027.pdf)) |
| Confirm an Adult Sponsor (a teacher or parent qualifies) and book a plan review this week | Form 1 needs their signature before experimentation |
| Email the SRC chair: "When does experimentation begin for a public-data computational project?" | The rules do not say |
| Start a dated notebook (entry 1: idea, sources read, decisions) and a private git repository with an AI prompt-log file | Judges examine notebooks; Form 2A needs the log |
| Request the USGS API key | It arrives by email; requesting it is not data collection |
| Start reading RIce-Net and the API documentation | Feeds the Rationale, Procedures and Bibliography |
| Begin drafting all seven plan sections, in Connor's own words, with no generative AI | Rules p.3 #8 |

| Period | Focus | Main outputs |
|---|---|---|
| Nov 17–22 (paperwork week) | Finish the plan, including the Data Analysis protocol, the held-out-site rule, gates and stretch items; Form 1A; Form 1 signed; Form 1B student and parent signatures; start Form 2A (adult helpers, AI pilot disclosure); decide whether Form 2C applies | G0; signed PDFs committed; first "experimentation start" notebook entry |
| Week 1, Nov 23–29 (Thanksgiving Nov 26 is buffer) | Hand exploration of 5 visits; camera list; label pull and deduplication; intersection count; MN 2024–25 pilot pairing with contact-sheet check; full pairing and download (runs unattended over the holiday) | G1a and G1b; `manifest.csv`; measured yield and agreement rate |
| Week 2, Nov 30–Dec 6 | Quality filter and overlay crop; river boxes; IEM temperatures and AFDD; **lock held-out sites**; build CV folds; FDD baseline; frozen-CNN probe; first label audit; draft Methods | G2; split file committed; first results table |
| Week 3, Dec 7–13 | LP-FT CNN; fusion; Grad-CAM and masking tests; leakage demo; temporal check; freeze protocol; **single held-out-site run** with site-bootstrap intervals and three seeds | G3; draft Results |
| Week 4, Dec 14–20 | Clean-clone reproducibility rerun and release tag; final figures credited "Graph created by Finalist using Python/matplotlib, 2026"; Discussion and Limitations; plan addendum for any changes; record end date on Form 1A | G4; 2–3 buffer days held |
| Late Dec | Abstract of ≤ 250 words, written after experimentation in Connor's own words, with no mentor or brand names ([Rules p.5 #11, p.29](https://www.trine.edu/science-fair/ISEF%20Rules%202026-2027.pdf)); complete Form 2A with prompt log; Form 2C sign-off if needed | Final forms packet |
| Jan–Feb 2027 | Register before the regional deadline; SRC review of Forms 1, 1A, 1B, 2A and the plan plus addendum; poster with no URLs or QR codes, every graphic credited, a blank letter-size space for the official abstract and the word "abstract" nowhere else ([Rules pp.24–26](https://www.trine.edu/science-fair/ISEF%20Rules%202026-2027.pdf)); at least 3 mock interviews | Poster; paper; notebook |
| Fair day (no later than Apr 12) | Bring all forms (not displayed but available), notebook, paper; a laptop only as optional backup, since the display must work without power or internet | — |
| If advancing | Finalist Questionnaire due fair date + 12 days; abstract rewrites by Apr 16; ISEF in Los Angeles May 8–14, 2027 ([Society for Science](https://societyforscience.org/isef/affiliated-fair-network/)) | No project changes after the fair |

The interview carries **25 of 100 points**. It scores understanding of the basic science, "interpretation and limitations", "degree of independence" and ideas for further research, and judges are told to find out whether home projects received mentoring ([ISEF Grand Award Criteria](https://www.societyforscience.org/isef/grand-award/criteria/)). Connor should be ready to:

- walk through his own label-matching code and training loop line by line
- explain AFDD and Stefan's law
- explain why control condition is a noisy image label
- explain why a site-grouped split prevents leakage
- give answers on AI use that match Form 2A exactly

Execution, which explicitly includes "reproducibility of results", is worth another 20 points. The git tags at each gate and the clean-clone rerun are evidence for it.

### What remains unverified

| Item | Status | How to resolve |
|---|---|---|
| Paired-visit yield | Estimates range from ~300 to ~4,000 | G1a count with the key, in week 1 |
| Label agreement rate | AI pilot only (~13/17), not Connor's data | His own G1b check plus the cleanlab audit |
| Full `control_condition` vocabulary | Eight-plus values observed; schema page not read | Read the schema page with the key; tally values from the site-list pull |
| When experimentation begins | Not defined in the rules | Ask the SRC chair in writing |
| v1 vs v0 field-measurements; rate limit with a key; whether a comma-separated list works for `control_condition` | Untested | Print response headers on the first keyed call; send one value per call |
| UTC filenames on every camera | Confirmed on one Minnesota camera | Check the overlay clock during the 5-visit hand check, including one Alaska camera |
| Quality-filter thresholds | Starting values only | Tune on ~100 viewed frames |
| Whether the camera sees the control section | Unknown per site | Measure through the label audit; report as a limitation |
| RIce-Net backbone, metrics, "94% accuracy" | Full text not read | Download and read the PDF |
| Colab GPU limits and throughput | Estimated, not measured | Time the first training run |
| Regional fair deadline and data-book or paper rules | Fair not identified | Day-1 lookup |

## Conclusion

The main risk in this project is not the neural network. It is the order in which things happen. A computational project can lose its eligibility over a signature dated a day late, or quietly lose its credibility when a randomly split test set flatters it. Both failures are avoided the same way: decide in advance in a dated, signed plan, then test against locked sites exactly once. The rare thing Connor has is a free, government-generated label source that no ISEF project and no published camera study has used as supervision. That makes the measured noise rate of those labels a result in its own right, not only something to apologise for.

If the count gate disappoints, the project still has a rigorous story: how well USGS field notes describe what a camera sees, and whether a frozen CNN plus physics beats physics alone at unseen rivers. If the count is generous, the same pipeline extends naturally to the deferred items: three classes, RIce-Net's released weights as a head-to-head baseline, and a daily-image lead-time case study. These are best written into the plan now as optional, because nothing can be added once Connor has competed.
