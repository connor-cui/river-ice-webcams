# USGS Water Data OGC API: `field-measurements` collection (late 2026)

Research date: 2026-11-16. Live API calls to `api.waterdata.usgs.gov/ogcapi/...` mostly returned HTTP 429 (`OVER_RATE_LIMIT`, Retry-After up to 3499 s) to this anonymous client. One call got through: the v1 JSON schema for the collection (`/ogcapi/v1/collections/field-measurements/schema?f=json`). The docs pages under `/docs/` loaded. Everything else comes from the official USGS client libraries (dataretrieval-python `main`, dataRetrieval R `develop`), their test fixtures, and USGS blog/reference pages.

Confidence labels: **[Confirmed-official]** = USGS API doc, schema or blog; **[Confirmed-library]** = official USGS client source code, docstrings or fixtures (captured from the live API, but not an API doc); **[Inferred]** = my reasoning, not stated anywhere.

## Q1. `control_condition` vocabulary and mapping to legacy NWIS `control_type_cd`

### Takeaway
`control_condition` is a free-text string field with no published enum in the v1 schema. Its legacy source is NWIS `control_type_cd`, which has 15 valid codes: three ice codes (AICE, CICE, SICE), CLER for clear, plus debris, moss/algae, fill, scour, no flow, submerged and unspecified. The only modern string I could verify from a real API record is `"Clear"`. The other modern strings were not verified, and that includes the "Ice - Cover" style the brief suggested. Discover them empirically before you hard-code a filter.

### Cited Findings
- The v1 schema defines `control_condition` as `type: string`, description "The state of the control feature at the time of observation.", with **no `enum`**. Compare `approval_status`, which does carry `enum: ['Provisional','Approved']`. [Confirmed-official] — [v1 field-measurements schema](https://api.waterdata.usgs.gov/ogcapi/v1/collections/field-measurements/schema?f=json)
- The migration guide's `/measurements` → `/field-measurements` table maps HTML column "Control", TSV field `control_type_cd` → `control_condition`. It gives **no value-conversion table**: the codes CICE and CLER appear nowhere on the page. [Confirmed-official] — [Migration guide](https://api.waterdata.usgs.gov/docs/ogcapi/migration/)
- A real field-measurements feature captured in the dataretrieval-python test fixtures has `"control_condition": "Clear"` (USGS-05427718, parameter 00060, reading_type "Discharge", measurement_rated "Good", 2023-11-01). Another feature has `"control_condition": null` (a ReferencePrimary gage-height reading). So the modern values are title-case words, not the 4-letter codes, and null is common for non-discharge readings. [Confirmed-library] — [waterdata_ogc_fixtures.json](https://raw.githubusercontent.com/DOI-USGS/dataretrieval-python/main/tests/data/waterdata_ogc_fixtures.json)
- R dataRetrieval adds this description: "What and where the control of flow is for the gage pool." [Confirmed-library] — [read_waterdata_field_measurements docs](https://doi-usgs.github.io/dataRetrieval/reference/read_waterdata_field_measurements.html)
- Legacy NWIS "Stream Control Conditions" reference list (code, sort order, valid flag, name, description) [Confirmed-official] — [NWIS 4.7 ControlConditionsList](https://water.usgs.gov/XML/NWIS/4.7/doc/ReferenceLists/ControlConditionsList.html):
  | Code | Valid | Name | Description |
  |---|---|---|---|
  | UNSP | true | unspecified | The stream control conditions were not specified. |
  | AICE | true | ice anchor | The stream control anchored with ice. |
  | CICE | true | ice cover | The stream control was covered by ice. |
  | CLER | true | clear | The stream control was clear of any obstructions. |
  | FILL | true | fill control changed | The stream control was filled. |
  | HVDB | true | heavy debris | The stream control was heavily covered with debris. |
  | LGDB | true | light debris | The stream control was lightly covered with debris. |
  | MAHV | true | heavy moss/algae | The stream control was heavily covered with moss/algae. |
  | ALGA | **false** | algae | The stream control was covered with moss/algae. (deprecated) |
  | MALT | true | light moss/algae | The stream control was lightly covered with moss/algae. |
  | MAMD | true | moderate moss/algae | The stream control was moderately covered with moss/algae. |
  | MDDB | true | moderate debris | The stream control was moderately covered with debris. |
  | NFLW | true | no flow | There was no flow over the stream control. |
  | SCUR | true | scour control changed | The stream control has scour conditions. |
  | SICE | true | shore ice | The stream control has shore ice. |
  | SUBM | true | submerged | The stream control was submerged. |
- The old help URL `help.waterdata.usgs.gov/codes-and-parameters/rating-control-condition-code-control_type_cd` now 301-redirects to the API collection `https://api.waterdata.usgs.gov/ogcapi/v0/collections/rating-control-condition-code-control_type_cd`, so the code table is itself served as an OGC collection. It returned 429 every time I tried, so I could not read its contents. [Confirmed-official for the redirect] — [help URL](https://help.waterdata.usgs.gov/codes-and-parameters/rating-control-condition-code-control_type_cd)

### Inferences
- [Inferred] The modern strings are probably human-readable renderings of these 15 codes, so expect "Clear" and something like "Ice cover"/"Ice - Cover"/"IceCover". Only "Clear" is verified. The exact casing and punctuation for ice, debris and moss values is **unknown**.
- [Inferred] Recommended pipeline approach: (1) with an API key, pull `GET /ogcapi/v1/collections/rating-control-condition-code-control_type_cd/items?f=json` (or the v0 path the redirect points to) to get the official code→name list; (2) for a few known ice-affected northern sites, pull field-measurements with `properties=control_condition` and tabulate distinct values; (3) classify ice with a case-insensitive `"ice" in value.lower()` test rather than exact string matching. Treat `"Clear"` as the clear class, and null/"Unspecified" as unlabeled.
- [Inferred] `control_condition` is only meaningful on discharge measurements (reading_type "Discharge"), not on ReferencePrimary readings. In the fixture, the null value sits on a ReferencePrimary gage reading.
- [Inferred] The `qualifier` field (e.g. `["ICE"]`) is a separate, complementary ice flag that may help cross-check labels.

### Gaps
- No official list of the exact modern `control_condition` strings was found. The schema has no enum, and the code-table collection was rate-limited. Whether strings like "Ice - Cover", "Ice - Shore" or "Ice - Anchor" exist is **unverified**.
- No published mapping from codes to modern strings.

## Q2. v1 vs v0 endpoint for field-measurements; what the migration guidance says

### Takeaway
Use `https://api.waterdata.usgs.gov/ogcapi/v1/collections/field-measurements/items`. V1 was announced on 2026-09-04 and is the current version. Field-measurements is one of the endpoints with a breaking change: in v1, `time` is a date and the time of day moves to `time_of_day`. The v0 field-measurements endpoint stays online until June 2027, and all of v0 will be redirected to v1 in mid-2027.

### Cited Findings
- "V1 is now available from https://api.waterdata.usgs.gov/ogcapi/v1". Breaking changes affect "the 'time' column of /field-measurements and /latest-field-measurements". [Confirmed-official] — [Announcing V1 of the WDFN APIs (published 2026-09-04)](https://waterdata.usgs.gov/blog/api-v1-release/)
- "In V1, the 'time' field will be updated to be a date (in UTC), rather than a datetime. If the month or day of a field measurement are unknown, those fields will be set to 01 in the 'time' field, and null in the 'month' or 'day' field respectively." Users should "use the 'time_of_day' column when observation time is needed". [Confirmed-official] — [V1 blog](https://waterdata.usgs.gov/blog/api-v1-release/)
- "The V0 /time-series-metadata, /field-measurements, and /latest-field-measurements endpoints will remain online until June 2027 ... We will redirect all requests from V0 of these APIs to V1 in mid-2027." Unaffected v0 endpoints are being auto-redirected to v1 now. [Confirmed-official] — [V1 blog](https://waterdata.usgs.gov/blog/api-v1-release/)
- The versioning page: "v1 is the current version". There are no breaking changes within a version, and decommission dates will be announced on the WDFN blog and newsletter. [Confirmed-official] — [API Versioning](https://api.waterdata.usgs.gov/docs/ogcapi/versioning/)
- The migration guide says `/field-measurements` replaces `/gwlevels` and `/measurements`, and "Each measurement taken during a field measurement is now published as a distinct record". It says "The new field_visit_id field can be used to identify multiple measurements taken within a single field visit". Channel metadata moved to `/channel-measurements`. Gage height change, measurement duration and flow adjustment code are "Not currently provided". The migration table still says "The time field contains time zone information", which v1 supersedes (see above). [Confirmed-official] — [Migration guide](https://api.waterdata.usgs.gov/docs/ogcapi/migration/)
- dataretrieval-python defaults to `OGC_API_VERSION = "v1"`. Its docs say v0 is available "while the service keeps it online (until June 2027)". [Confirmed-library] — [endpoints.py](https://raw.githubusercontent.com/DOI-USGS/dataretrieval-python/main/dataretrieval/waterdata/endpoints.py); [configuration.py](https://raw.githubusercontent.com/DOI-USGS/dataretrieval-python/main/dataretrieval/waterdata/configuration.py)
- R dataRetrieval sets `options("dataRetrieval.api_version" = "v1")`. [Confirmed-library] — [dataRetrieval R/AAA.R](https://raw.githubusercontent.com/DOI-USGS/dataRetrieval/develop/R/AAA.R)
- WaterServices (legacy NWIS `waterservices.usgs.gov /measurements`) is being decommissioned in early 2027. Search results cite February 22, 2027. [Confirmed-official for "early 2027"; the exact date comes from search snippets] — [V1 blog](https://waterdata.usgs.gov/blog/api-v1-release/); [WaterServices decom blog](https://waterdata.usgs.gov/blog/api-waterservices-decom)

### Inferences
- [Inferred] A new pipeline should target v1 only. Build the full timestamp from `time` (date) + `time_of_day` (e.g. `"14:49:30+00:00"`). If `time_of_day` is null, the time is unknown, and if `day`/`month` is null, the "01" in `time` is a placeholder.

### Gaps
- No exact v0 shutdown day beyond "June 2027" / "mid-2027".

## Q3. Query parameters, multi-value filters, limit, paging

### Takeaway
Use GET `.../field-measurements/items` with `monitoring_location_id`, `parameter_code=00060`, `time` (RFC 3339 date/datetime, interval with `/`, `..` for open ends, or an ISO 8601 duration), `bbox`, `properties`, `skipGeometry`, `limit` (max 50000 per page) and `f=json`. You can filter on any queryable property, `control_condition` included. Do not rely on comma-separated values for `control_condition`: the official clients send multi-value filters as CQL2. Page by following the `rel="next"` link until it is absent.

### Cited Findings
- "You can also query these APIs using any properties included in the response object." Intervals use `/` and "These APIs will understand any ISO8601 duration object". [Confirmed-official] — [OGC API docs](https://api.waterdata.usgs.gov/docs/ogcapi/)
- `control_condition`, `parameter_code`, `monitoring_location_id`, `reading_type`, `measurement_rated`, `approval_status`, `time`, `time_of_day`, `year`/`month`/`day`, `field_visit_id`, `qualifier`, `sublocation_identifier`, plus monitoring-location metadata (`state_name`, `county_name`, `hydrologic_unit_code`, `site_type_code`, `drainage_area`, etc.) are all field-measurements **queryables**, per the library's live-generated snapshot. It holds 63 names, including `geometry` and `id`. [Confirmed-library] — [waterdata_queryables.json](https://raw.githubusercontent.com/DOI-USGS/dataretrieval-python/main/tests/data/waterdata_queryables.json)
- The collection "rejects an unknown [queryable] with a 400". [Confirmed-library] — [waterdata/utils.py](https://raw.githubusercontent.com/DOI-USGS/dataretrieval-python/main/dataretrieval/waterdata/utils.py)
- **Time parameter name:** both official clients send it as `time=`. The schema says time accepts "date-times or intervals, adhering to RFC 3339, or using ISO 8601 duration objects. Intervals may be bounded or half-bounded (double-dots at start or end)". [Confirmed-official for semantics] — [v1 schema](https://api.waterdata.usgs.gov/ogcapi/v1/collections/field-measurements/schema?f=json); [Confirmed-library for `time=`] — [measurements.py](https://raw.githubusercontent.com/DOI-USGS/dataretrieval-python/main/dataretrieval/waterdata/measurements.py)
- The Water Data API rejects an empty open start (`/2024-01-01`) with HTTP 400, so use `../2024-01-01`. [Confirmed-library] — [ogc/policy.py](https://raw.githubusercontent.com/DOI-USGS/dataretrieval-python/main/dataretrieval/ogc/policy.py)
- **limit:** "The maximum allowable limit is 50000". The Python client clamps to 50000 by default, and R sets `dataRetrieval.limit = 50000`. [Confirmed-library] — [measurements.py](https://raw.githubusercontent.com/DOI-USGS/dataretrieval-python/main/dataretrieval/waterdata/measurements.py); [ogc/requests.py](https://raw.githubusercontent.com/DOI-USGS/dataretrieval-python/main/dataretrieval/ogc/requests.py)
- **bbox:** sent as comma-joined `xmin,ymin,xmax,ymax` in EPSG:4326 (lon/lat). **properties:** comma-joined column names. **skipGeometry:** camelCase boolean. [Confirmed-library] — [ogc/requests.py](https://raw.githubusercontent.com/DOI-USGS/dataretrieval-python/main/dataretrieval/ogc/requests.py)
- **Comma-separated multi-values:** the Python client states "the API reads a comma-joined GET value as one value for all but a few identifiers and codes". It therefore sends any multi-value filter as a CQL2 JSON `{"op":"in","args":[{"property":key}, values]}` in a POST body with Content-Type `application/query-cql-json`. [Confirmed-library] — [waterdata/utils.py](https://raw.githubusercontent.com/DOI-USGS/dataretrieval-python/main/dataretrieval/waterdata/utils.py); [ogc/requests.py](https://raw.githubusercontent.com/DOI-USGS/dataretrieval-python/main/dataretrieval/ogc/requests.py)
- R dataRetrieval comma-joins only `monitoring_location_id`, `parameter_code`, `statistic_id`, `time_series_id`, `computation_period_identifier`, `computation_identifier` and `data_type` in the GET URL. It switches to POST CQL2 if those exceed 2048 chars, and sends other multi-valued args as a POST CQL2 body. [Confirmed-library] — [construct_api_requests.R](https://raw.githubusercontent.com/DOI-USGS/dataRetrieval/develop/R/construct_api_requests.R)
- The `qualifier` param must be a JSON array (`qualifier=["ICE"]`). A bare `qualifier=ICE` gets 400, and the match is exact and ordered (probed on v0 and v1, 2026-09-29). [Confirmed-library] — [waterdata/utils.py](https://raw.githubusercontent.com/DOI-USGS/dataretrieval-python/main/dataretrieval/waterdata/utils.py)
- The server ignores a POST body when the URL also carries a text `filter`. `filter` / `filter-lang` are passed through as OGC params. [Confirmed-library] — [ogc/requests.py](https://raw.githubusercontent.com/DOI-USGS/dataretrieval-python/main/dataretrieval/ogc/requests.py)
- **Paging:** "You'll know that you've downloaded all the results for your query when your response doesn't have a 'next' link." The docs example's next link uses `offset=…&limit=…`. [Confirmed-official] — [OGC API docs](https://api.waterdata.usgs.gov/docs/ogcapi/)
- Both clients follow `links[]` with `rel == "next"` and treat its `href` as an opaque URL. They do not build offsets themselves. [Confirmed-library] — [ogc/engine.py](https://raw.githubusercontent.com/DOI-USGS/dataretrieval-python/main/dataretrieval/ogc/engine.py); [walk_pages.R](https://raw.githubusercontent.com/DOI-USGS/dataRetrieval/develop/R/walk_pages.R)

### Inferences
- [Inferred] A single-value filter like `control_condition=Clear` in GET should work, since any response property is queryable. For several values (e.g. all ice categories), make one request per value or POST a CQL2 `in` filter. Values with spaces or hyphens must be URL-encoded.
- [Inferred] Example request (single site, discharge, one winter, small page):
  `GET https://api.waterdata.usgs.gov/ogcapi/v1/collections/field-measurements/items?f=json&monitoring_location_id=USGS-05427718&parameter_code=00060&time=2023-11-01/2024-04-30&skipGeometry=true&properties=monitoring_location_id,field_visit_id,time,time_of_day,control_condition,reading_type,value,unit_of_measure,approval_status,measurement_rated,qualifier&limit=1000` (header `X-Api-Key: <key>`).
- [Inferred] With a v1 date-only `time`, a datetime query bound is probably compared at date precision.

### Gaps
- Not verified: whether the generic OGC `datetime=` parameter is also accepted as an alias for `time=`. The docs page talks about "datetime", but both clients send `time`.
- Whether the next link is offset-based or cursor-based for this collection in v1 was not observed live. The docs example shows `offset`. Treat it as opaque.
- The official CQL2 docs page was not read.

## Q4. Item field list

### Takeaway
A v1 feature is a GeoJSON Feature with `id` (UUID), Point `geometry`, and 23 properties. `time` is a UTC **date** (`"2023-11-01"`), `time_of_day` is a UTC time with offset (`"14:49:30+00:00"`), and `value` is a **string**.

### Cited Findings
- v1 schema properties, in order: `geometry`, `field_measurements_series_id` (string), `reading_type` (string; "Readings have a value of ReferencePrimary; measurements are Discharge or MeanGageHeight"), `field_visit_id` (string, uuid), `parameter_code`, `monitoring_location_id`, `observing_procedure_code`, `observing_procedure`, `value` (string, "transmitted as strings ... to preserve precision"), `unit_of_measure`, `time` ("The date an observation represents"), `qualifier`, `vertical_datum`, `approval_status` (enum Provisional/Approved), `measuring_agency`, `last_modified`, `control_condition`, `measurement_rated`, `year` (int), `month` (int, null = unknown), `day` (int, null = unknown), `time_of_day` (string, format time; null = unknown), `sublocation_identifier`. [Confirmed-official] — [v1 schema](https://api.waterdata.usgs.gov/ogcapi/v1/collections/field-measurements/schema?f=json)
- Example real feature (properties): `approval_status: "Approved"`, `control_condition: "Clear"`, `day: 1`, `field_measurements_series_id: "1d51bdc1-…"`, `field_visit_id: "8115aa6f-…"`, `last_modified: "2026-07-30T13:10:33.920488+00:00"`, `measurement_rated: "Good"`, `measuring_agency: "USGS"`, `monitoring_location_id: "USGS-05427718"`, `month: 11`, `observing_procedure: "Mid-section"`, `observing_procedure_code: "Z"`, `parameter_code: "00060"`, `qualifier: null`, `reading_type: "Discharge"`, `sublocation_identifier: null`, `time: "2023-11-01"`, `time_of_day: "14:49:30+00:00"`, `unit_of_measure: "ft^3/s"`, `value: "16.6"`, `vertical_datum: "None"`, `year: 2023`. [Confirmed-library] — [waterdata_ogc_fixtures.json](https://raw.githubusercontent.com/DOI-USGS/dataretrieval-python/main/tests/data/waterdata_ogc_fixtures.json)
- "In V1, the 'time' field will be updated to be a date (in UTC)". [Confirmed-official] — [V1 blog](https://waterdata.usgs.gov/blog/api-v1-release/)
- `measurement_rated` values come from legacy "Meas. Rated" (`measured_rating_diff`): excellent (2%), good (5%), fair (8%), poor (>8%). [Confirmed-official for mapping] — [Migration guide](https://api.waterdata.usgs.gov/docs/ogcapi/migration/); [Confirmed-library for percentages] — [R docs](https://doi-usgs.github.io/dataRetrieval/reference/read_waterdata_field_measurements.html)
- Discharge and gage height from one visit are separate records (`value` + `parameter_code` 00060/00065) linked by `field_visit_id`. [Confirmed-official] — [Migration guide](https://api.waterdata.usgs.gov/docs/ogcapi/migration/)
- The library maps the wire `id` to `field_measurement_id` (a client-side rename only). [Confirmed-library] — [waterdata/utils.py](https://raw.githubusercontent.com/DOI-USGS/dataretrieval-python/main/dataretrieval/waterdata/utils.py)
- `sublocation_identifier` was added by USGS at the end of September 2026. [Confirmed-library, commit message #436] — [dataretrieval-python commits](https://github.com/DOI-USGS/dataretrieval-python/commits/main/tests/data/waterdata_ogc_fixtures.json)

### Inferences
- [Inferred] To label a discharge measurement's ice state, join the 00060 record and its 00065 sibling on `field_visit_id`. `control_condition` sits on the Discharge record.
- [Inferred] Cast `value` to float yourself. The schema may gain more properties without notice, since non-breaking additions are allowed within v1.

### Gaps
- The full value sets of `reading_type` and `measurement_rated` were not enumerated beyond the observed "Discharge", "ReferencePrimary", "MeanGageHeight" (schema text) and "Good".

## Q5. API key transport and rate limits

### Takeaway
Send the key in the `X-Api-Key` header (preferred) or as the `api_key` query parameter. Keys are free from api.data.gov via `https://api.waterdata.usgs.gov/signup/`. USGS publishes **no numeric limits**. Limits are reported per response in `X-RateLimit-Limit` / `X-RateLimit-Remaining`, and a request over the limit gets HTTP 429 with `OVER_RATE_LIMIT`. Anonymous access from this research machine was throttled almost immediately.

### Cited Findings
- "pass it to the `api_key` query parameter" or "pass your API Key using the `X-Api-Key` header". A personal key allows "more requests per hour before getting rate limited". Limits are shown in `X-RateLimit-Limit` and `X-RateLimit-Remaining` headers (the doc's example `X-RateLimit-Limit: 1000` is illustrative only). Over-limit requests receive "429 'Too Many Requests'". [Confirmed-official] — [API keys docs](https://api.waterdata.usgs.gov/docs/ogcapi/keys/)
- The agents guide recommends the `X-Api-Key` header because it keeps the key out of logged URLs. Keys are free, need no approval, and are issued through api.data.gov. A key "raises your rate limits well above the anonymous allowance", with no numbers given. [Confirmed-official] — [Agent integration guide](https://api.waterdata.usgs.gov/docs/agents/index.html.md)
- Observed 429 body: `{"error":{"code":"OVER_RATE_LIMIT","message":"You have exceeded your rate limit. Make sure you provided your API key from https://api.waterdata.usgs.gov/signup/ ..."}}`, with a `Retry-After` header (seconds; values seen from 22 to 3499) and `X-Api-Umbrella-Request-Id`. [Confirmed-official, direct observation 2026-11-16] — [API endpoint](https://api.waterdata.usgs.gov/ogcapi/v1/collections/field-measurements/queryables?f=json)
- Both official clients read the key from env var `API_USGS_PAT` and send it as the `X-Api-Key` header. They only send it to `https://api.waterdata.usgs.gov`. [Confirmed-library] — [credentials.py](https://raw.githubusercontent.com/DOI-USGS/dataretrieval-python/main/dataretrieval/credentials.py); [_configuration_core.py](https://raw.githubusercontent.com/DOI-USGS/dataretrieval-python/main/dataretrieval/_configuration_core.py); [construct_api_requests.R](https://raw.githubusercontent.com/DOI-USGS/dataRetrieval/develop/R/construct_api_requests.R)
- A third-party profile says exact thresholds are not published. [Secondary] — [APIs.io USGS rate limits](https://apis.io/rate-limits/usgs-water/usgs-water-rate-limits/)

### Inferences
- [Inferred] The server is api.data.gov's API Umbrella (the `X-Api-Umbrella-Request-Id` header). That platform commonly defaults to 1,000 requests/hour per key, but USGS does not confirm this, so read `X-RateLimit-Limit` at runtime.
- [Inferred] The pipeline should honor `Retry-After` on 429 and back off on 5xx. Large `limit` pages (up to 50000) help because they reduce the request count.

### Gaps
- No official numeric rate limit for anonymous or keyed use.
- Not verified whether anonymous limits are per IP or shared (e.g. a DEMO_KEY pool).
