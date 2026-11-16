# USGS NIMS webcam API (v0) and the usgs-nims-images S3 bucket, as of November 2026

Method note: researched 2026-11-16. Sources are the official NIMS docs page, the live OpenAPI spec served at `https://api.waterdata.usgs.gov/nims/v0/openapi.json` (OpenAPI 3.0.1, info.version 0.0.1), the api.data.gov / API Umbrella docs, and a few small live probes from this machine. The probes were 3 unkeyed or bogus-key calls, 5 calls with `DEMO_KEY`, and one S3 listing with `max-keys=5`. No images were downloaded.

Confidence labels:
- **OFFICIAL**: stated in a USGS or api.data.gov document or spec.
- **OBSERVED**: seen in a live response today.
- **INFERRED**: my reasoning from the evidence.

## 1. Rate limits: api.data.gov, keys, and why a valid key can still show "2000 / Remaining 0"

### Takeaway
NIMS v0 sits behind the api.data.gov / API Umbrella gateway. Unkeyed requests get `X-Ratelimit-Limit: 2000`. Keys are read and validated on the NIMS routes, through both the `X-Api-Key` header and the `api_key` query parameter, so a key is not simply ignored. No official document explains why a real key still showed 2000 with 0 remaining. The most likely cause is that NIMS has its own per-API limit of 2000/hour that replaces the user's default limit. That limit may also be counted per IP rather than per key, but this is inferred.

### Cited Findings
- **OFFICIAL.** The NIMS docs say keys come from api.data.gov via the signup page (`https://api.waterdata.usgs.gov/signup/`), are emailed to you, and can be sent as the `api_key` query parameter or the `X-Api-Key` header. "Providing your own key allows you to make more requests per hour before hitting rate limits." Exceeding the limit returns HTTP 429. — [NIMS docs](https://api.waterdata.usgs.gov/docs/nims)
- **OFFICIAL.** The NIMS docs give example headers `X-RateLimit-Limit: 1000` and `X-RateLimit-Remaining: 998`. These are illustrations; the docs state no actual NIMS number for keyed or unkeyed users. — [NIMS docs](https://api.waterdata.usgs.gov/docs/nims); the same example appears in [OGC API keys page](https://api.waterdata.usgs.gov/docs/ogcapi/keys/)
- **OFFICIAL.** The OGC keys page says limit status is reported "for a given endpoint". It does not say whether limits are shared across the OGC and NIMS APIs or kept separate. For custom limits it points to wdfn@usgs.gov. — [OGC API keys](https://api.waterdata.usgs.gov/docs/ogcapi/keys/)
- **OFFICIAL.** The api.data.gov rules:
  - "Rate limits may vary by service, but the defaults are" 1,000 requests per hour.
  - For normal keys, "For each API key, these limits are applied across all api.data.gov API requests."
  - `DEMO_KEY` is limited per IP address (30/hour, 50/day).
  - A key that goes over its limit is blocked and the block lifts after an hour.
  - For higher limits, contact the agency that runs the API.
  - Keys can be sent in the `X-Api-Key` header, in the `api_key` query parameter ("in some cases, the API may support"), or as the HTTP basic-auth username.
  - [api.data.gov developer manual](https://api.data.gov/docs/developer-manual/)
- **OFFICIAL.** API Umbrella, the gateway api.data.gov runs on, says hourly counters "reset on a rolling basis", so they do not reset at the top of the hour. — [API Umbrella rate limits](https://api-umbrella.readthedocs.io/en/latest/api-consumer/rate-limits.html)
- **OFFICIAL.** An API Umbrella fork's docs say the gateway can limit "per API or IP-address within certain time period", so per-IP limiting exists as a gateway option. — [APInf rate-limiting docs](https://apinf-documentation.readthedocs.io/en/latest/develop/Architecture/Rate-Limiting/)
- **OFFICIAL.** The NIMS OpenAPI spec defines a 403 response, `API_KEY_MISSING` ("API key is missing or not authorized"), and a 429 response, `OVER_RATE_LIMIT` ("Make sure you provided your API key from https://api.waterdata.usgs.gov/signup/"). The spec declares no `securitySchemes`. — [NIMS OpenAPI JSON](https://api.waterdata.usgs.gov/nims/v0/openapi.json)
- **OBSERVED** (2026-11-16 22:53 UTC). Unkeyed `GET /nims/v0/cameras?camId=...` from this machine returned:
  - `HTTP 429`, `X-Ratelimit-Limit: 2000`, `X-Ratelimit-Remaining: 0`, `Retry-After: 111`, plus an `X-Api-Umbrella-Request-Id` header.
  - A JSON body: `{"error":{"code":"OVER_RATE_LIMIT","message":"...contact us at nims@usgs.gov..."}}`. The live body is JSON; the spec's example is HTML.
  - The `X-Api-Umbrella-Request-Id` header confirms the API Umbrella / api.data.gov gateway.
  - [NIMS cameras endpoint](https://api.waterdata.usgs.gov/nims/v0/cameras)
- **OBSERVED.** The same IP, at the same moment, with `api_key=DEMO_KEY` returned `HTTP 200`, `X-Ratelimit-Limit: 10`, `Remaining: 9`. The next call with header `X-Api-Key: DEMO_KEY` returned `Limit: 10`, `Remaining: 8`. This shows three things:
  - (a) NIMS reads both ways of sending the key.
  - (b) Both ways decrement the same counter.
  - (c) A keyed request is counted separately from the exhausted unkeyed bucket.
  - The DEMO_KEY limit on NIMS is 10/hour, not the 30/hour in the api.data.gov manual.
  - [NIMS cameras endpoint](https://api.waterdata.usgs.gov/nims/v0/cameras)
- **OBSERVED.** `api_key=NOT_A_REAL_KEY_123` returned `HTTP 403`, so NIMS validates keys. — [NIMS cameras endpoint](https://api.waterdata.usgs.gov/nims/v0/cameras)
- **Secondary, lower confidence.** A search summary of USGS dataRetrieval material said USGS rate-limits "per IP address per hour". I did not verify the wording in a primary source. — [dataRetrieval read_waterdata_functions](https://water.code-pages.usgs.gov/dataRetrieval/articles/read_waterdata_functions.html)

### Inferences
- **INFERRED, medium confidence.** The unkeyed NIMS limit is 2000/hour, counted per IP. That is unusually high next to the 1000/hour api.data.gov default, which suggests USGS set a custom per-API limit for NIMS.
- **INFERRED, medium confidence.** Here is the likely explanation for "a valid key gets 4000/hr on OGC but 2000/0 on NIMS". In API Umbrella, an API backend can carry its own rate-limit settings, and those replace the default limits of an ordinary key. Only keys with their own custom user-level limits, such as `DEMO_KEY` (here 10/hr), override them.
  - If NIMS has a custom 2000/hour limit, a normal key would also show 2000 on NIMS.
  - If that limit is also set to count by IP rather than by key, the keyed requests share the counter the unkeyed traffic already used up, so Remaining shows 0. That matches exactly what was seen.
  - The DEMO_KEY test proves keys can have separate counters on NIMS. Whether a normal key gets one is the open question.
- **INFERRED, lower likelihood.** The client may not actually have attached the key on the NIMS call, for example a session only adds the header for the OGC base URL. A wrong or invalid key would have returned 403, not 429, so a missing key fits the symptom better than a bad key. One way to tell:
  - A bogus key gives 403, so the gateway is checking keys.
  - If a call with the real key still shows `X-Ratelimit-Limit: 2000`, the key reached the gateway and NIMS's own limit is in force.
  - If the call never shows `Limit: 2000` alongside a key, the key is probably not being sent.
- **Practical guidance, INFERRED.**
  - Budget at most about 2000 NIMS calls per hour per machine.
  - Honor `Retry-After`.
  - Remember that the counter is rolling.
  - Use the S3 listing (section 4) for bulk time lookups, because S3 requests do not count against the api.data.gov limit.
  - For a higher NIMS limit, email nims@usgs.gov. The NIMS 429 message names that address, and api.data.gov says the agency sets higher limits.

### Gaps
- No official document states the NIMS-specific limit (2000/hour), whether it counts by IP or by key, or whether a normal api.data.gov key gets more on NIMS. I found no written explanation of the "valid key, still 2000/0" behavior.
- I could not test with a real (non-DEMO) key; none was available.
- The "4000/hr with a key on the OGC API" figure came from the caller. I did not find it documented.

## 2. `/cameras` record fields and `returnFields`

### Takeaway
The official Camera schema lists: camId, nwisId, camName, camDesc, lat, lng, stateAbrv, tz, defaultPCode, createdDate, modifiedDate, newestImageDT, TL_enabled, TL_lastGeneratedDT, TL_lastImageUsedDT, hideCam, overlayDir, thumbDir, smallDir, tlDir, the `ingest` object, and locus. `siteId` is only a query parameter. `oldestImageDT` is not in the spec or in a live record. `returnFields` is a comma-separated list, and `camId` is always returned.

### Cited Findings
- **OFFICIAL.** `/cameras` query parameters:
  - `camId` (string)
  - `siteId` ("NWIS site ID to fetch cameras at this site", e.g. `05366800`)
  - `returnFields`: "A comma-separated list of camera fields to include in the response... (Note that `camId` field returned in all requests, regardless of whether it is provided in the `returnFields` query parameter)"
  - With no filter it returns all cameras ("All cameras (default)").
  - The response is a JSON array.
  - [NIMS OpenAPI JSON](https://api.waterdata.usgs.gov/nims/v0/openapi.json)
- **OFFICIAL.** Camera schema fields and their spec descriptions. `required: [camId]` and `additionalProperties: true`. — [NIMS OpenAPI JSON](https://api.waterdata.usgs.gov/nims/v0/openapi.json)
  - **Identity and location:**
    - `camId`: unique ID.
    - `nwisId`: NWIS site; optional, because "not all cameras installed at official gaging site".
    - `camName`, `camDesc`.
    - `lat`, `lng`: strings, not numbers.
    - `stateAbrv`: 2-letter code.
    - `tz`: "Canonical timezone name", e.g. `US/Central`.
    - `defaultPCode`: e.g. `00065` gage height or `00060` discharge.
  - **Dates:**
    - `createdDate`, `modifiedDate`, `newestImageDT` ("ISO Date of last successful image ingestion"), `TL_lastGeneratedDT`, `TL_lastImageUsedDT`: ISO strings ending in Z.
  - **Flags:**
    - `TL_enabled` (bool).
    - `hideCam` (bool): "Whether or not camera should be visible on webpages".
  - **Image base paths:**
    - `overlayDir`: full-size.
    - `thumbDir`: H≈200px.
    - `smallDir`: W≈720px.
    - `tlDir`: timelapse.
  - **`ingest` object:**
    - `period`: enum `"247"` | `"daylight"` | `"start-end"`.
    - `intr`: interval in minutes, "starting at the zeroth minute of each hour".
    - `hourlyStart` (bool).
    - `specificArr`: list of UTC HH:MM times.
    - `periodStart` / `periodEnd`: UTC HH:MM, used for start-end.
    - `daylightStartOffset` / `daylightEndOffset`: minutes.
  - **Other:**
    - `locus`: legacy field, "always returns `aws` now".
- **OFFICIAL.** The NIMS docs page shows `returnFields=camName,newestImageDT` as its example and describes `smallDir` as 720px on the largest dimension. — [NIMS docs](https://api.waterdata.usgs.gov/docs/nims)
- **OBSERVED.** A real record (`/cameras?camId=WI_Milwaukee_River_near_Cedarburg`) contained exactly these keys: camId, nwisId (`04086600`), camName, camDesc, lat, lng, stateAbrv, tz (`US/Central`), createdDate, modifiedDate, newestImageDT (`2026-11-16T22:00:09.000Z`), TL_enabled, TL_lastGeneratedDT, TL_lastImageUsedDT, hideCam, overlayDir, thumbDir, smallDir, tlDir, `ingest: {"period":"247","intr":60,"specificArr":[]}`, and `locus:"aws"`.
  - It had no `siteId`, `oldestImageDT`, or `defaultPCode`, and `ingest.hourlyStart` was absent.
  - [NIMS cameras endpoint](https://api.waterdata.usgs.gov/nims/v0/cameras?camId=WI_Milwaukee_River_near_Cedarburg)

### Inferences
- **INFERRED, high confidence.** Treat every field except `camId` as optional and use `.get()`. The schema allows extra properties, and the live record omitted fields the spec lists.
- **INFERRED, high confidence.** Filter on `nwisId`; there is no `siteId` field in the response. `oldestImageDT` does not exist in v0. To find a camera's earliest image, call `/listFiles?camId=X&recent=false&limit=1`, or list S3 from the start of the prefix.
- **INFERRED.** To list river cameras cheaply, make one call to `/cameras?returnFields=camName,nwisId,lat,lng,stateAbrv,tz,hideCam,newestImageDT,smallDir,ingest`. I did not test whether nested `ingest` can be selected through `returnFields`.
- **INFERRED.** Skip `hideCam: true` cameras and test cameras (for example camIds containing `Test`; `AK_AFO_Test_Station` exists).

### Gaps
- I found no official word on `oldestImageDT`, `siteId` as a response field, or `ingest.intr` semantics beyond the schema text.
- I did not fetch the full camera list, to avoid a large unkeyed or DEMO_KEY call, so I have no camera count.

## 3. `/listFiles` parameters, response format, and filename/time format

### Takeaway
`/listFiles?camId=` (required) returns a JSON array of filename strings, or of objects when `rawItem=true`. `limit` defaults to 1000 with a maximum of 50000. `recent` defaults to true, meaning newest first, and only the literal `false` switches to oldest first. `after` and `before` are inclusive and accept ISO 8601 or NIMS-style dates. Filenames are `<camId>___YYYY-MM-DDTHH-MM-SSZ.jpg` and the time is UTC.

### Cited Findings
- **OFFICIAL.** `/listFiles` parameters:
  - `camId`: required.
  - `limit`: integer, min 1, max 50000, default 1000.
  - `recent`: "Return the most recent files instead of the oldest (default: true). Only the literal string 'false' switches to oldest-first."
  - `after`: "on or after this date (ISO 8601 or NIMS-standard date string)", examples `2025-12-31T00:00:00.000` and `2025-12-31T00-00-00Z`.
  - `before`: "on or before".
  - `rawItem`: "Only the literal string 'true' enables raw items."
  - [NIMS OpenAPI JSON](https://api.waterdata.usgs.gov/nims/v0/openapi.json)
- **OFFICIAL.** Error responses, with these exact messages:
  - 400 for a missing or invalid camId.
  - 404 for an unknown camera.
  - 422 for a bad limit ("Must be a positive integer <= 50000"), a bad recent or rawItem value ("Must be 'true' or 'false'"), a bad date format, or "'after' must be earlier than 'before'".
  - [NIMS OpenAPI JSON](https://api.waterdata.usgs.gov/nims/v0/openapi.json)
- **OFFICIAL.** The response is either an array of filename strings or an array of RawItem objects `{camId, filename, timestamp, fs}`. The spec types `fs` as integer and describes it as "Image file size in kb", with the example `"770000"`. Filenames are not URLs: `smallDir + filename` gives the 720px image and `overlayDir + filename` the full-size one. Example filename: `CAM123___2026-01-01T00-00-10Z.jpg`. Time-lapse files are not listed. — [NIMS OpenAPI JSON](https://api.waterdata.usgs.gov/nims/v0/openapi.json); [NIMS docs](https://api.waterdata.usgs.gov/docs/nims)
- **OBSERVED.** `listFiles?camId=WI_Milwaukee_River_near_Cedarburg&limit=3&rawItem=true&after=2025-01-15T12:00:00Z&before=2025-01-15T15:00:00Z` returned 3 items, newest first. The first was `{"camId":"...","filename":"WI_Milwaukee_River_near_Cedarburg___2025-01-15T14-00-02Z.jpg","timestamp":"2025-01-15T14-00-02Z","fs":203128}`.
  - `fs` is a JSON integer.
  - A value of about 203,128 looks like bytes of the full-size image, not kb, which contradicts the spec's wording.
  - ISO input with a `Z` suffix was accepted.
  - [NIMS listFiles](https://api.waterdata.usgs.gov/nims/v0/listFiles)
- **OBSERVED.** Adding `recent=false` returned a plain string array in ascending order: `...12-00-03Z.jpg`, `...13-00-02Z.jpg`, `...14-00-02Z.jpg`. — [NIMS listFiles](https://api.waterdata.usgs.gov/nims/v0/listFiles)
- **OFFICIAL.** All ingest schedule times (`specificArr`, `periodStart`, `periodEnd`) are documented as UTC. — [NIMS OpenAPI JSON](https://api.waterdata.usgs.gov/nims/v0/openapi.json)
- **OBSERVED, evidence that filename times are UTC:**
  - (a) S3 key `720/AK_AFO_Test_Station/AK_AFO_Test_Station___2026-07-27T22-31-23Z.jpg` has S3 `LastModified` `2026-07-27T22:32:01Z`, which is UTC and about 38 seconds later. Each of the 5 listed keys had LastModified 25–40 seconds after the filename time.
  - (b) A US/Central camera's `newestImageDT` was `2026-11-16T22:00:09Z` when the request was made at 22:53 UTC (16:53 CST). Read as local time, that value would be in the future.
  - [S3 bucket listing](https://usgs-nims-images.s3.amazonaws.com/?list-type=2&max-keys=5&prefix=720/)

### Inferences
- **INFERRED, high confidence.** Filename times are UTC capture or ingest times. The `Z` suffix and the S3 LastModified offsets agree. Parse them with `datetime.strptime(ts, "%Y-%m-%dT%H-%M-%SZ").replace(tzinfo=timezone.utc)` after splitting on `"___"`. Use `rsplit("___", 1)` in case a camId contains underscores; many do, but not triple underscores.
- **INFERRED.** Images land a few seconds after the scheduled minute (`:00:02`, `:00:03`), so timestamps are not exactly on the hour.
- **INFERRED, recommended nearest-image method with NIMS.**
  1. Call `/listFiles?camId=X&after=T-Δ&before=T+Δ&limit=50000&rawItem=true` with Δ about 1–2 × `ingest.intr` minutes.
  2. Parse the timestamps and pick the one with the smallest `|ts - T|`.
  3. If the result is empty, widen Δ.
  - This costs one API call per (camera, time).
  - A single `before=T&limit=1` (newest first) plus `after=T&recent=false&limit=1` also works, at 2 calls per query.
- **INFERRED.** Do not rely on the `fs` unit.

### Gaps
- No official text says in words that filename timestamps are UTC. That conclusion rests on the `Z` suffix, the UTC ingest-schedule docs, and the observed LastModified times.
- I did not test a naive ISO input without `Z`. How the server reads time-zone-less input, possibly as UTC, is undocumented.
- The behavior when more than 50000 files fall in a window is undocumented; it presumably truncates at `limit`.

## 4. S3 bucket `usgs-nims-images`: anonymous listing and the 720-px folder

### Takeaway
The bucket allows anonymous ListObjectsV2. A request with `list-type=2&prefix=720/&max-keys=5` returned HTTP 200 with keys, from region us-east-1. 720px images live under `720/<camId>/`, full-size under `overlay/<camId>/`, and thumbnails under `thumbnail/<camId>/`. Keys use the same filename as `/listFiles`, so an S3 listing with `prefix=720/<camId>/` and `start-after` can find the nearest image without using NIMS rate limit.

### Cited Findings
- **OBSERVED.** An unsigned `GET https://usgs-nims-images.s3.amazonaws.com/?list-type=2&max-keys=5&prefix=720/` returned:
  - `HTTP 200`, `x-amz-bucket-region: us-east-1`, `IsTruncated: true`, and a `NextContinuationToken`.
  - Keys such as `720/AK_AFO_Test_Station/AK_AFO_Test_Station___2026-07-27T22-31-23Z.jpg` (Size 40129 bytes), listed in ascending time order.
  - [S3 listing](https://usgs-nims-images.s3.amazonaws.com/?list-type=2&max-keys=5&prefix=720/)
- **OFFICIAL.** The path layout:
  - `smallDir` = `https://usgs-nims-images.s3.amazonaws.com/720/{camId}/` (W≈720px)
  - `overlayDir` = `.../overlay/{camId}/`
  - `thumbDir` = `.../thumbnail/{camId}/`
  - `tlDir` = `.../timelapse/{camId}/`, holding `{camId}_720.mp4`
  - The docs also mention a `{camId}_newest.jpg` latest-image object under the base path.
  - [NIMS OpenAPI JSON](https://api.waterdata.usgs.gov/nims/v0/openapi.json); [NIMS docs](https://api.waterdata.usgs.gov/docs/nims)
- **OBSERVED.** A live `smallDir` value is `https://usgs-nims-images.s3.amazonaws.com/720/WI_Milwaukee_River_near_Cedarburg/`. — [NIMS cameras endpoint](https://api.waterdata.usgs.gov/nims/v0/cameras?camId=WI_Milwaukee_River_near_Cedarburg)
- **OFFICIAL (AWS).** ListObjectsV2 supports `prefix`, `start-after`, `continuation-token`, and `max-keys` (up to 1000 per page), and returns keys in UTF-8 binary (lexicographic) order. — [AWS ListObjectsV2 API reference](https://docs.aws.amazon.com/AmazonS3/latest/API/API_ListObjectsV2.html)

### Inferences
- **INFERRED, high confidence.** Within one camera prefix, lexicographic order equals chronological order, because the timestamp is fixed-width and zero-padded. So `prefix=720/<camId>/&start-after=720/<camId>/<camId>___<T in YYYY-MM-DDTHH-MM-SSZ>&max-keys=1` returns the first image at or after T. The image just before T needs either:
  - a second listing with `start-after` set to roughly T − 2×intr, or
  - a `/listFiles` call with `before=T&limit=1`.
- **INFERRED, medium-high confidence.** Not tested: `start-after` with a real camId. I made only one listing, per the brief's limits. It is a standard S3 parameter.
- **INFERRED.** S3 requests do not go through api.data.gov, so they do not count against the 2000/hour NIMS limit. They are still public infrastructure, so keep requests modest.
- **INFERRED.** Image bytes can be fetched anonymously from `smallDir + filename`. I did not fetch an image, following the brief's no-download rule; the docs present these as public URLs.
- **INFERRED.** The 720 and overlay folders may not hold identical sets of files for every camera. Prefer the `720/` listing when you need 720px images, so every listed key exists.

### Gaps
- No official USGS page documents the bucket as an open-data bucket, its listing permission, or retention. Anonymous listing works today but could be withdrawn.
- I did not check whether `720/` covers the full history for old cameras.

## 5. HIVIS viewer and its relation to NIMS

### Takeaway
HIVIS (Hydrologic Imagery Visualization and Information System, https://apps.usgs.gov/hivis) is the public web viewer for NIMS imagery. NIMS is the AWS serverless backend that ingests, stores and serves the images and their metadata.

### Cited Findings
- **OFFICIAL.** HIVIS "serves as a primary interface for accessing imagery managed by NIMS". It offers map-based viewing of tens of millions of images and time-lapse videos alongside hydrologic data. It lives at https://apps.usgs.gov/hivis, its project page is https://www.usgs.gov/tools/hydrologic-imagery-visualization-and-information-system-hivis, and the contact is hivis@usgs.gov. — [NIMS HIVIS docs](https://api.waterdata.usgs.gov/docs/nims/hivis/)
- **OFFICIAL.** NIMS "operates on the USGS Cloud Hosting Solutions Amazon Web Services (AWS) cloud platform" with "a fully serverless architecture". It ingests images by scheduled pull, by push from authenticated cameras or edge devices, and by manual bulk upload. The contact is nims@usgs.gov. — [About NIMS](https://api.waterdata.usgs.gov/docs/nims/overview)
- **OFFICIAL.** HIVIS camera page URLs use the NIMS camId, e.g. `https://apps.usgs.gov/hivis/camera/WI_Milwaukee_River_near_Cedarburg`. The RIce-Net river-ice project cites NIMS and HIVIS as its image source, training on 2023 images and testing on 2024 images from that camera. — [RIce-Net README](https://github.com/stevensismart/RIce-Net)
- **OFFICIAL.** USGS published PyNIMS, a Python client and CLI for the NIMS API, on 2026-06-09, DOI 10.5066/P13FBPDN. The software page gives no implementation details. — [USGS PyNIMS page](https://www.usgs.gov/software/pynims-python-client-and-cli-usgs-nims-api)
- **OFFICIAL.** The v0 endpoints are "legacy", "fully supported", and a RESTful v1 is planned. — [NIMS OpenAPI JSON](https://api.waterdata.usgs.gov/nims/v0/openapi.json); [NIMS docs](https://api.waterdata.usgs.gov/docs/nims)

### Inferences
- **INFERRED.** A HIVIS camera URL slug equals `camId`, so camera IDs found in HIVIS can go straight into `/listFiles`.
- **INFERRED.** PyNIMS, through its DOI, may already wrap rate-limit handling and is worth checking before writing a custom client.

### Gaps
- I did not inspect the RIce-Net code or the PyNIMS source to see how they call NIMS or S3. The README and the USGS software page don't show this.
- No public v1 date was found.
