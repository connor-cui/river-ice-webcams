# Verified API facts for the river-ice pipeline

A Python pipeline can take ice labels from v1 `field-measurements`, find cameras through NIMS `/cameras`, and locate images by listing the public `usgs-nims-images` bucket. Official docs and clients confirm most mechanics; the ice strings, cursor paging and the NIMS 2000/hour ceiling were confirmed only by the project's own run. USGS publishes no `control_condition` enum, no numeric rate limits, and no statement that the bucket is open.

Confidence: **High** = USGS doc or spec, or a live observation; **Med** = official USGS client code; **Low** = inference.

| # | Fact | Conf. | Source |
|---|---|---|---|
| 1a | `control_condition` is a free string; the schema gives no enum. | High | [v1 schema](https://api.waterdata.usgs.gov/ogcapi/v1/collections/field-measurements/schema?f=json) |
| 1b | Legacy `control_type_cd` has 15 valid codes. The relevant ones are AICE (ice anchor), CICE (ice cover), SICE (shore ice) and CLER (clear); the rest cover debris, moss/algae, fill, scour, no flow, submerged and unspecified. | High | [NWIS list](https://water.usgs.gov/XML/NWIS/4.7/doc/ReferenceLists/ControlConditionsList.html) |
| 1c | USGS publishes the field rename but no code-to-string table. | High | [Migration guide](https://api.waterdata.usgs.gov/docs/ogcapi/migration/) |
| 1d | `control_condition` is filled on Discharge records and null on ReferencePrimary readings. | Med | [Fixtures](https://raw.githubusercontent.com/DOI-USGS/dataretrieval-python/main/tests/data/waterdata_ogc_fixtures.json) |
| 2a | v1 has been live since 2026-09-04, and v0 field-measurements stays up until June 2027. In v1, `time` is a UTC date and `time_of_day` holds the clock time. | High | [V1 blog](https://waterdata.usgs.gov/blog/api-v1-release/) |
| 2b | `time=` accepts an RFC 3339 value, a `/` interval or an ISO 8601 duration. Write an open start as `../date`; a bare `/date` returns 400. | High/Med | [Schema](https://api.waterdata.usgs.gov/ogcapi/v1/collections/field-measurements/schema?f=json); [policy.py](https://raw.githubusercontent.com/DOI-USGS/dataretrieval-python/main/dataretrieval/ogc/policy.py) |
| 2c | `bbox=xmin,ymin,xmax,ymax` (lon/lat), `properties=` as a comma list, `skipGeometry=true`, `limit` ≤ 50000. | Med | [requests.py](https://raw.githubusercontent.com/DOI-USGS/dataretrieval-python/main/dataretrieval/ogc/requests.py) |
| 2d | Any property can be filtered on. A comma-joined value is read as one value, so send several values as a CQL2 `in` POST. | High/Med | [OGC docs](https://api.waterdata.usgs.gov/docs/ogcapi/); [utils.py](https://raw.githubusercontent.com/DOI-USGS/dataretrieval-python/main/dataretrieval/waterdata/utils.py) |
| 2e | Follow the `rel="next"` href until it is missing. | High | [OGC docs](https://api.waterdata.usgs.gov/docs/ogcapi/) |
| 3a | Send the key in the `X-Api-Key` header (preferred) or as `api_key`. The official clients read it from the env var `API_USGS_PAT`. | High | [Keys docs](https://api.waterdata.usgs.gov/docs/ogcapi/keys/); [credentials.py](https://raw.githubusercontent.com/DOI-USGS/dataretrieval-python/main/dataretrieval/credentials.py) |
| 3b | No numeric limits are published. A 429 `OVER_RATE_LIMIT` comes with `Retry-After`, and the window rolls rather than resetting on the hour. | High | [Keys docs](https://api.waterdata.usgs.gov/docs/ogcapi/keys/); [API Umbrella](https://api-umbrella.readthedocs.io/en/latest/api-consumer/rate-limits.html) |
| 3c | Unkeyed NIMS requests show a limit of 2000. A bogus key gets 403, so keys are validated. | High | [NIMS cameras](https://api.waterdata.usgs.gov/nims/v0/cameras) |
| 3d | `/cameras` takes `camId`, `siteId` and `returnFields`. Records hold `nwisId`, string `lat`/`lng`, `tz`, `newestImageDT`, `hideCam`, `smallDir` and `ingest`. | High | [NIMS OpenAPI](https://api.waterdata.usgs.gov/nims/v0/openapi.json) |
| 3e | `/listFiles` requires `camId`. `limit` is 1–50000 (default 1000), `recent=false` gives oldest first, and `after`/`before` are inclusive ISO 8601. `rawItem=true` returns objects. | High | [NIMS OpenAPI](https://api.waterdata.usgs.gov/nims/v0/openapi.json) |
| 3f | Filenames follow `<camId>___YYYY-MM-DDTHH-MM-SSZ.jpg`, and the image URL is `smallDir + filename`. UTC is inferred. | High/Low | [NIMS docs](https://api.waterdata.usgs.gov/docs/nims) |
| 4a | Anonymous ListObjectsV2 returns 200 (us-east-1). Prefixes are `720/`, `overlay/` and `thumbnail/` plus `<camId>/`. | High | [S3 listing](https://usgs-nims-images.s3.amazonaws.com/?list-type=2&max-keys=5&prefix=720/) |
| 4b | Keys sort by time, so `start-after` plus `max-keys=1` finds the next image (untested). | Med | [AWS docs](https://docs.aws.amazon.com/AmazonS3/latest/API/API_ListObjectsV2.html) |
| 4c | S3 calls skip api.data.gov limits, but open access is undocumented. | Low | Inference |

## Confirmed by the project's own live run on 2026-11-16

A keyed v1 field-measurements request returned **HTTP 200 with `X-RateLimit-Limit: 4000`**. Exact-match filters for **"Ice - Cover", "Ice - Shore", "Ice - Anchor" and "Clear"** all returned records; matching them to CICE, SICE, AICE and CLER is an inference. `time` came back as a date and `time_of_day` as a UTC clock string. **`rel=next` links carried an opaque `cursor=`** rather than the docs' `offset=`. NIMS `/cameras` returned **1422 records**, with the gage in `nwisId`. A **keyed NIMS request still got 429 with limit 2000**.

## Conclusion

Budget the two APIs separately: about 4000 calls/hour on field-measurements with a key, and a hard 2000/hour on NIMS either way. Use S3 listings for bulk image lookup.
