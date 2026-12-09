# Minimum viable live river-ice monitor: feasibility, hosting limits and costed build plan

Researched 2026-12-08 (AI-assisted, Claude). Read-only on the project and site; nothing deployed, pushed or edited.
Local facts cite file paths; web facts cite links. One local measurement was run (DINOv2-S CPU timing, script kept
outside the project in the session scratchpad). "Inference" means my reasoning, not a sourced fact.

**What exists today (local sources):**
- `src/try_model.py --model v1` already does the full single-camera path:
  - list the newest frames with `pair_images.list_window`;
  - download from `https://usgs-nims-images.s3.amazonaws.com/`;
  - crop overlays (`qc_images.crop_px_for` / `bottom_px_for`);
  - embed with DINOv2-S/14 (`phase2_models.backbone`, input resized to 224x448);
  - apply the logistic probe (`models/dinov2_probe.joblib`, 12 KB);
  - for v1, add Platt calibration, the 95% conformal set and the LTT review flag (`|p-0.5| < 0.19`) from `src/v1_uncertainty.py` and `models/v1_uncertainty.json`.
  - `--season` runs the sticky HMM (`depth_phenology.hmm_posterior`).
- The DINOv2-S weights are the only large file: `~/.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth` = 88,283,115 bytes (local `ls`). The probe and the uncertainty pack are tiny.
- The site (`D:/os/30-code/river-ice-site`, Astro 7) has one Vercel function, `api/live.js`:
  - It calls `tools/live.mjs::latest()`, which lists the S3 bucket by prefix `720/<cam>/<cam>___<YYYY-MM-DD>` for the last 3 days and keeps frames from 08:00 to 16:00 local time (max 24).
  - Responses are CDN-cached (`s-maxage=600, stale-while-revalidate=1800`).
  - The browser cannot list the bucket (no CORS), so listing happens server-side.
  - `src/data/live.json` is a build-time fallback snapshot.
  - Frames are never scored: the README says "The model runs in Python, so live frames aren't scored". Each camera's `history` in `feed_cameras.json` holds pre-computed scores on labelled photos.
- The site folder is not a git repo; it is deployed from the laptop with `npx.cmd vercel deploy --prod` (README). The ML repo `connor-cui/river-ice-webcams` is **private** (`gh repo view`: `"isPrivate":true`), branch `methods-base`.

## 1. Where can the model run on a schedule for free or cheap?

### Takeaway
Feasible now at $0:
- **(a)** the home laptop with Windows Task Scheduler (simplest, but only runs when the laptop is on);
- **(b)** a GitHub Actions scheduled workflow. A private repo gets about 2,000 Linux minutes a month on GitHub Free, which is enough for 6 cameras every 3 to 6 hours. A public repo would be free with a 4-vCPU runner.

Not feasible on free tiers:
- Vercel Hobby cron runs only once a day, on 1 vCPU, for 300 s. PyTorch may fit the 500 MB Python bundle limit, but an ONNX build fits easily.
- Cloudflare Workers: 10 ms of CPU and 128 MB of memory.
- Hugging Face Gradio/Docker Spaces now need a PRO plan. HF Jobs cost about $0.01 per CPU-hour but need a credit balance.
- Google Colab: meant for interactive use; scheduling is a paid Colab Enterprise/GCP feature.

### Cited Findings
**GitHub Actions**
- Private repos: GitHub Free includes "$12 USD of included compute per month" and GitHub Pro "$18". Linux 2-core x64 is billed at $0.006/min (so about 2,000 / 3,000 minutes a month). Windows 2-core is $0.010/min and macOS $0.062/min. Cache storage is 10 GB per repo. Artifact storage is 500 MB (Free) or 1 GB (Pro). Past the allowance, usage is blocked unless a payment method is on file. — [GitHub Actions billing](https://docs.github.com/en/billing/concepts/product-billing/github-actions)
- "Standard GitHub-hosted runners in public repositories are free and don't reduce your included usage." — [GitHub Actions billing](https://docs.github.com/en/billing/concepts/product-billing/github-actions)
- Runner size: public repos get Linux with 4 CPU, 16 GB RAM, 14 GB SSD; private repos get 2 CPU, 8 GB RAM, 14 GB SSD. — [GitHub-hosted runners](https://docs.github.com/en/actions/reference/runners/github-hosted-runners)
- Schedule: "The shortest interval you can run scheduled workflows is once every 5 minutes"; runs "can be delayed during periods of high loads"; they "only run on the default branch"; and "In a public repository, scheduled workflows are automatically disabled when no repository activity has occurred in 60 days." — [Events that trigger workflows](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows)
- A job can run up to 6 hours on GitHub-hosted runners. — [Actions limits](https://docs.github.com/en/actions/reference/limits)
- Caching: "GitHub will remove any cache entries that have not been accessed in over 7 days." Runs can restore caches from the current or the default branch, and `schedule` runs can create caches in the default branch's scope. A job that runs every few hours keeps a pip/torch-hub cache warm. — [Dependency caching](https://docs.github.com/en/actions/reference/workflows-and-actions/dependency-caching)
- Acceptable use: Actions should not be used "as part of a serverless application" or, on GitHub-hosted runners, for "any other activity unrelated to the production, testing, deployment, or publication of the software project". — [GitHub Terms for Additional Products](https://docs.github.com/en/site-policy/github-terms/github-terms-for-additional-products-and-features)

**Vercel (Hobby)**
- Function limits on Hobby:
  - 2 GB memory / 1 vCPU;
  - 300 s default and maximum duration;
  - bundle size 250 MB uncompressed, or **500 MB for Python**;
  - a "Large functions" beta allows up to 5 GB (new projects are eligible by default; existing ones opt in with `VERCEL_SUPPORT_LARGE_FUNCTIONS`);
  - response body limit 4.5 MB;
  - the docs name "machine learning libraries" as a common cause of oversize bundles.
  - [Vercel Functions limits](https://vercel.com/docs/functions/limitations)
- Cron on Hobby: "Once per day" minimum interval, precision "Per-hour (±59 min)". Expressions that run more often "will fail during deployment". Cron Jobs are being moved to "Schedules". — [Vercel cron usage and pricing](https://vercel.com/docs/cron-jobs/usage-and-pricing)
- Hobby monthly included usage: Active CPU 4 CPU-hrs, Provisioned Memory 360 GB-hrs, 1,000,000 function invocations, 100 GB Fast Data Transfer. Going over usually means waiting 30 days. Runtime logs keep 1 hour. 100 deployments per day. Blob storage is available on Hobby. — [Vercel Hobby plan](https://vercel.com/docs/plans/hobby)
- CLI deploys upload at most 100 MB of source files on Hobby. — [Vercel limits](https://vercel.com/docs/limits)

**Hugging Face**
- "Static Spaces are free for everyone. Gradio and Docker Spaces run on compute and require a paid plan to create: PRO for personal accounts". CPU Basic is 2 vCPU / 16 GB / 50 GB non-persistent disk. Free hardware "go[es] to sleep" when unused. — [HF Spaces overview](https://huggingface.co/docs/hub/spaces-overview)
- HF Jobs are "available to any user or organization with a positive credit balance". Billing is per minute, only while Starting or Running. CPU Basic (2 vCPU, 16 GB) is $0.01/hour. The default timeout is 30 min. — [HF Jobs pricing](https://huggingface.co/docs/hub/jobs-pricing)
- Scheduled Jobs exist (cron syntax or `@hourly`, e.g. `hf jobs scheduled uv run @hourly ...`). — [HF Jobs schedule](https://huggingface.co/docs/hub/en/jobs-schedule) (seen in search results; page not fetched in full)

**Cloudflare Workers (Free)**
- 10 ms CPU per HTTP request or Cron Trigger (network wait does not count), 128 MB memory, 64 MiB uncompressed Worker size, 5 Cron Triggers per account. — [Cloudflare Workers limits](https://developers.cloudflare.com/workers/platform/limits/)

**Google Colab**
- "Colab prioritizes interactive compute". Free runtimes are meant for users "actively programming in a notebook" and "may be terminated at any time without warning". Free-tier sessions last at most 12 h. Pro+ gets up to 24 h of continuous execution with compute units. Background execution is mentioned only for higher Google AI plans, without details. — [Colab FAQ](https://research.google.com/colaboratory/faq.html)
- Documented scheduled notebook runs are a **Colab Enterprise** (Google Cloud) feature. — [Colab Enterprise: schedule a notebook run](https://docs.cloud.google.com/colab/docs/schedule-notebook-run); [gcloud colab schedules create](https://docs.cloud.google.com/sdk/gcloud/reference/colab/schedules/create)

**Laptop (Windows Task Scheduler)**
- `WakeToRun` makes Task Scheduler "wake the computer when it is time to run the task". — [TaskSettings.WakeToRun](https://learn.microsoft.com/en-us/windows/win32/taskschd/tasksettings-waketorun)
- Local measurement, 2026-12-08: Intel Core Ultra 7 155U, torch 2.15.0+cpu, DINOv2-S/14 at 1x3x224x448, warm, median of 10 runs:

  | Threads | Batch | Time per image |
  |---|---|---|
  | 1 | 1 | 1,650 ms |
  | 2 | 1 | 896 ms |
  | 4 | 1 | 513 ms |
  | 2 | 8 | 812 ms |

  Model load from the local cache took 1.5 s; the model has 22.1 M parameters. The laptop's power state at the time was not checked.

### Inferences
- **Compute is not the bottleneck.** 6 cameras x 1 frame x 8 runs a day is about 50 images a day, under 1 minute of CPU a day even on 2 threads. On CI or serverless, the cost is environment setup: installing torch, fetching about 88 MB of weights, and starting Python.
- **GitHub Actions, private repo (as is):**
  - Estimated 2-4 min per run with torch + pip cache + torch-hub cache, or about 1-2 min with an onnxruntime-only environment (wheel size in section 2).
  - Every 3 h, that is 240 runs a month: about 480-960 min (torch) or 240-480 min (ONNX). That fits the roughly 2,000-minute GitHub Free allowance but uses up to about half of it. Every 6 h halves this. The per-run minutes are my estimate; measure the first runs.
  - The ML repo is private and full of data and research. A small **separate public repo** holding only the scoring script, probe, uncertainty pack and workflow would get free minutes and 4 vCPU. This is an owner decision (it publishes the model).
  - Public repos have the 60-day inactivity rule. I could not confirm whether a workflow's own commits count as "repository activity".
- **GitHub ToS:** a scheduled job that scores frames and publishes results for the project's own website is arguably "publication of the software project". It also resembles the "serverless application" use the terms exclude. At this tiny load the practical risk is low, but it is a gray area the owner should know about. Self-hosted runners are free but still under the same terms.
- **Vercel:**
  - Not viable with PyTorch on Hobby: the torch CPU wheel plus deps is large (exact Linux cp312 size not found), the plan has 1 vCPU, and cron runs once a day.
  - **An ONNX build** (onnxruntime about 28 MB wheel + about 88 MB fp32 model or about 23 MB int8, plus numpy and pillow) should fit the 500 MB Python limit. It could run as a Python function triggered externally (e.g., by a GitHub Actions `schedule` that only sends a `curl`).
  - It would need Vercel Blob or similar for state (HMM history), because functions have no persistent disk.
  - Active CPU use would be tiny (about 50 s a day, roughly 25 CPU-minutes a month, against 4 CPU-hrs).
  - This is the most "integrated" option but needs ONNX work and a site deploy.
- **Hugging Face Jobs:** at $0.01/h, 240 three-minute runs is about 12 h, roughly $0.12 a month. It is technically the cheapest paid option but needs a payment/credit balance (owner decision). Spaces are out unless the owner buys PRO.
- **Colab:** not suitable for unattended scheduling on consumer plans.
- **Cloudflare Workers:** cannot run the model; usable only as a free scheduler/proxy.
- **Laptop:** $0 and already has the venv, weights and code, but it only works when the laptop is on, awake and online. Good for a prototype and a first season of logging. Not good for a public "live" claim.

### Gaps
- Exact uncompressed size of the Linux CPU torch cp312 wheel. The PyTorch index page did not show sizes.
- Whether GitHub Student Developer Pack status gives GitHub Pro Actions minutes on this account: not verified (see https://education.github.com/pack).
- How GitHub rounds per-job minutes for billing: not confirmed on the pages fetched.
- Whether bot commits reset the public-repo 60-day schedule timer.
- HF PRO price: not fetched.

## 2. Can DINOv2-S be exported to ONNX and run with onnxruntime? CPU latency?

### Takeaway
Yes: community ONNX exports of `dinov2_vits14` exist, and PyTorch 2.15's default dynamo exporter handles a fixed-shape export. onnxruntime is a 17-28 MB wheel versus a multi-hundred-MB torch install. I found **no published CPU latency** for DINOv2-S under onnxruntime. Local torch-CPU timing is 0.5-0.9 s per 224x448 image on 2-4 threads, and ONNX is expected to be similar or somewhat faster. INT8 dynamic quantization is the recommended route for transformers but is not lossless, so it needs a parity check against the frozen v1 scores.

### Cited Findings
- `torch.onnx.export(model, (input_tensor,), "my_model.onnx", input_names=["input"], dynamo=True)`. "Changed in version 2.9: `dynamo` is now True by default"; this is "the recommended and default way to export models to ONNX". Use `dynamic_shapes` only if inputs vary. — [PyTorch 2.15 ONNX docs](https://docs.pytorch.org/docs/2.15/onnx.html)
- A community repo runs DINOv2 ONNX models with onnxruntime (default file `dinov2_vits14.onnx`). It offers pre-exported vits14/vitb14 models and points to an `onnx_export_merge` branch for export. It reports no timings and does not discuss position-embedding interpolation. — [sefaburakokcu/dinov2_onnx](https://github.com/sefaburakokcu/dinov2_onnx); pre-exported small model: [sefaburak/dinov2-small-onnx](https://huggingface.co/sefaburak/dinov2-small-onnx)
- onnxruntime 1.32.0 (released 2026-11-13): manylinux cp312 x86_64 wheel 27.8 MB, win_amd64 cp312 wheel 16.7 MB. — [PyPI onnxruntime](https://pypi.org/project/onnxruntime/#files)
- Quantization: "it is recommended to use dynamic quantization for RNNs and transformer-based models". "Quantization is not a loss-less transformation". "The performance improvement depends on your model and hardware"; it is "not rare to get worse performance on old devices". — [ONNX Runtime quantization](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)
- Local timing (section 1): torch CPU 513 ms per image at 4 threads, 896 ms at 2 threads, 1,650 ms at 1 thread, on the laptop's i7-155U. Local measurement, not a published benchmark.
- The project resizes every crop to 224x448 (`H, W = 224, 448` in `src/phase2_models.py`), which is 16x32 = 512 patches. That is about 2x the tokens of the 224x224 public exports.

### Inferences
- Export with a **fixed 1x3x224x448 input**, so DINOv2's position-embedding interpolation becomes a constant. Output the CLS embedding exactly as `phase2_models.backbone("dinov2_vits14")(x)` returns it (`try_model.embed` uses `m(x)` for v1).
- Parity test before adopting ONNX:
  - re-embed a fixed set of dev crops (e.g., 200);
  - require max |Δ embedding| < 1e-3;
  - require identical probe calls and review flags, and |Δp| < 0.005.
  - Only fp32 ONNX can claim "same model as v1". INT8 changes the scores, so the Platt, conformal and LTT numbers would no longer be validated.
- Do not use the 224x224 community exports: wrong input shape, so the embeddings would differ from the ones the probe was trained on.
- The onnxruntime path removes torch and torchvision from the runtime environment. Preprocessing (resize to 224x448, ImageNet normalization) is easy to re-implement in numpy/PIL; check it against `EVAL_TF` in the parity test.

### Gaps
- No primary source gives DINOv2-S onnxruntime CPU latency. I did not install onnx/onnxruntime to measure, because that needs a package download. It is a 1-hour task once the owner approves installing packages.

## 3. USGS NIMS bucket: frame cadence, listing cost and latency, etiquette, camera metadata

### Takeaway
- **Cadence:** most cold-region cameras post a frame every 60 minutes (341 of 481 in `cameras_cold.csv`); some post every 15 or 5 minutes. The six site cameras show 60-minute spacing. Scoring every 3-6 hours therefore always finds a fresh frame.
- **Listing:** one S3 ListObjectsV2 call per camera per run, with prefix = today's date. The bucket owner (USGS) pays for anonymous requests, and the anonymous listing is undocumented. Etiquette: few calls, sequential, backoff on errors.
- **Metadata:** the documented route is the NIMS API (`/cameras`, `/listFiles`, api.data.gov keys, about 2,000 requests/hour observed).

### Cited Findings
- Local: `data/interim/cameras_cold.csv` (481 cameras, `ingest.intr` from the NIMS `/cameras` API): 60 min 341, 15 min 71, 5 min 48, 61 min 8, 30 min 8, others 4.
- Local: `src/data/live.json` (listed 2026-11-29). The six feed cameras have 60-minute gaps within daylight, plus the 960-minute overnight gap from the 08-16 filter. Some show 120-minute gaps, i.e. a missed frame.
- Prior project notes, which cite the official docs:
  - The NIMS camera schema's `ingest` object has `period` (`"247"` | `"daylight"` | `"start-end"`) and `intr` (interval in minutes "starting at the zeroth minute of each hour").
  - `newestImageDT` is the "ISO Date of last successful image ingestion".
  - `smallDir` is the 720-px folder.
  - [NIMS OpenAPI](https://api.waterdata.usgs.gov/nims/v0/openapi.json); [NIMS docs](https://api.waterdata.usgs.gov/docs/nims); summarized in `research_notes/USGS river ice API details/nims_s3.md` §2
- `/listFiles?camId=` returns file names newest first by default (`limit` up to 50,000; `after`/`before` filters). File names are `<camId>___YYYY-MM-DDTHH-MM-SSZ.jpg` (UTC). — `nims_s3.md` §3, citing [NIMS docs](https://api.waterdata.usgs.gov/docs/nims)
- NIMS rate limits:
  - Unkeyed requests showed `X-Ratelimit-Limit: 2000` and a 429 with `Retry-After`; keys come from api.data.gov.
  - The api.data.gov default is 1,000/hour per key; counters are rolling.
  - For higher limits, contact nims@usgs.gov.
  - `nims_s3.md` §1, citing [NIMS docs](https://api.waterdata.usgs.gov/docs/nims) and [api.data.gov manual](https://api.data.gov/docs/developer-manual/)
- The S3 bucket `usgs-nims-images` (us-east-1) allows anonymous ListObjectsV2. Folders: `720/<camId>/`, `overlay/<camId>/` (full size), `thumbnail/<camId>/`. — `nims_s3.md` §4
- "The bucket has no AWS Open Data registry entry, so anonymous listing is an undocumented convenience. The documented route is NIMS `/listFiles`". A planning-era S3 match took about 1.1 s per visit. — `docs/plan.md` line 111
- Cost and etiquette:
  - In a normal (non-Requester-Pays) bucket, the owner pays: "You pay for requests made against your S3 buckets and objects".
  - S3 Standard GET is $0.0004 per 1,000 in US East. "LIST requests ... are charged at the same rate as S3 Standard PUT, COPY, and POST requests" (that rate did not render on the page).
  - [AWS S3 pricing](https://aws.amazon.com/s3/pricing/)
- HIVIS (https://apps.usgs.gov/hivis) is the public viewer; NIMS is the backend that ingests and serves images and metadata. — `nims_s3.md` §5
- The site already lists by date prefix with a 12 s timeout and at most 6 pages (`tools/live.mjs`). The bucket blocks browser listings (no CORS) (README).

### Inferences
- Per run and camera, one LIST on `720/<cam>/<cam>___<today UTC>` returns at most 288 keys (5-min cameras), well under the 1,000-key page. Take the newest key whose time falls in daylight. If it is empty early in the UTC day, also list yesterday.
- 6 cameras x 8 runs x 30 days is about 1,440 LISTs plus 1,440 GETs of about 50-100 KB images a month. That is negligible cost to USGS and well under any rate limit.
- Use the 720-px images (what `try_model` and the site already use). The model resizes to 224x448 anyway.
- Etiquette:
  - sequential requests with about 0.2 s pauses (`http_cache.get(..., pause=0.2)` already does this);
  - a descriptive User-Agent;
  - honor 429/503 and `Retry-After`;
  - cache listings;
  - never re-list history on every run.
- Use NIMS `/cameras?camId=...&returnFields=newestImageDT,ingest,hideCam` (keyed) once a day as a **staleness/health check**: if `newestImageDT` is more than 3x `intr` old, mark the camera "offline". Do not use it for frame discovery.
- The site's function and the scorer list the same prefixes. If the scorer writes the frame key it scored, the site can show "scored frame" vs "newest frame" without extra listing.

### Gaps
- No official USGS statement on acceptable request volume against the S3 bucket.
- Exact current S3 LIST price (table did not render).
- Whether NIMS frame posting lags capture time (time from photo to S3): not measured.

## 4. Bad-input handling: quality gates, camera moves, night detection

### Takeaway
`qc_images.py` already provides darkness (mean grey < 40), blank (std < 15), small-file (< 15 KB) and blur (Laplacian variance < 100) checks. The **blur check cannot be a hard gate**: the project's pilot found it mostly flags smooth snow-covered ice, and fog and lens snow are documented as not detected. Two gates are worth adding:
- night by **sun elevation** (replacing the fixed 08/09-16 local-hour windows);
- camera move/obstruction by **embedding distance to a per-camera reference**. This is free, because the DINOv2 embedding is computed anyway, but thresholds must be calibrated on the project's unlabelled daily frames.

### Cited Findings
- `src/qc_images.py`:
  - flags `dark` (mean grey < 40), `blur` (Laplacian variance < 100), `blank` (grey std < 15), `small` (< 15 KB) and `unreadable`, all on the overlay-cropped image.
  - Pilot note: "low Laplacian variance mostly marks smooth snow-covered ICE, not blur; fogged frames scored 245-463. Raising the blur threshold would remove ice frames preferentially, so it stays at 100 and fog is a known limitation."
  - Per-camera top/bottom overlay crops: 100 px top by default, 120 px for two AK cameras, 50-70 px bottom for 23 cameras.
- `src/try_model.py` docstring: v1 "was tested ... only on northern-US USGS cameras in daylight, Nov-Apr, with full ice cover vs clear water. Shore ice, night photos, fog, snow on the lens, or other kinds of cameras are outside what it was tested on."
- Daylight windows are currently fixed local hours: 09-15 in `try_model.camera_frames`, 09-16 in `v1_uncertainty.season`, 08-16 in the site's `tools/live.mjs`.
- `src/v1_uncertainty.py` says a "usability gate" was **not adopted** (failed or untested rule).
- Astral computes solar elevation/azimuth (`pip install astral`, Apache-2.0). It does not correct for observer elevation or for temperature/pressure in refraction. That is fine for a day/night gate. — [Astral docs](https://astral.readthedocs.io/); [PyPI astral](https://pypi.python.org/pypi/astral)
- Camera `lat`/`lng` and `tz` come from NIMS `/cameras` and are already in `cameras_cold.csv` (`nims_s3.md` §2; local CSV header).

### Inferences
- **Gate order per frame:**
  1. **fetch OK**;
  2. **sun elevation ≥ about 10°** at the camera's lat/lng and frame time. This adapts to latitude and season: Alaska in December gets few or no frames, which is correct. Pick the threshold so the kept frames overlap the 09-15/16 window the model was validated on;
  3. **`unreadable`/`small`/`blank`/`dark`** become hard skips;
  4. **`blur`** is logged only, never a skip;
  5. **camera-move check**;
  6. score;
  7. review flag.

  Skipped frames are logged with a reason, and the run falls back to the next-newest daylight frame (up to about 3 tries).
- **Camera move / obstruction:**
  - Keep a per-camera reference: the mean DINOv2 CLS embedding of about 10 recent frames that passed QC, refreshed weekly but frozen when a move is suspected. Compute the cosine distance of each new frame to it.
  - Ice vs open water also moves the embedding. So either (a) set the alarm threshold per camera from the distribution of week-to-week distances in past winters, or (b) compare only the top band and banks, where the scene should be static.
  - The project already has DINOv2-S CLS + mean-patch embeddings for unlabelled every-2nd-day frames (`src/unlab_frames.py daily`/`embed`, `data/unlab/`). Those can set thresholds without new downloads.
  - A cheaper non-ML alternative: OpenCV ORB keypoint match or phase correlation against a reference frame on the cropped top half. A large shift or few matches means "camera moved". Both are about 1 s of CPU.
- **Lens snow / fog:** no validated detector exists. Proxies:
  - a large drop in grey std together with high embedding distance;
  - an "ice or open" conformal set (the model is unsure).
  These should route to REVIEW, not to a skip.
- **The overlay crop is per camera.** A camera whose overlay format changes would leak text into the crop. A camera-move alarm also catches big overlay changes.

### Gaps
- No calibrated thresholds yet for the sun-elevation gate or the embedding-drift alarm. They need a few hours on `data/unlab/` history.
- No published method specific to webcam move detection was looked up; the approaches above are standard practice, stated as inference.

## 5. Monitoring: what to log, simple drift checks

### Takeaway
Log one JSON line per camera per run (inputs, QC, scores, flags, timings, versions) and keep a small per-camera daily table for the HMM. Run weekly checks on:
- staleness;
- share of frames skipped by QC;
- **share flagged for REVIEW** (expected about 8% if inputs look like dev data);
- share of "ice or open" conformal sets;
- per-camera score distribution vs the same month last winter;
- the embedding-distance alarm.

Treat any of these out of range as "look at the photos", not as automatic retraining.

### Cited Findings
- v1 operating points from dev out-of-fold scores (`models/v1_uncertainty.json`, `src/v1_uncertainty.py`, `results/depth_summary.txt`):

  | Item | Value | Held-out result |
  |---|---|---|
  | Platt calibration | slope 1.187, intercept -0.968 | |
  | Conformal set, α = 0.05 | q_open 0.545, q_ice 0.745 | coverage ice 0.970, open 0.945 |
  | LTT review margin | 0.19 | selective error 0.035 at 92% coverage |
  | HMM | prior 0.212, stay 0.98, temper 0.5, p0_ice 0.1; ice runs ≥ 7 days | |

  The 92% coverage means about 8% of photos get flagged.
- `try_model.py`: on dev data "the 8% most doubtful photos held 44% of the model's errors" (margin 0.194, set for v2, a guide only for v1/v3).
- The HMM is forward-backward (`depth_phenology.hmm_posterior`: "Returns P(ice) per day (forward-backward) and the Viterbi path"). The daily state was "as accurate as a plain threshold ... but switches far less (about 1 ice period per winter instead of 5)". Season dates were "no more accurate than a plain threshold (about 11 days from USGS on average)" (`try_model.py` docstring; `v1_uncertainty.py`).
- The site's Vercel runtime logs keep 1 hour on Hobby, so durable logs must live elsewhere. — [Vercel Hobby plan](https://vercel.com/docs/plans/hobby)

### Inferences
- **Per-frame log record (JSONL):**
  - Run: `run_id`, `utc_run`, `model` (v1 + sha256 of the probe joblib + weights file), `code_version` (git sha), `host` (laptop/actions).
  - Frame: `cam`, `frame_key`, `frame_utc`, `frame_age_min`, `fetch_ms`, `http_status`, `bytes`.
  - Quality and gates: `sun_elev`, `qc` (mean_grey, std_grey, lap_var, kb, flags), `ref_cos_dist`, `skipped_reason`.
  - Model outputs: `p_raw`, `p_cal`, `answer_set`, `review`, `embed_ms`.
  - About 400 bytes per record. 50 records a day is about 7 MB a year, fine to commit or store as a file.
- **Daily table per camera:** `day`, `n_frames`, `mean_logit`, `p_day` (Platt), `p_hmm_filtered`, `state`. Re-run forward-backward over the season-to-date each run (cheap). Show **today's value as the filtered estimate**: for the last day, forward-backward equals forward-only. Past days may change as new days arrive, and the site should say so. The validated numbers were for whole-season smoothed states, not real-time filtered ones.
- **Weekly drift checks (per camera and pooled):**
  1. Staleness: newest scored frame older than 2x the run interval, or NIMS `newestImageDT` older than 3x `intr`.
  2. QC skip rate over 30% in daylight: camera dirty, obstructed or failing.
  3. REVIEW share: expected about 8% pooled. Alarm if over 20% for a camera-week.
  4. "ice or open" set share: alarm if it rises sharply.
  5. Score distribution: histogram of `p_raw` vs the same calendar weeks from past winters in `data/unlab/` (PSI or a two-sample KS). Alarm only on large shifts, because real ice changes move the distribution.
  6. HMM flip-flops: more than 2 state changes in 14 days means suspect inputs.
  7. Embedding-distance alarm: camera moved.
- **Alert channel:** a weekly Markdown summary written by the job is enough for an MVP. Sending email or Slack would be "sending messages on the owner's behalf" and needs his OK.
- **Season boundary:** v1 is validated Nov-Apr. Outside it the site should show "monitor paused (outside validated season)" or label scores as unvalidated.

### Gaps
- No ground truth arrives in real time. The USGS daily discharge "ice" qualifier (`unlab_frames.py usgs`, amendment-1 proxy) is delayed and provisional, so live accuracy can only be audited after the fact. How long the qualifier lags was not researched here.

## 6. Developer time, costed plan, and what waits on an owner decision

### Takeaway
A laptop-hosted MVP is about 2-3 working days for one developer and costs $0. Moving it to GitHub Actions (private repo) adds about 1 day and stays $0 within the free minutes. ONNX adds about 1 day and makes Vercel or Actions setup cheaper. Every step that publishes or deploys anything needs the owner's explicit OK:
- making a repo public;
- adding tokens or secrets;
- buying HF credits or a Vercel Pro/HF PRO plan;
- deploying site changes;
- any automation that redeploys on its own.

### Cited Findings
- Owner rules (`C:/Users/cslha/.claude/CLAUDE.md`):
  - "Draft, never post: anything public or hard to undo (social posts, deploys, emails, school submissions, payments) waits for my explicit OK each time."
  - School work: "coach me, don't write work I'll hand in".
- The site deploys from the laptop by CLI (README). Hobby allows 100 deployments a day. — [Vercel Hobby plan](https://vercel.com/docs/plans/hobby)
- Vercel Pro seats are "$20 per user / month". — [Vercel Hobby plan](https://vercel.com/docs/plans/hobby)
- HF Jobs need a positive credit balance; CPU Basic is $0.01/h. — [HF Jobs pricing](https://huggingface.co/docs/hub/jobs-pricing)
- Public-repo Actions minutes are free; private repos on GitHub Free get $12 of compute a month. — [GitHub Actions billing](https://docs.github.com/en/billing/concepts/product-billing/github-actions)

### Inferences (costed plan; all time figures are my estimates for one developer who knows the codebase)

**Recommended MVP architecture ("Option A, $0"):**
1. Run a scorer every 3 h, 07-19 local (about 5 runs a day; night runs are pointless). It runs either (A1) on the laptop via Task Scheduler with `WakeToRun` and "run if missed", or (A2) in GitHub Actions on the private repo with pip + torch-hub caches.
2. The scorer writes `live_scores.json` (latest per camera plus a 14-day daily HMM strip) and appends to `live_log.jsonl`.
3. Get the results to the site. Simplest options that avoid redeploying on every run:
   - (i) the Actions job commits `live_scores.json` to a small **public** "river-ice-live-data" repo, and the site fetches it from raw GitHub;
   - (ii) it uploads to **Vercel Blob** with a write token stored as a GitHub/laptop secret, and the site reads the public blob URL.
   - Each needs an owner decision. A fallback that needs neither: rebuild the site with fresh `live_scores.json` only when the owner deploys, like `live.json` today. That is not live.
4. Site: extend `api/live.js` (or a new `api/scores.js`) to merge scores onto the frames it already lists. Show "ICE / open / REVIEW", the calibrated P(ice), the scored-frame time, and a "model's validated scope" note. `feed.ts` already shows the per-camera history panel.

**Work breakdown (hours):**

| # | Piece | Hours | Feasible now? | Owner decision needed |
|---|---|---|---|---|
| 1 | `live_score.py`: reuse `pair_images.list_window` / S3 prefix listing, `crop_usgs`, `qc_images.measure/flag`, `embed(...,"v1")`, probe, `v1_uncertainty` (calibrate, answer_set, review). Writes JSON + JSONL. CLI over the 6 `feed_cameras.json` ids | 4-6 | Yes (laptop) | No (local only); school-work rule if graded |
| 2 | Sun-elevation gate (astral or a small NOAA formula) replacing fixed hours; fallback to next-newest frame | 2-3 | Yes | Installing `astral` is a package download, or write about 30 lines of solar math with no install |
| 3 | Incremental daily table + HMM (re-run forward-backward over season to date; show filtered "today") | 2-4 | Yes | No |
| 4 | Camera-move check (embedding cosine to rolling reference) + threshold calibration on `data/unlab/` embeddings | 4-7 | Yes | No |
| 5 | Monitoring: weekly drift summary (REVIEW share, set share, QC skips, staleness, PSI vs past winters) as Markdown | 3-5 | Yes | Alerts by email or Slack need OK |
| 6 | Laptop scheduling (Task Scheduler XML, venv path with apostrophe-safe quoting, log rotation) | 1-2 | Yes | No (local); keeping the laptop on is his choice |
| 7 | ONNX fp32 export at 224x448 + parity test on 200 dev crops; numpy preprocessing | 3-5 | Needs `onnx`, `onnxscript`, `onnxruntime` installed | Package install approval |
| 8 | GitHub Actions workflow (cron, pip and torch-hub cache, commit or upload results, concurrency guard, timeout 15 min) | 3-5 | Yes on private repo (about 250-1,000 of about 2,000 free min/month) | Pushing the workflow; adding secrets; ToS gray area |
| 9 | Site integration: `api/scores.js` or fetch, UI badge and scope note, fallback when stale | 4-8 | Code yes | **Deploy** needs explicit OK each time |
| 10 | Optional: Vercel Python function with ONNX instead of Actions, triggered externally, state in Blob | 6-10 | After #7 | Deploy, Blob token, possibly enabling large functions |
| 11 | Optional: HF Jobs scheduled run | 2-3 | After #1 | Buying credits (payment) |

- Core MVP (#1-6 + #9) is about 20-35 h. Adding Actions (#8) is about 3-5 h. ONNX (#7) is about 3-5 h.
- **Money:**
  - A1 laptop: $0.
  - A2 Actions private: $0 within allowance. Overage at $0.006/min would be about $1.50-6 a month if the allowance were ever exhausted (not expected).
  - A public data repo: $0.
  - Vercel Blob: Hobby includes Blob; I did not fetch its free storage and operation quotas (gap). A few KB JSON written 5 times a day is tiny.
  - HF Jobs: about $0.10-0.20 a month but needs credits.
  - Vercel Pro: $20 a month. Not needed.

**Decisions only the owner can make:**
1. Whether to publish anything new: a public repo with the model or code, or a public data repo with live scores.
2. Whether a scheduled job may update the live site without his per-run OK. As written, his rule makes each deploy need an OK, which an automated pipeline contradicts unless he sets a standing exception. The Blob or raw-GitHub fetch options avoid redeploys but still publish data automatically.
3. Storing tokens: a Vercel Blob token, or a GitHub token if the site reads a private repo.
4. Any payment (HF credits, plan upgrades).
5. Installing new packages (onnx, onnxruntime, astral) in the project venv.
6. Public wording of live calls: v1 is validated only for daylight, Nov-Apr, northern-US USGS cameras, full ice vs open water. The HMM "today" value is a filtered estimate, not the validated smoothed one.
7. Whether this counts as graded school work. If so, the coaching rule applies, and Connor writes the code while Claude reviews.

### Gaps
- Vercel Blob Hobby storage and operation quotas: not fetched; only API rate limits seen (1,200 simple ops/min on Hobby, [Vercel limits](https://vercel.com/docs/limits)).
- Real per-run Actions minutes: only estimated; measure on the first runs.
- ONNX CPU latency and parity: not measured (needs package install).
