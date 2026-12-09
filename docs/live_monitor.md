# Shadow-mode live monitor (laptop, not deployed)

<!-- AI-assisted (Claude), 2026-12-08, see ai_log.md. Plan: reports/Research and product readiness audit.md. -->

`src/live_monitor.py` scores the newest daylight frame of each camera with the frozen v1 and appends one line per
camera to `data/live/scores.jsonl` (git-ignored). It never deploys, publishes or touches the website, and it is not
scheduled: it runs only when started.

```
.venv\Scripts\python.exe src\live_monitor.py                      # the website's six feed cameras, now
.venv\Scripts\python.exe src\live_monitor.py --at 2026-12-08T18:00Z   # as of a past time (test / backfill)
.venv\Scripts\python.exe src\live_monitor.py --cameras WI_Wolf_River_at_New_London
```

**Each line records:** camera, frame key and time, frame age, sun elevation, QC flags, raw and calibrated P(ice),
call, 95% answer set, review flag, cosine to the camera's October anchor (camera-move signal, logged only), and
hashes of the model, uncertainty pack and code. **No call** is written, with the reason, when the month is outside
November–April, the sun is below 10°, the camera has no recent frame, or the frame fails the darkness / blank /
readability checks.

**First runs (2026-12-08):** at 03:00 local all six cameras gave "no call" (night; one also offline); as of 18:00 UTC
all six scored, two were sent to review.

**Not yet done (and why):**
- *Scheduling* (Windows Task Scheduler every 3 h, or a GitHub Actions job): changes system settings or needs a
  hosted job; waits for Connor's OK.
- *Showing calls on the website*: a deploy; each deploy needs Connor's OK, and public wording must state the
  validated scope (daylight, November–April, northern-US USGS cameras, provisional, for review only).
- *Thresholds for the camera-move alarm and weekly drift checks*: need a few weeks of logs first.
- *Scoring the season against USGS's later ice decisions*: needs the full 2026-27 season and USGS's approved records.
