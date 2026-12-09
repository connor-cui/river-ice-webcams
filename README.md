status: active

# River Ice website

A one-page site for the River Ice project (`D:\Connor's_Drive\ml-final project`), built in the style of
connor-cui.vercel.app: same dark page, floating pill bar, phone menu, tiles and scroll reveals, plus a light mode.
The story section's slow fade-and-rise follows teddytennant.com.

Live at https://river-ice-site.vercel.app (Vercel project `river-ice-site` in the Hobby team `connors-vercel`;
separate from `connor-cui`). Redeploy from this folder: `npx.cmd vercel deploy --prod --scope connors-vercel`.
On Vercel, `api/live.js` lists the newest camera frames (cached 10 minutes).

## Run it (PowerShell)

```powershell
Set-Location -LiteralPath "D:\os\30-code\river-ice-site"
npm.cmd install
npm.cmd run dev -- --port 4330
```

Open http://localhost:4330. The dev server has `/api/live`, which lists each feed camera's newest daylight frames
from the public USGS bucket (the bucket blocks listings from browsers, so the server does it).

## What's on the page

- **Hero and story**: three generated river illustrations share the same viewpoint. Scrolling through the four
  problem chapters dissolves from open water to shore ice to a frozen channel, reveals a real USGS camera frame, and fades out the
  river (`src/scripts/journey.ts`). Reduced motion or `?still` uses a static background and stacked chapters.
- **Live**: six USGS cameras' newest frames as a time-lapse, beside the model's scores on that river's labelled
  photos (`src/scripts/feed.ts`). The model runs in Python, so live frames aren't scored.
- **Ice map**: a Snap Map-style heat layer over the US (`src/scripts/heat.ts`), by month, model vs crew labels,
  whole map or Upper Midwest.
- **Results, How it works, Limits**: numbers from `ml-final project/docs/results_summary.md`.

## Data

`src/data/heat.json` and `feed_cameras.json` come from the project's results (read only):

```powershell
& "D:\Connor's_Drive\ml-final project\.venv\Scripts\python.exe" tools\build_data.py
```

`src/data/live.json` is the fallback frame list for a built site: `npm.cmd run live`.

## Checking layouts

`node tools/shots.mjs http://127.0.0.1:4330/ shots` saves phone, tablet and desktop screenshots in both themes
(uses installed Edge).
