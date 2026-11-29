// Vercel function: the newest daylight frames for one feed camera, listed from the public USGS bucket.
// Same job as the dev-server route in astro.config.mjs. Cached at the edge for 10 minutes.
// AI-assisted (Claude), 2026-11-29
import {latest} from '../tools/live.mjs';
import cams from '../src/data/feed_cameras.json' with {type: 'json'};

export default async function handler(req, res) {
  const cam = new URL(req.url, 'http://x').searchParams.get('cam') ?? '';
  const c = cams.find((x) => x.id === cam);
  if (!c) return res.status(404).json({error: 'unknown camera'});
  try {
    const frames = await latest(c.id, c.tz);
    res.setHeader('cache-control', 'public, s-maxage=600, stale-while-revalidate=1800');
    res.status(200).json({listed: new Date().toISOString(), frames});
  } catch (e) {
    res.status(502).json({error: String(e?.message ?? e)});
  }
}
