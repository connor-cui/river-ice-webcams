import {defineConfig} from 'astro/config';
import {readFile} from 'node:fs/promises';

// /api/live: the newest daylight frames for one feed camera, listed from the public USGS bucket on request.
// Only the dev and preview servers have it; the built site falls back to src/data/live.json (npm run live).
const cache = new Map();
function liveRoute() {
  const handler = async (req, res, next) => {
    if (!req.url?.startsWith('/api/live')) return next();
    const cam = new URL(req.url, 'http://x').searchParams.get('cam') ?? '';
    const cams = JSON.parse(await readFile(new URL('./src/data/feed_cameras.json', import.meta.url), 'utf8'));
    const c = cams.find((x) => x.id === cam);
    res.setHeader('content-type', 'application/json');
    if (!c) { res.statusCode = 404; return res.end('{"error":"unknown camera"}'); }
    const hit = cache.get(cam);
    if (hit && Date.now() - hit.at < 10 * 60e3) return res.end(hit.body);
    try {
      const {latest} = await import('./tools/live.mjs');
      const body = JSON.stringify({listed: new Date().toISOString(), frames: await latest(c.id, c.tz)});
      cache.set(cam, {at: Date.now(), body});
      res.end(body);
    } catch (e) {
      res.statusCode = 502; res.end(JSON.stringify({error: String(e.message ?? e)}));
    }
  };
  return {
    name: 'live-frames',
    configureServer(server) { server.middlewares.use(handler); },
    configurePreviewServer(server) { server.middlewares.use(handler); },
  };
}

export default defineConfig({
  site: 'http://localhost:4321',
  devToolbar: {enabled: false},
  vite: {plugins: [liveRoute()]},
});
