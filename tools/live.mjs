// Lists the newest daylight frames for the feed cameras from the public USGS camera bucket.
// The bucket allows image loads from any page but not listings (no CORS), so the listing happens here:
// as a dev-server route (/api/live, see astro.config.mjs) and as a snapshot for the built site (npm run live).
// AI-assisted (Claude), 2026-11-29
import {readFile, writeFile} from 'node:fs/promises';
import {fileURLToPath} from 'node:url';

export const BUCKET = 'https://usgs-nims-images.s3.amazonaws.com/';
const here = new URL('.', import.meta.url);
const camerasFile = new URL('../src/data/feed_cameras.json', here);

const day = (d) => d.toISOString().slice(0, 10);

async function list(prefix) {
  const keys = [];
  let token = '';
  for (let page = 0; page < 6; page++) {
    const url = `${BUCKET}?list-type=2&prefix=${encodeURIComponent(prefix)}&max-keys=1000${token ? '&continuation-token=' + encodeURIComponent(token) : ''}`;
    const res = await fetch(url, {signal: AbortSignal.timeout(12000)});
    if (!res.ok) throw new Error(`USGS bucket answered ${res.status}`);
    const xml = await res.text();
    for (const m of xml.matchAll(/<Key>([^<]+)<\/Key>/g)) keys.push(m[1]);
    const next = xml.match(/<NextContinuationToken>([^<]+)</);
    if (!next) break;
    token = next[1];
  }
  return keys;
}

// Frame times are in the file name: <cam>___2026-11-28T17-45-02Z.jpg
const timeOf = (key) => {
  const m = key.match(/___(\d{4}-\d{2}-\d{2})T(\d{2})-(\d{2})-(\d{2})Z/);
  return m ? new Date(`${m[1]}T${m[2]}:${m[3]}:${m[4]}Z`) : null;
};

const localHour = (t, tz) => Number(new Intl.DateTimeFormat('en-US', {hour: 'numeric', hourCycle: 'h23', timeZone: tz}).format(t));

export async function latest(cam, tz = 'US/Central', {days = 3, max = 24} = {}) {
  const now = new Date();
  const frames = [];
  for (let i = days - 1; i >= 0; i--) {
    const d = new Date(now.getTime() - i * 864e5);
    for (const key of await list(`720/${cam}/${cam}___${day(d)}`)) {
      const t = timeOf(key);
      if (!t) continue;
      const h = localHour(t, tz.replace('US/', 'America/').replace('America/Central', 'America/Chicago').replace('America/Eastern', 'America/New_York').replace('America/Mountain', 'America/Denver').replace('America/Pacific', 'America/Los_Angeles').replace('America/Alaska', 'America/Anchorage'));
      if (h >= 8 && h <= 16) frames.push({key, t: t.toISOString(), url: BUCKET + key});
    }
  }
  return frames.slice(-max);
}

export async function snapshot() {
  const cams = JSON.parse(await readFile(camerasFile, 'utf8'));
  const out = {listed: new Date().toISOString(), cams: {}};
  for (const c of cams) {
    try { out.cams[c.id] = await latest(c.id, c.tz); }
    catch (e) { out.cams[c.id] = []; console.warn(c.id, e.message); }
    console.log(c.id, out.cams[c.id].length, 'frames');
  }
  return out;
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  const out = await snapshot();
  await writeFile(new URL('../src/data/live.json', here), JSON.stringify(out, null, 1));
  console.log('wrote src/data/live.json');
}
