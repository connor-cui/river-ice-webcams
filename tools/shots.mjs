// Screenshots for checking the layout: node tools/shots.mjs [url] [outdir]
// Uses the installed Edge, so no browser download is needed.
import {chromium} from 'playwright';
const url = process.argv[2] ?? 'http://127.0.0.1:4330/';
const out = process.argv[3] ?? 'shots';
const only = process.argv[4];
const sizes = [['desktop', 1440, 900], ['phone', 390, 844], ['tablet', 820, 1180]];
const browser = await chromium.launch({channel: 'msedge'});
for (const theme of ['dark', 'light']) for (const [name, w, h] of sizes) {
  if (only && !only.split(',').includes(`${name}-${theme}`)) continue;
  const page = await browser.newPage({viewport: {width: w, height: h}, colorScheme: theme, deviceScaleFactor: 1, isMobile: name === 'phone', hasTouch: name !== 'desktop'});
  const errs = [];
  page.on('console', (m) => (m.type() === 'error' || m.type() === 'warning') && errs.push(m.text()));
  page.on('pageerror', (e) => errs.push(e.message));
  await page.goto(url, {waitUntil: 'networkidle'});
  await page.waitForTimeout(2500);
  const H = await page.evaluate(() => document.documentElement.scrollHeight);
  const stops = [0, .5, 1.3, 2.3, 3.4, 4.6];
  for (const [k, s] of stops.entries()) {
    await page.evaluate((y) => scrollTo(0, y), s * h);
    await page.waitForTimeout(900);
    await page.screenshot({path: `${out}/${name}-${theme}-story${k}.png`});
  }
  for (const id of ['intro', 'live', 'map', 'results', 'how', 'limits']) {
    await page.evaluate((id) => { const el = document.getElementById(id); scrollTo(0, el.getBoundingClientRect().top + scrollY - 80); }, id);
    await page.waitForTimeout(id === 'map' ? 2200 : 1100);
    await page.screenshot({path: `${out}/${name}-${theme}-${id}.png`});
  }
  console.log(name, theme, 'height', H, errs.length ? 'ERRORS: ' + errs.join(' | ') : 'no errors');
  await page.close();
}
await browser.close();
