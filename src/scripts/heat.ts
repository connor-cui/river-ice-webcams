// The ice map, drawn like a Snap Map heat layer: every camera paints a soft blob into an alpha buffer, the blobs
// pile up where cameras cluster, and the buffer is recoloured through a sequential ramp. More prominent = more ice.
// Months and the model/crew switch tween between states instead of cutting; the zoom glides.
// AI-assisted (Claude), 2026-11-29
import {geoAlbersUsa, geoPath} from 'd3-geo';
import {feature, mesh} from 'topojson-client';
import states from 'us-atlas/states-albers-10m.json';

type Month = {n: number; p: number; ice: number};
type Cam = {id: string; name: string; state: string; lng: number; lat: number; n: number; p: number; ice: number; right: number; months: Record<string, Month>};
type Data = {network: [number, number][]; cams: Cam[]; months: Record<string, {n: number; ice: number; p: number; pred: number}>; all: {n: number; ice: number; pred: number}};

const box = document.querySelector<HTMLElement>('[data-heat]');
const reduce = matchMedia('(prefers-reduced-motion: reduce)');
const root = document.documentElement;
const MONTHS = ['11', '12', '1', '2', '3', '4'];
const NAMES: Record<string, string> = {'11': 'November', '12': 'December', '1': 'January', '2': 'February', '3': 'March', '4': 'April', all: 'all winter'};

// One sequential ramp, ordered by brightness (no rainbow; readable in greyscale and with colour blindness).
// More ice is always the more prominent end: bright ice on the dark map, deep ice-blue on the light map.
// The rainbow ramp was replaced on 2026-12-10 (design critique item 6). The legend (.ramp in site.css) matches.
type Stops = [number, [number, number, number]][];
const DARK: Stops = [[0, [30, 58, 110]], [.35, [52, 120, 200]], [.7, [140, 205, 235]], [1, [240, 250, 255]]];
const LIGHT: Stops = [[0, [170, 215, 240]], [.35, [90, 160, 215]], [.7, [35, 95, 170]], [1, [12, 40, 95]]];
const lut = (stops: Stops) => {
  const out = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let k = 0; while (k < stops.length - 2 && t > stops[k + 1][0]) k++;
    const [t0, c0] = stops[k], [t1, c1] = stops[k + 1], f = Math.min(1, Math.max(0, (t - t0) / (t1 - t0)));
    for (let j = 0; j < 3; j++) out[i * 3 + j] = c0[j] + (c1[j] - c0[j]) * f;
  }
  return out;
};
const LUTS = {dark: lut(DARK), light: lut(LIGHT)};

const ease = (t: number) => 1 - Math.pow(1 - t, 3);

if (box) {
  const data = JSON.parse(box.dataset.heatSrc!) as Data;
  const cv = box.querySelector('canvas')!, ctx = cv.getContext('2d')!;
  const wrap = box.querySelector<HTMLElement>('.heat-canvas')!;
  const tip = box.querySelector<HTMLElement>('.heat-tip')!;
  const big = box.querySelector<HTMLElement>('[data-readout-big]')!, small = box.querySelector<HTMLElement>('[data-readout]')!;
  const playBtn = box.querySelector<HTMLButtonElement>('[data-heat-play]')!;
  const heat = document.createElement('canvas'), hctx = heat.getContext('2d', {willReadFrequently: true})!;

  // project once into the 975 x 610 frame us-atlas uses
  const proj = geoAlbersUsa().scale(1300).translate([487.5, 305]);
  const net = data.network.map((p) => proj(p)).filter(Boolean) as [number, number][];
  const cams = data.cams.map((c) => ({...c, xy: proj([c.lng, c.lat]) as [number, number] | null})).filter((c) => c.xy);
  const topo = states as any;
  const borders = new Path2D(geoPath()(mesh(topo, topo.objects.states, (a: any, b: any) => a !== b))!);
  const nation = new Path2D(geoPath()(feature(topo, topo.objects.nation) as any)!);

  // views: the cold-region cameras (with Alaska's inset), and the Upper Midwest where most photos are
  const bounds = (pts: [number, number][], pad: number) => {
    const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
    return [Math.min(...xs) - pad, Math.min(...ys) - pad, Math.max(...xs) + pad, Math.max(...ys) + pad];
  };
  const views: Record<string, number[]> = {
    // real extremes of the northern states: Cape Flattery, the Northwest Angle, Quoddy Head, and a southern edge
    all: bounds([[-124.7, 48.38], [-95.15, 49.38], [-66.95, 44.81], [-124.2, 40.4], [-75, 40.4], [-100, 40.3]].map((p) => proj(p as [number, number])!) as [number, number][], 18),
    mw: bounds([[-97.5, 48.6], [-82.6, 48.6], [-97.5, 42.2], [-82.6, 42.2]].map((p) => proj(p as [number, number])!) as [number, number][], 28),
  };

  const state = {month: '1', metric: 'p' as 'p' | 'ice', zoom: 'all'};
  const vals = new Float32Array(cams.length);   // what's drawn now
  const from = new Float32Array(cams.length), to = new Float32Array(cams.length);
  let view = views.all.slice(), viewFrom = view.slice(), viewTo = view.slice();
  let t0 = 0, dur = 0, raf = 0, hover = -1, W = 0, H = 0, dpr = 1, colors = {line: '', dot: '', text: ''};

  const target = (c: Cam) => {
    const m = state.month === 'all' ? c : c.months[state.month];
    return m ? (state.metric === 'p' ? m.p : m.ice) : 0;
  };

  function readColors() {
    const s = getComputedStyle(root);
    colors = {line: s.getPropertyValue('--rule-strong').trim(), dot: s.getPropertyValue('--muted').trim(), text: s.getPropertyValue('--primary').trim()};
  }

  function size() {
    dpr = Math.min(devicePixelRatio || 1, 2);
    W = wrap.clientWidth; H = wrap.clientHeight;   // the content box: the border isn't drawn on
    cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
    heat.width = Math.round(W / 2); heat.height = Math.round(H / 2);   // half resolution: the blobs are soft anyway
  }

  // fit a box of map units into the canvas, centred
  function fit(v: number[]) {
    const bw = v[2] - v[0], bh = v[3] - v[1];
    const k = Math.min(W / bw, H / bh);
    // spare height goes below the map (it fades out there), not above it
    return {k, x: (W - bw * k) / 2 - v[0] * k, y: Math.min(28, (H - bh * k) / 2) - v[1] * k};
  }

  function draw() {
    const T = fit(view);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    // the map: state lines and the coast, quiet
    ctx.save(); ctx.translate(T.x, T.y); ctx.scale(T.k, T.k);
    ctx.lineWidth = 1 / T.k; ctx.strokeStyle = colors.line;
    ctx.globalAlpha = .55; ctx.stroke(borders); ctx.globalAlpha = .9; ctx.stroke(nation);
    ctx.restore();
    // every camera in the network as a small dot
    ctx.fillStyle = colors.dot; ctx.globalAlpha = .55;
    const dot = Math.max(1, Math.min(2, T.k * 1.1));
    for (const [x, y] of net) { ctx.beginPath(); ctx.arc(T.x + x * T.k, T.y + y * T.k, dot, 0, 7); ctx.fill(); }
    ctx.globalAlpha = 1;

    // heat: blobs into the alpha buffer, then through the ramp
    const hw = heat.width, hh = heat.height, s = hw / W;
    hctx.setTransform(1, 0, 0, 1, 0, 0); hctx.clearRect(0, 0, hw, hh);
    const R = Math.max(8, Math.min(64, 26 * Math.pow(T.k, .75))) * s * (W < 600 ? .72 : 1);
    cams.forEach((c, i) => {
      const v = vals[i];
      if (v < .01) return;
      const x = (T.x + c.xy![0] * T.k) * s, y = (T.y + c.xy![1] * T.k) * s;
      const r = R * (.75 + .25 * Math.min(1, Math.sqrt(c.n / 12)));
      const g = hctx.createRadialGradient(x, y, 0, x, y, r);
      const a = Math.min(1, v * .44);
      g.addColorStop(0, `rgba(0,0,0,${a})`); g.addColorStop(.45, `rgba(0,0,0,${a * .55})`); g.addColorStop(1, 'rgba(0,0,0,0)');
      hctx.fillStyle = g; hctx.fillRect(x - r, y - r, r * 2, r * 2);
    });
    const img = hctx.getImageData(0, 0, hw, hh), px = img.data;
    const LUT = root.dataset.theme === 'light' ? LUTS.light : LUTS.dark;
    for (let i = 0; i < px.length; i += 4) {
      const a = px[i + 3];
      if (!a) continue;
      const j = Math.min(255, a * 1.05) | 0;
      px[i] = LUT[j * 3]; px[i + 1] = LUT[j * 3 + 1]; px[i + 2] = LUT[j * 3 + 2];
      px[i + 3] = Math.min(255, a * 2.1);
    }
    hctx.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.globalAlpha = root.dataset.theme === 'light' ? .92 : .88;
    ctx.drawImage(heat, 0, 0, W, H);
    ctx.globalAlpha = 1;

    if (hover >= 0) {
      const c = cams[hover];
      ctx.strokeStyle = colors.text; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(T.x + c.xy![0] * T.k, T.y + c.xy![1] * T.k, 7, 0, 7); ctx.stroke();
    }
  }

  function animate(ms: number) {
    from.set(vals); viewFrom = view.slice();
    cams.forEach((c, i) => (to[i] = target(c)));
    viewTo = views[state.zoom];
    dur = reduce.matches ? 0 : ms; t0 = performance.now();
    cancelAnimationFrame(raf);
    const step = (now: number) => {
      const k = dur ? ease(Math.min(1, (now - t0) / dur)) : 1;
      for (let i = 0; i < vals.length; i++) vals[i] = from[i] + (to[i] - from[i]) * k;
      view = viewFrom.map((v, j) => v + (viewTo[j] - v) * k);
      draw();
      if (k < 1) raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    readout();
  }

  function readout() {
    const m = state.month === 'all' ? data.all : data.months[state.month];
    const share = state.metric === 'p' ? m.pred : m.ice;
    big.textContent = `${Math.round(share * 100)}%`;
    small.textContent = `of ${m.n.toLocaleString('en-US')} photos in ${NAMES[state.month]} ${state.metric === 'p' ? 'the model called ice' : 'were labelled ice by crews'}`;
  }

  // controls
  const group = (sel: string, key: 'month' | 'metric' | 'zoom', ms: number) => {
    const btns = [...box.querySelectorAll<HTMLButtonElement>(sel)];
    const pick = (b: HTMLButtonElement, focus = false) => {
      btns.forEach((x) => { x.setAttribute('aria-checked', String(x === b)); x.tabIndex = x === b ? 0 : -1; });
      if (focus) b.focus();
      (state as any)[key] = b.dataset[key];
      animate(ms);
    };
    btns.forEach((b, i) => {
      b.tabIndex = b.getAttribute('aria-checked') === 'true' ? 0 : -1;
      b.addEventListener('click', () => { if (key === 'month') stopPlay(); pick(b); });
      b.addEventListener('keydown', (e) => {
        const d = e.key === 'ArrowRight' || e.key === 'ArrowDown' ? 1 : e.key === 'ArrowLeft' || e.key === 'ArrowUp' ? -1 : 0;
        if (!d) return;
        e.preventDefault(); if (key === 'month') stopPlay(); pick(btns[(i + d + btns.length) % btns.length], true);
      });
    });
    return pick;
  };
  const pickMonth = group('[data-month]', 'month', 900);
  group('[data-metric]', 'metric', 700);
  group('[data-zoom]', 'zoom', 1000);

  let playTimer = 0;
  function stopPlay() { clearTimeout(playTimer); playBtn.setAttribute('aria-pressed', 'false'); playBtn.querySelector('span')!.textContent = 'Play the winter'; }
  playBtn.addEventListener('click', () => {
    if (playBtn.getAttribute('aria-pressed') === 'true') { stopPlay(); return; }
    playBtn.setAttribute('aria-pressed', 'true'); playBtn.querySelector('span')!.textContent = 'Stop';
    let k = 0;
    const next = () => {
      pickMonth(box.querySelector<HTMLButtonElement>(`[data-month="${MONTHS[k]}"]`)!);
      k++;
      if (k < MONTHS.length) playTimer = window.setTimeout(next, 1500); else playTimer = window.setTimeout(stopPlay, 1200);
    };
    next();
  });

  // hover and tap: the nearest camera with photos in this month
  function nearest(ex: number, ey: number) {
    const T = fit(view), r = wrap.getBoundingClientRect(), x = ex - r.left, y = ey - r.top;
    let best = -1, bd = (W < 600 ? 26 : 20) ** 2;
    cams.forEach((c, i) => {
      if (state.month !== 'all' && !c.months[state.month]) return;
      const dx = T.x + c.xy![0] * T.k - x, dy = T.y + c.xy![1] * T.k - y, d = dx * dx + dy * dy;
      if (d < bd) { bd = d; best = i; }
    });
    return {best, x, y};
  }
  function showTip(ex: number, ey: number) {
    const {best, x, y} = nearest(ex, ey);
    if (best !== hover) { hover = best; draw(); }
    if (best < 0) { tip.classList.remove('on'); return; }
    const c = cams[best], m = state.month === 'all' ? c : c.months[state.month];
    tip.innerHTML = `<strong>${c.name}, ${c.state}</strong>${m.n} photo${m.n === 1 ? '' : 's'} in ${NAMES[state.month]}<br>Model ice score ${m.p.toFixed(2)}<br>Crews said ice in ${Math.round(m.ice * 100)}%`;
    const tw = tip.offsetWidth, th = tip.offsetHeight;
    tip.style.transform = `translate(${Math.min(W - tw - 8, Math.max(8, x + 14))}px, ${Math.max(8, y - th - 14)}px)`;
    tip.classList.add('on');
  }
  wrap.addEventListener('pointermove', (e) => { if (e.pointerType === 'mouse') showTip(e.clientX, e.clientY); });
  wrap.addEventListener('pointerleave', () => { tip.classList.remove('on'); if (hover >= 0) { hover = -1; draw(); } });
  wrap.addEventListener('click', (e) => showTip(e.clientX, e.clientY));

  // phones start zoomed in on the Upper Midwest, where most of the photos are
  if (matchMedia('(max-width: 599.98px)').matches) {
    state.zoom = 'mw'; view = views.mw.slice();
    box.querySelectorAll<HTMLButtonElement>('[data-zoom]').forEach((b) => { const on = b.dataset.zoom === 'mw'; b.setAttribute('aria-checked', String(on)); b.tabIndex = on ? 0 : -1; });
  }
  readColors(); size();
  addEventListener('resize', () => { size(); draw(); });
  addEventListener('themechange', () => { readColors(); draw(); });
  draw(); readout();
  // the first time the map scrolls into view, the heat blooms in
  const io = new IntersectionObserver(([e]) => { if (e.isIntersecting) { io.disconnect(); animate(1600); } }, {threshold: .35});
  io.observe(wrap);
}
