// The live feed: the newest daylight frames from a USGS river camera, played back like a time-lapse.
// On the dev/preview server it asks /api/live for a fresh listing; anywhere else it uses the snapshot taken at
// build time (npm run live). Frames load straight from the public USGS bucket.
// AI-assisted (Claude), 2026-11-29

type Frame = {url: string; t: string};
type Cam = {id: string; name: string; short: string; state: string; tz: string; history: {t: string; p: number; y: number}[]};

const el = document.querySelector<HTMLElement>('[data-feed]');
const reduce = matchMedia('(prefers-reduced-motion: reduce)');

if (el) {
  const snap = JSON.parse(el.dataset.snapshot!) as {listed: string; cams: Record<string, Frame[]>};
  const cams = JSON.parse(el.dataset.cams!) as Cam[];
  const tabs = [...el.querySelectorAll<HTMLButtonElement>('[data-cam]')];
  const tablist = el.querySelector<HTMLElement>('.feed-cams')!;
  const screen = el.querySelector<HTMLElement>('.screen')!;
  const frames = el.querySelector<HTMLElement>('.frames')!;
  const scrub = el.querySelector<HTMLInputElement>('[data-scrub]')!;
  const play = el.querySelector<HTMLButtonElement>('[data-play]')!;
  const timeEl = el.querySelector<HTMLElement>('[data-time]')!;
  const countEl = el.querySelector<HTMLElement>('[data-count-label]')!;
  const liveLabel = el.querySelector<HTMLElement>('[data-live-label]')!;
  const history = el.querySelector<HTMLElement>('[data-history]')!;
  const sideName = el.querySelector<HTMLElement>('[data-side-name]')!;
  const sideFoot = el.querySelector<HTMLElement>('[data-side-foot]')!;

  let cam = cams[0], list: Frame[] = snap.cams[cam.id] ?? [], i = Math.max(0, list.length - 1);
  let playing = !reduce.matches, timer = 0, visible = false, token = 0;
  const imgs = new Map<string, HTMLImageElement>();

  const zone = (tz: string) => ({'US/Central': 'America/Chicago', 'US/Eastern': 'America/New_York', 'US/Mountain': 'America/Denver', 'US/Pacific': 'America/Los_Angeles', 'US/Alaska': 'America/Anchorage'} as Record<string, string>)[tz] ?? tz;
  const when = (t: string) => new Intl.DateTimeFormat('en-US', {month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit', timeZone: zone(cam.tz), timeZoneName: 'short'}).format(new Date(t));
  const ago = (t: string) => {
    const h = (Date.now() - new Date(t).getTime()) / 36e5;
    return h < 1 ? 'Live · this hour' : h < 24 ? `Live · ${Math.round(h)} h ago` : `Snapshot · ${Math.round(h / 24)} d ago`;
  };

  function image(f: Frame) {
    let im = imgs.get(f.url);
    if (!im) {
      im = new Image(); im.decoding = 'async'; im.src = f.url; im.alt = '';
      imgs.set(f.url, im);
    }
    return im;
  }

  function show(k: number) {
    if (!list.length) return;
    i = (k + list.length) % list.length;
    const f = list[i], im = image(f);
    im.alt = `${cam.name}, ${when(f.t)}`;
    if (im.parentElement !== frames) frames.append(im);
    const swap = () => {
      if (list[i]?.url !== f.url || im.parentElement !== frames || !im.naturalWidth) return;
      frames.querySelectorAll('img.on').forEach((o) => o !== im && o.classList.remove('on'));
      im.classList.add('on');
    };
    if (im.complete) swap(); else im.onload = swap;
    image(list[(i + 1) % list.length]);   // load the next frame ahead
    scrub.value = String(i);
    scrub.style.setProperty('--k', `${list.length > 1 ? (i / (list.length - 1)) * 100 : 100}%`);
    timeEl.textContent = when(f.t);
    countEl.textContent = `${i + 1}/${list.length}`;
    const newest = list.at(-1)!.t;
    liveLabel.textContent = ago(newest);
    screen.classList.toggle('live', i === list.length - 1 && Date.now() - new Date(newest).getTime() < 6 * 36e5);
  }

  function tick() {
    clearTimeout(timer);
    if (!playing || !visible || list.length < 2) return;
    // hold a little longer on the newest frame, then loop
    timer = window.setTimeout(() => { show(i + 1); tick(); }, i === list.length - 1 ? 2200 : 650);
  }

  function setPlaying(on: boolean) {
    playing = on;
    play.classList.toggle('paused', !on);
    play.setAttribute('aria-label', on ? 'Pause' : 'Play');
    tick();
  }

  function drawHistory() {
    history.classList.add('out');
    history.innerHTML = cam.history.map((h, k) => `<i class="${h.y ? 'ice' : ''}" style="--p:${Math.max(.02, h.p)};--i:${k}" title="${h.t}: score ${h.p.toFixed(2)}, crew said ${h.y ? 'ice' : 'open'}"></i>`).join('');
    void history.offsetWidth;
    history.classList.remove('out');
    const right = cam.history.filter((h) => (h.p >= .5 ? 1 : 0) === h.y).length;
    sideName.textContent = `${cam.name}, ${cam.state}`;
    sideFoot.textContent = `${cam.history.length} labelled photos from ${cam.history[0].t.slice(0, 4)} to ${cam.history.at(-1)!.t.slice(0, 4)}. The model agreed with the crew on ${right} of them.`;
  }

  function markMoreTabs() {
    tablist.toggleAttribute('data-more', tablist.scrollWidth - tablist.clientWidth - tablist.scrollLeft > 2);
  }
  tablist.addEventListener('scroll', markMoreTabs, {passive: true});
  const tabSizes = new ResizeObserver(markMoreTabs);
  tabSizes.observe(tablist);
  tabs.forEach((tab) => tabSizes.observe(tab));

  function revealTab(tab: HTMLButtonElement) {
    const strip = tablist.getBoundingClientRect(), bounds = tab.getBoundingClientRect();
    const padding = tablist.hasAttribute('data-more') ? 32 : 4;
    if (bounds.left < strip.left + 4) tablist.scrollLeft += bounds.left - strip.left - 4;
    else if (bounds.right > strip.right - padding) tablist.scrollLeft += bounds.right - strip.right + padding;
  }

  function updateFrameControls() {
    scrub.max = String(Math.max(0, list.length - 1));
    scrub.disabled = play.disabled = list.length < 2;
    screen.classList.toggle('empty', !list.length);
    if (!list.length) {
      screen.classList.remove('live');
      timeEl.textContent = countEl.textContent = '';
    }
  }

  async function select(id: string, focus = false) {
    const next = cams.find((c) => c.id === id);
    if (!next) return;
    cam = next;
    const mine = ++token;
    tabs.forEach((t) => { const on = t.dataset.cam === id; t.setAttribute('aria-selected', String(on)); t.tabIndex = on ? 0 : -1; });
    const active = tabs.find((t) => t.dataset.cam === id)!;
    if (focus) active.focus({preventScroll: true});
    revealTab(active);
    frames.innerHTML = ''; imgs.clear();
    list = snap.cams[id] ?? [];
    updateFrameControls();
    drawHistory();
    show(list.length - 1);
    tick();
    // a fresher listing, where the server can give one
    try {
      const res = await fetch(`/api/live?cam=${encodeURIComponent(id)}`, {signal: AbortSignal.timeout(15000)});
      if (!res.ok || mine !== token) return;
      const fresh = (await res.json()).frames as Frame[];
      if (!fresh?.length || mine !== token) return;
      const atEnd = i === list.length - 1;
      list = fresh; snap.cams[id] = fresh;
      updateFrameControls();
      show(atEnd ? list.length - 1 : Math.min(i, list.length - 1));
      tick();
    } catch { /* keep the snapshot */ }
  }

  tabs.forEach((t, k) => {
    t.addEventListener('click', () => select(t.dataset.cam!));
    t.addEventListener('keydown', (e) => {
      const n = tabs.length, to = e.key === 'ArrowRight' ? (k + 1) % n : e.key === 'ArrowLeft' ? (k - 1 + n) % n : -1;
      if (to < 0) return;
      e.preventDefault(); select(tabs[to].dataset.cam!, true);
    });
  });
  play.addEventListener('click', () => setPlaying(!playing));
  scrub.addEventListener('input', () => { setPlaying(false); show(Number(scrub.value)); });

  // play only while the feed is on screen
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; tick(); }, {threshold: .25}).observe(screen);
  setPlaying(playing);
  select(cam.id);
}
