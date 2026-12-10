// The hero's background: a river drawn in points of light, seen from a bridge. Built on the same WebGL setup as
// the sphere on Connor's site (src/scripts/field.ts there): one draw call, idle-time setup, stops when off screen.
// As the story scrolls, ice grows in from both banks and the current slows, the surface breaks into plates, and at
// the end every point lets go and drifts off, so nothing is left behind the rest of the page.
// Dark theme: additive light. Light theme: ink on paper. Reduced motion or ?still: one quiet half-frozen frame.
// AI-assisted (Claude), 2026-11-29
import {story} from './journey';

const canvas = document.querySelector<HTMLCanvasElement>('canvas.field');
const root = document.documentElement;
const still = matchMedia('(prefers-reduced-motion: reduce)').matches || root.classList.contains('still');

function rand(seed: number) { return () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; }; }

// aP: (across the channel -1..1 for water, or |across| > 1 for the banks; distance along the river; kind)
function river(n: number) {
  const r = rand(7), pos = new Float32Array(n * 3), rnd = new Float32Array(n * 4);
  for (let i = 0; i < n; i++) {
    const bank = r() < .26;
    const u = bank ? (r() < .5 ? -1 : 1) * (1 + Math.pow(r(), 1.8) * 2.6) : r() * 2 - 1;
    pos[i * 3] = u; pos[i * 3 + 1] = r() * 12; pos[i * 3 + 2] = bank ? 1 : 0;
  }
  for (let i = 0; i < n * 4; i++) rnd[i] = r();
  return {pos, rnd};
}

const VS = `
attribute vec3 aP; attribute vec4 aR;
uniform float uTime, uFlow, uFreeze, uAway, uAspect, uDpr, uSize, uYaw, uLift, uInk, uShift;
varying float vA; varying vec3 vC; varying float vInk;
float hash(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
void main() {
  float bank = aP.z, u = aP.x;
  // water drifts toward the bridge; the shared offset slows as the river freezes
  float z = -9.0 + mod(aP.y + (1.0 - bank) * uFlow, 12.0);
  float cx = .95 * sin(.3 * (z - 2.4)) + .2 * sin(.85 * (z - 2.4));
  float hw = .95 + .16 * sin(z * .5 + .3);
  vec3 p = vec3(cx + u * hw, 0., z);

  // ice: grows from the banks in, as a ragged front
  float edge = abs(u);
  float front = 1.0 - uFreeze * 1.08 + (hash(floor(vec2(u * 6., z * 3.))) - .5) * .16;
  float ice = bank > .5 ? 0. : smoothstep(front, front + .04, edge);
  // open water ripples; ice breaks into plates with thin cracks between them
  float wave = sin(p.x * 3.7 + uTime * 1.1 + z * 1.9) * .5 + sin(z * 5.3 - uTime * 1.7 + p.x) * .5;
  p.y += (1. - ice) * (1. - bank) * wave * .045;
  // floes: the nearest of a set of jittered seeds (a Voronoi cell); each point pulls toward its floe's centre
  vec2 sc = vec2(2.1, 1.3), g = vec2(p.x, z) * sc, ip = floor(g), fp = fract(g), best = vec2(0.), cell = vec2(0.);
  float bd = 9.;
  for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
    vec2 nb = vec2(float(i), float(j));
    vec2 o = vec2(hash(ip + nb), hash(ip + nb + 17.3)) * .8 + .1;
    vec2 d = nb + o - fp;
    float dd = dot(d, d);
    if (dd < bd) { bd = dd; best = (ip + nb + o) / sc; cell = ip + nb; }
  }
  p.xz = mix(p.xz, best + (p.xz - best) * .82, ice);
  p.y += ice * (hash(cell) - .5) * .025;
  // banks: snowy ground that rises a little away from the water
  p.y += bank * (edge - 1.) * .09 * (.6 + aR.y);

  // letting go at the end of the story
  float go = smoothstep(0., 1., clamp((uAway - aR.x * .4) / .6, 0., 1.));
  vec3 q = p * 1.4 + vec3(uTime * .1 + aR.w * 6.283);
  p += vec3(sin(q.y) + cos(q.z * 1.3), sin(q.z) + cos(q.x * 1.3) + 1.2, sin(q.x) + cos(q.y * 1.3)) * go * .9;

  // a camera on a bridge, looking down the river and leaning a little toward the pointer
  vec3 cam = vec3(0., 1.3 + uLift, 3.1);
  float ph = .36, cy = cos(uYaw), sy = sin(uYaw);
  vec3 v = p - cam;
  v = vec3(cy * v.x + sy * v.z, v.y, -sy * v.x + cy * v.z);
  float X = v.x, Y = v.y * cos(ph) - v.z * sin(ph), D = -v.y * sin(ph) - v.z * cos(ph);
  gl_Position = vec4(X * 1.75 / uAspect + uShift * max(D, .01), Y * 1.75 - .18, 0., max(D, .01));
  gl_PointSize = uSize * uDpr * (.5 + aR.y) * (2.6 / max(D, .3));
  float far = smoothstep(17., 6.5, D) * step(.2, D);
  float glint = step(.965, aR.z) * (1. - ice) * (.5 + .5 * wave);
  vA = far * (.3 + .7 * aR.y) * (1. - go) * (1. - go) * mix(1., .45, bank);
  vec3 water = mix(vec3(.16, .27, .58), vec3(.42, .64, .86), aR.z) + glint * .6;
  vec3 frozen = mix(vec3(.66, .8, .9), vec3(.95, .98, 1.), aR.z);
  vec3 snow = vec3(.55, .6, .66);
  vC = mix(mix(water, frozen, ice), snow, bank);
  // light theme: the same scene in ink
  vec3 inkW = mix(vec3(.08, .2, .42), vec3(.18, .4, .62), aR.z), inkI = mix(vec3(.36, .5, .6), vec3(.55, .66, .74), aR.z);
  vC = mix(vC, mix(mix(inkW, inkI, ice), vec3(.5, .55, .6), bank), uInk);
  vA *= mix(1., .9 + .4 * ice, uInk);
  vInk = uInk;
}`;
const FS = `
precision mediump float; varying float vA; varying vec3 vC; varying float vInk;
void main() {
  float d = length(gl_PointCoord - .5); float a = smoothstep(.5, .0, d);
  if (vInk > .5) gl_FragColor = vec4(vC, a * vA * .5);
  else gl_FragColor = vec4(vC * a * a * vA * 1.25, 1.);
}`;

const idle = () => new Promise<void>((done) => ('requestIdleCallback' in window ? requestIdleCallback(() => done(), {timeout: 800}) : setTimeout(done, 30)));

async function start(cv: HTMLCanvasElement) {
  if (document.readyState !== 'complete') await new Promise((done) => addEventListener('load', done, {once: true}));
  await idle();
  const gl = cv.getContext('webgl', {alpha: false, antialias: false, depth: false, powerPreference: 'low-power', premultipliedAlpha: false});
  if (!gl) return;
  const narrow = matchMedia('(max-width: 767px)');
  const n = narrow.matches || still ? 16000 : 42000;
  const {pos, rnd} = river(n);
  await idle();

  const sh = (type: number, src: string) => { const s = gl.createShader(type)!; gl.shaderSource(s, src); gl.compileShader(s); return s; };
  const prog = gl.createProgram()!;
  gl.attachShader(prog, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, FS)); gl.linkProgram(prog);
  const par = gl.getExtension('KHR_parallel_shader_compile');
  do { await idle(); } while (par && !gl.getProgramParameter(prog, par.COMPLETION_STATUS_KHR));
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) { console.warn(gl.getProgramInfoLog(prog)); return; }
  gl.useProgram(prog);
  const attr = (name: string, data: Float32Array, size: number) => { const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW); const l = gl.getAttribLocation(prog, name); gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, size, gl.FLOAT, false, 0, 0); };
  attr('aP', pos, 3); attr('aR', rnd, 4);
  const U = (name: string) => gl.getUniformLocation(prog, name);
  const u = {time: U('uTime'), flow: U('uFlow'), freeze: U('uFreeze'), away: U('uAway'), aspect: U('uAspect'), dpr: U('uDpr'), size: U('uSize'), yaw: U('uYaw'), lift: U('uLift'), ink: U('uInk'), shift: U('uShift')};
  gl.enable(gl.BLEND);

  let ink = 0;
  const theme = () => {
    ink = root.dataset.theme === 'light' ? 1 : 0;
    if (ink) { gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); gl.clearColor(243 / 255, 245 / 255, 246 / 255, 1); }
    else { gl.blendFunc(gl.ONE, gl.ONE); gl.clearColor(10 / 255, 10 / 255, 10 / 255, 1); }
  };
  theme();

  let dpr = 1;
  function resize() {
    dpr = Math.min(devicePixelRatio || 1, 1.5);
    cv.width = Math.round(innerWidth * dpr); cv.height = Math.round(innerHeight * dpr);
    gl!.viewport(0, 0, cv.width, cv.height);
  }
  const cur = {freeze: story.freeze, away: story.away, mx: 0, lift: 0, shift: story.shift};
  let mx = 0, flow = 0;
  addEventListener('pointermove', (e) => { mx = e.clientX / innerWidth - .5; }, {passive: true});

  function draw(now: number) {
    gl!.clear(gl!.COLOR_BUFFER_BIT);
    gl!.uniform1f(u.time, now / 1000);
    gl!.uniform1f(u.flow, flow);
    gl!.uniform1f(u.freeze, cur.freeze);
    gl!.uniform1f(u.away, cur.away);
    gl!.uniform1f(u.aspect, cv.width / cv.height);
    gl!.uniform1f(u.dpr, dpr);
    gl!.uniform1f(u.size, narrow.matches ? 2.8 : 3.3);
    gl!.uniform1f(u.yaw, cur.mx * .12);
    gl!.uniform1f(u.lift, cur.lift);
    gl!.uniform1f(u.ink, ink);
    gl!.uniform1f(u.shift, cur.shift);
    gl!.drawArrays(gl!.POINTS, 0, n);
  }

  resize();
  cv.classList.add('on');
  if (still) {
    const once = () => { resize(); draw(4000); };
    addEventListener('resize', once); addEventListener('themechange', () => { theme(); draw(4000); });
    draw(4000); return;
  }

  let last = performance.now(), frame = 0, running = false;
  const done = () => story.away >= .999;
  function loop(now: number) {
    const dt = Math.min(.1, (now - last) / 1000); last = now;
    const k = 1 - Math.exp(-dt * 4);
    cur.freeze += (story.freeze - cur.freeze) * k;
    cur.away += (story.away - cur.away) * k;
    cur.mx += (mx - cur.mx) * k * .5;
    cur.lift += (story.hero * .25 - cur.lift) * k;
    cur.shift += (story.shift - cur.shift) * k;
    flow += dt * .42 * Math.pow(1 - cur.freeze, 1.5);
    draw(now);
    if (cur.away > .995 && done()) { running = false; gl!.clear(gl!.COLOR_BUFFER_BIT); return; }
    frame = requestAnimationFrame(loop);
  }
  // Check on the next frame, after journey.ts has updated the story from this scroll (its listener runs first and
  // also defers to a frame). Checking straight away read the old story, so a jump back up after the river had let
  // go left it asleep, and the canvas stayed blank.
  const wake = () => requestAnimationFrame(() => {
    if (!running && !document.hidden && !done()) { running = true; last = performance.now(); frame = requestAnimationFrame(loop); }
  });
  addEventListener('resize', resize);
  addEventListener('scroll', wake, {passive: true});
  // Theme switch: redraw the current scene in the new colours (it used to only clear, which left a blank field
  // until the next scroll), then wake the loop if the story is still under way.
  addEventListener('themechange', () => { theme(); if (!running) { if (done()) gl.clear(gl.COLOR_BUFFER_BIT); else draw(performance.now()); } wake(); });
  document.addEventListener('visibilitychange', () => { cancelAnimationFrame(frame); running = false; wake(); });
  wake();
}

if (canvas) start(canvas);
