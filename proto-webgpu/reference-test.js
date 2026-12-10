// Standalone test page for reference.js (WebGPU path tracer only, orbit camera). Port of proto/reference-test.js.
// URL: ?scene=<key>&spp=<target samples, default 256>&depth=6&expo=1.2&light=0|1&t=<frozen time ms, default 0>
//      &jitter=0|1&scale=0.5 (internal resolution)&budget=8 (GPU ms/frame)
//      &view=o,tx,ty,tz,yaw,pitch,dist (same format as the main page's orbit view)
//      &loop=gpu (see below)  &maxSec=<stop tracing after this many seconds, default 45> (GPU etiquette for automated runs)
// Console: await R.stats([x0,y0,x1,y1]) -> stats of the accumulated HDR image (rows top-down); R.ref is the reference.
// window.refTest is set when tracing stops (target reached or maxSec): { scene, size, samples, seconds, gpuMs, stats }.
// Nothing renders while the tab is hidden, and tracing stops at the target sample count.
import { createGPU } from './gpu.js';
import { SCENES, DEFAULT_SCENE } from './scenes/index.js';
import { createSdf } from './sdf.js';
import { createReference } from './reference.js';

const q = new URLSearchParams(location.search);
const canvas = document.getElementById('c'), out = document.getElementById('o');
const num = (k, d) => q.has(k) ? +q.get(k) : d;
const key = q.get('scene') || DEFAULT_SCENE, scene = SCENES[key];
let gpu, ref;
try {
  canvas.width = canvas.clientWidth; canvas.height = canvas.clientHeight;
  gpu = await createGPU(canvas);
  const sdf = await createSdf(gpu, scene);
  ref = await createReference(gpu, { scene, sdf, maxSamples: num('spp', 256), maxDepth: num('depth', 6), scale: num('scale', 0.5),
    budgetMs: num('budget', 8), jitter: q.get('jitter') === '1' });
} catch (e) { out.textContent = 'ERROR: ' + e.message; window.refTest = { error: e.message }; throw e; }
const { device } = gpu;

// Orbit camera: same math as viewer.js camera().
const sub = (a, b) => a.map((v, i) => v - b[i]), add = (a, b, s = 1) => a.map((v, i) => v + b[i] * s);
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = a => { const l = Math.hypot(...a) || 1; return a.map(x => x / l); };
const dirOf = (yaw, pitch) => [Math.cos(pitch) * Math.sin(yaw), Math.sin(pitch), Math.cos(pitch) * Math.cos(yaw)];
const c0 = scene.camera;
let pose = { target: [...c0.target], yaw: c0.yaw ?? 0, pitch: c0.pitch ?? 0, dist: c0.dist ?? 2 };
if (c0.eye) { const d = sub(c0.eye, c0.target); pose.dist = Math.hypot(...d); pose.yaw = Math.atan2(d[0], d[2]); pose.pitch = Math.asin(d[1] / pose.dist); }
if (q.has('view')) { const a = q.get('view').split(','); if (a[0] === 'o') { const v = a.slice(1).map(Number); pose = { target: v.slice(0, 3), yaw: v[3], pitch: v[4], dist: v[5] }; } }
function camera() {
  const eye = add(pose.target, dirOf(pose.yaw, pose.pitch), pose.dist), f = dirOf(pose.yaw, pose.pitch).map(x => -x);
  const r = norm(cross(f, [0, 1, 0])), u = cross(r, f);
  return { eye, r, u, f, th: Math.tan(35 * Math.PI / 180), VP: null };
}
let drag = null;
canvas.addEventListener('pointerdown', e => { drag = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); });
canvas.addEventListener('pointermove', e => {
  if (!drag) return;
  pose.yaw -= (e.clientX - drag[0]) * 0.005; pose.pitch = Math.max(-1.5, Math.min(1.5, pose.pitch + (e.clientY - drag[1]) * 0.005));
  drag = [e.clientX, e.clientY]; startT = performance.now(); stopped = false;
});
canvas.addEventListener('pointerup', () => { drag = null; });
canvas.addEventListener('wheel', e => { e.preventDefault(); pose.dist = Math.max(0.2, pose.dist * Math.exp(e.deltaY * 0.001)); startT = performance.now(); stopped = false; }, { passive: false });

const state = { time: +(q.get('t') || 0), lightOn: q.get('light') !== '0', bounce: true, expo: +(q.get('expo') || 1.2), perf: null };
const maxSec = num('maxSec', 45);
let t0 = performance.now(), s0 = 0, rate = 0, startT = performance.now(), stopped = false;
// With &loop=gpu the image goes to an offscreen texture (presenting to a canvas that isn't on screen can stall the
// queue); R.present() draws one frame to the canvas.
const offscreen = q.get('loop') === 'gpu';
let off = null;
function offTex(W, H) {
  if (!off || off.width !== W || off.height !== H) { off?.destroy(); off = device.createTexture({ size: [W, H], format: gpu.format, usage: GPUTextureUsage.RENDER_ATTACHMENT }); }
  return off;
}
function present() {
  const enc = device.createCommandEncoder();
  ref.show(enc, gpu.ctx.getCurrentTexture(), state);
  device.queue.submit([enc.finish()]);
}
function frame() {
  const W = canvas.clientWidth, H = canvas.clientHeight;
  if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
  const before = ref.samples;
  const enc = device.createCommandEncoder({ label: 'frame' });
  const tex = offscreen ? offTex(W, H) : gpu.ctx.getCurrentTexture();
  // Past maxSec: show only (refSamples = current count stops tracing without resetting).
  const st = stopped ? { ...state, refSamples: ref.samples } : state;
  ref.render(enc, tex, st, camera());
  device.queue.submit([enc.finish()]);
  if (ref.samples < before) { t0 = performance.now(); s0 = ref.samples; startT = t0; }
  const secs = (performance.now() - startT) / 1000;
  if (!stopped && (ref.done || secs > maxSec)) { stopped = true; finish(secs); }
}
async function finish(secs) {
  await device.queue.onSubmittedWorkDone();
  const [w, h] = ref.size;
  window.refTest = { scene: key, size: [w, h], samples: ref.samples, seconds: +secs.toFixed(2), gpuMs: +ref.gpuMs.toFixed(2),
    pathsPerFrame: ref.pathsPerFrame, rate: +rate.toFixed(2), errors: gpu.errors.slice(0, 5), stats: await stats() };
  console.log('refTest', JSON.stringify(window.refTest));
}
function hud() {
  const now = performance.now();
  if (now - t0 > 1000) { if (!ref.done && !stopped) rate = (ref.samples - s0) / ((now - t0) / 1000); t0 = now; s0 = ref.samples; }
  const [w, h] = ref.size;
  out.textContent = `${scene.name} (${key})  trace ${w}x${h}  [WebGPU ${gpu.adapterName}]\nsamples/px ${ref.samples} / ${ref.options.maxSamples}${ref.done ? ' (done)' : stopped ? ' (stopped: maxSec)' : ''}   ${rate.toFixed(1)} spp/s   ${(rate * w * h / 1e6).toFixed(2)} Mpaths/s\ndepth ${ref.options.maxDepth}  GPU ${ref.gpuMs.toFixed(1)} ms/frame  ~${(ref.pathsPerFrame / 1e3).toFixed(0)}k paths/frame` +
    (gpu.errors.length ? `\nERROR: ${gpu.errors[0]}` : '');
}
// &loop=gpu: drive frames from GPU completion instead of rAF (rAF is throttled when the page isn't on screen, e.g. in a
// hidden browser pane during automated runs); at most one frame in flight.
if (q.get('loop') === 'gpu') {
  (async () => { for (;;) { frame(); hud(); await device.queue.onSubmittedWorkDone(); await new Promise(r => setTimeout(r, 0)); } })();
} else {
  const loop = () => { requestAnimationFrame(loop); frame(); hud(); };
  requestAnimationFrame(loop);
}

// Stats of the accumulated linear HDR image. Optional rect [x0,y0,x1,y1] in pixels (rows top-down).
async function stats(rect) {
  const d = await ref.readHdr(), [W, H] = ref.size, [x0, y0, x1, y1] = rect || [0, 0, W, H];
  let n = 0, s = [0, 0, 0], s2 = 0, mn = Infinity, mx = -Infinity, hist = {}, minSpp = Infinity, maxSpp = 0;
  for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
    const i = (y * W + x) * 4, l = (d[i] + d[i + 1] + d[i + 2]) / 3;
    s[0] += d[i]; s[1] += d[i + 1]; s[2] += d[i + 2]; s2 += l * l; n++;
    mn = Math.min(mn, l); mx = Math.max(mx, l); minSpp = Math.min(minSpp, d[i + 3]); maxSpp = Math.max(maxSpp, d[i + 3]);
    const b = (Math.round(l * 20) / 20).toFixed(2); hist[b] = (hist[b] || 0) + 1;
  }
  const m = s.map(v => v / n), ml = (m[0] + m[1] + m[2]) / 3;
  return { samples: ref.samples, pixels: n, spp: [minSpp, maxSpp], mean: m.map(v => +v.toFixed(4)), meanLum: +ml.toFixed(4),
    std: +Math.sqrt(Math.max(0, s2 / n - ml * ml)).toFixed(4), min: +mn.toFixed(4), max: +mx.toFixed(4), hist };
}
window.R = { ref, state, stats, pose, gpu, present };
