// Standalone test page for reference.js (path tracer only, orbit camera).
// URL: ?scene=<key>&spp=<target samples, default 256>&depth=6&expo=1.2&light=0|1&t=<frozen time ms, default 0>
//      &jitter=0|1&scale=0.5 (internal resolution)&budget=8 (GPU ms/frame)
//      &view=o,tx,ty,tz,yaw,pitch,dist (same format as the main page's orbit view)
// Console: R.stats([x0,y0,x1,y1]) -> stats of the accumulated HDR image; R.ref is the reference object.
// Nothing renders while the tab is hidden, and tracing stops at the target sample count.
import { createGL } from './gl.js';
import { SCENES, DEFAULT_SCENE } from './scenes/index.js';
import { createSdf } from './sdf.js';
import { createReference } from './reference.js';

const q = new URLSearchParams(location.search);
const canvas = document.getElementById('c'), out = document.getElementById('o');
const gl = createGL(canvas);
const key = q.get('scene') || DEFAULT_SCENE, scene = SCENES[key];
const sdf = await createSdf(gl, scene);
const num = (k, d) => q.has(k) ? +q.get(k) : d;
const ref = createReference(gl, { scene, sdf, maxSamples: num('spp', 256), maxDepth: num('depth', 6), scale: num('scale', 0.5),
  budgetMs: num('budget', 8), jitter: q.get('jitter') === '1' });

// Orbit camera: same math as viewer.js camera().
const sub = (a, b) => a.map((v, i) => v - b[i]), add = (a, b, s = 1) => a.map((v, i) => v + b[i] * s);
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = a => { const l = Math.hypot(...a) || 1; return a.map(x => x / l); };
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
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
  drag = [e.clientX, e.clientY];
});
canvas.addEventListener('pointerup', () => { drag = null; });
canvas.addEventListener('wheel', e => { e.preventDefault(); pose.dist = Math.max(0.2, pose.dist * Math.exp(e.deltaY * 0.001)); }, { passive: false });

const state = { time: +(q.get('t') || 0), lightOn: q.get('light') !== '0', bounce: true, expo: +(q.get('expo') || 1.2), perf: null };
let t0 = performance.now(), s0 = 0, rate = 0;
function frame() {
  const W = canvas.clientWidth, H = canvas.clientHeight;
  if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
  const before = ref.samples;
  ref.render(state, camera(), null);
  if (ref.samples < before) { t0 = performance.now(); s0 = ref.samples; }
}
function hud() {
  const now = performance.now();
  if (now - t0 > 1000) { if (!ref.done) rate = (ref.samples - s0) / ((now - t0) / 1000); t0 = now; s0 = ref.samples; }
  const [w, h] = ref.size;
  out.textContent = `${scene.name} (${key})  trace ${w}x${h}\nsamples/px ${ref.samples} / ${ref.options.maxSamples}${ref.done ? ' (done)' : ''}   ${rate.toFixed(1)} spp/s   ${(rate * w * h / 1e6).toFixed(2)} Mpaths/s\ndepth ${ref.options.maxDepth}  GPU ${ref.gpuMs.toFixed(1)} ms/frame  ~${(ref.pathsPerFrame / 1e3).toFixed(0)}k paths/frame`;
}
function loop() { requestAnimationFrame(loop); frame(); hud(); }
requestAnimationFrame(loop);

// Stats of the accumulated linear HDR image. Optional rect [x0,y0,x1,y1] in pixels (bottom-up rows).
function stats(rect) {
  const d = ref.readHdr(), [W, H] = ref.size, [x0, y0, x1, y1] = rect || [0, 0, W, H];
  let n = 0, s = [0, 0, 0], s2 = 0, mn = Infinity, mx = -Infinity, hist = {};
  for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
    const i = (y * W + x) * 4, l = (d[i] + d[i + 1] + d[i + 2]) / 3;
    s[0] += d[i]; s[1] += d[i + 1]; s[2] += d[i + 2]; s2 += l * l; n++;
    mn = Math.min(mn, l); mx = Math.max(mx, l);
    const b = (Math.round(l * 20) / 20).toFixed(2); hist[b] = (hist[b] || 0) + 1;
  }
  const m = s.map(v => v / n), ml = (m[0] + m[1] + m[2]) / 3;
  return { samples: ref.samples, pixels: n, mean: m.map(v => +v.toFixed(4)), meanLum: +ml.toFixed(4), std: +Math.sqrt(s2 / n - ml * ml).toFixed(4),
    min: +mn.toFixed(4), max: +mx.toFixed(4), hist };
}
window.R = { ref, state, stats, pose, gl };
