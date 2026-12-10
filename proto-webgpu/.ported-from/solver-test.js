// Solver-owned test harness: ?scene=&interp=&temporal=&t=<fixed ms>&light=0|1&bounce=0|1&debug=&timing=1
// Exposes window.T = { state, timings(), gl } for console-driven tests.
import { createGL } from './gl.js';
import { SCENES, DEFAULT_SCENE } from './scenes/index.js';
import { createSdf } from './sdf.js';
import { placeProbes } from './snapper.js';
import { linkParents } from './linker.js';
import { createSolver } from './solver.js';
import { createViewer } from './viewer.js';
import { createPerf } from './perf.js';

const q = new URLSearchParams(location.search);
const canvas = document.getElementById('c'), out = document.getElementById('o');
const gl = createGL(canvas);
const vec = k => q.get(k).split(',').map(Number);
const base = SCENES[q.get('scene') || DEFAULT_SCENE];
const scene = q.has('eye') ? { ...base, camera: { ...base.camera, eye: vec('eye'), target: vec('target') } } : base;
const sdf = await createSdf(gl, scene);
const levels = placeProbes(sdf.sdf, scene.bounds, scene.probes);
const links = linkParents(levels, sdf.sdf, scene.bounds);
const solver = createSolver(gl, { scene, sdf, levels, links, bounds: scene.bounds });
const viewer = createViewer(gl, canvas, { scene, sdf, solver });

// GPU timing via perf.js (timer queries when available). T.timings() = smoothed per-pass ms.
const perf = createPerf(gl, { mode: q.get('perf') || 'auto' });
const state = {
  time: 0, lightOn: q.get('light') !== '0', bounce: q.get('bounce') !== '0',
  interp: q.get('interp') || 'vis', temporal: +(q.get('temporal') || 0), expo: +(q.get('expo') || 1.2),
  probes: -1, debug: q.get('debug') || '', perf, fixedT: q.has('t') ? +q.get('t') : null,
};
window.T = { state, gl, solver, perf, levels, scene, timings() { const s = perf.smoothed(); return { ...Object.fromEntries(s.passes.map(([k, v]) => [k, +v.toFixed(2)])), total: +s.total.toFixed(2), fps: +s.fps.toFixed(1) }; } };
let frames = 0, ft = performance.now();
function step(now) {
  state.time = state.fixedT ?? now;
  perf.frameBegin(state.interp, now); const c0 = performance.now();
  solver.update(state); viewer.render(state);
  perf.frameEnd(performance.now() - c0);
}
// Works in a hidden/background tab: n synchronous frames, then wait for the timer queries.
// Returns smoothed GPU ms per pass and the wall ms per frame (GPU-synced).
T.bench = async (n = 20, patch = {}, mode) => {
  Object.assign(state, patch); perf.setMode(mode || (perf.hasTimer ? 'timer' : 'sync'));
  const px = new Uint8Array(4), sync = () => { gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px); };
  sync(); const t0 = performance.now();
  for (let i = 0; i < n; i++) { step(state.fixedT ?? performance.now()); }
  sync(); const wall = (performance.now() - t0) / n;
  for (let i = 0; i < 3; i++) { await new Promise(r => setTimeout(r, 50)); perf.frameBegin('poll'); perf.frameEnd(0); }
  return { ...T.timings(), wallPerFrame: +wall.toFixed(1) };
};
T.step = step;
function frame(now) {
  state.time = state.fixedT ?? now;
  perf.frameBegin(state.interp, now); const c0 = performance.now();
  solver.update(state); viewer.render(state);
  perf.frameEnd(performance.now() - c0);
  frames++;
  if (now - ft > 1000) { out.textContent = `${state.interp} temporal=${state.temporal} fps=${Math.round(frames * 1000 / (now - ft))}` + '\n' + JSON.stringify(T.timings(), null, 1); frames = 0; ft = now; }
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
// Read cascade-0 irradiance per probe: Float32Array RGBA (probe k at 4k).
T.readIrr = () => {
  const t = solver.irrTex, a = new Float32Array(t.w * t.h * 4);
  gl.bindFramebuffer(gl.READ_FRAMEBUFFER, t.fb); gl.readPixels(0, 0, t.w, t.h, gl.RGBA, gl.FLOAT, a); gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
  return a;
};
