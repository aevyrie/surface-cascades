// Wiring: scene -> sdf -> snapper -> linker -> solver -> viewer, plus the UI, timing HUD and benchmark mode.
//
// URL parameters (all optional; UI changes are written back so a reload keeps them):
//   scene, interp, temporal, bounce, light, expo, probes, debug, cam (orbit|fly), pose (camera pose), scale (render
//   resolution factor), refl (reflection rays), timing (timer|sync|off), view (rc|reference|split|diff),
//   primary (exact|sdf: geometry for primary rays), freeze=<ms> (animation time frozen at that value), diff (rel|abs), diffScale, split (divider 0..1),
//   lodRate=<b> (cascade i updates every b^i frames, round-robin groups; 1 = every frame, default 2),
//   lod=0|1 (camera-relative LOD, default 1), lodR=<m> (level-0 range; default scene.probes.lodR or 6), lodRR=<K>
//   (update far active probes every K-th frame; 0 = off),
//   near=0|1|2 (per-pixel near-field trace "cascade -1": off | trace | SDF-AO multiplier), nearRays=<1..16>,
//   nearDist=<scale of d0 = far level's interval start>, nearLv=<far level, default 1: d0 = its interval start>, nearHist=<max frames accumulated, 1..31>,
//   movers=0|1 (object-space mover probes, default 1), moverContact=<m> (static points within this range of a mover
//   blend in its probes; 0 = off),
//   bench=1 (run the benchmark once after load) | bench=all (benchmark every scene in turn), benchSec=<seconds>.
import { createGL } from './gl.js';
import { SCENES, DEFAULT_SCENE } from './scenes/index.js';
import { createSdf } from './sdf.js';
import { placeProbes } from './snapper.js';
import { linkParents } from './linker.js';
import { createSolver } from './solver.js';
import { createViewer, DEBUG_VIEWS, VIEWS } from './viewer.js';
import { createPerf, summarise, hudHtml, stat } from './perf.js';

const $ = id => document.getElementById(id);
const msg = t => { $('msg').textContent = t; };
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);

// ---- URL-backed settings -----------------------------------------------------------------------------------------
const params = new URLSearchParams(location.search);
const DEF = { scene: DEFAULT_SCENE, interp: 'vis', temporal: '0', bounce: '1', light: '1', expo: '1.2', probes: '-1', debug: '',
  cam: '', scale: '1', refl: '1', timing: 'auto', benchSec: '10', view: 'rc', freeze: '', diff: 'rel', diffScale: '0.5', split: '0.5', primary: 'exact',
  lod: '1', lodR: '', lodRR: '0', lodRate: '2', lodHit: 'lod', near: '1', nearRays: '4', nearDist: '1', nearHist: '16', nearLv: '1', movers: '1', moverContact: '0' };
const get = k => params.has(k) ? params.get(k) : DEF[k];
let urlTimer = 0;
function setParam(k, v) {
  if (v == null || String(v) === String(DEF[k])) params.delete(k); else params.set(k, v);
  clearTimeout(urlTimer);
  urlTimer = setTimeout(() => history.replaceState(null, '', '?' + params.toString()), 100);
}
const sceneKey = get('scene');

const ui = {
  interp: get('interp'), temporal: +get('temporal'), bounce: get('bounce') !== '0', light: get('light') !== '0',
  expo: +get('expo'), probes: +get('probes'), debug: get('debug'), scale: +get('scale') || 1, refl: get('refl') !== '0',
  primary: get('primary'), view: get('view'), freeze: get('freeze') === '' ? null : +get('freeze'), diffMode: get('diff'), diffScale: +get('diffScale') || 0.5,
  lod: get('lod') !== '0', lodR: +get('lodR') || 0, lodRR: +get('lodRR') || 0, lodRate: +get('lodRate') || 1, lodHit: get('lodHit'),
  near: +get('near'), nearRays: +get('nearRays') || 4, nearDist: +get('nearDist') || 1, nearHist: +get('nearHist') || 16, nearLv: +get('nearLv') || 1,
  movers: get('movers') !== '0', moverContact: +get('moverContact') || 0,
};

// ---- controls ----------------------------------------------------------------------------------------------------
function row(label, el, after = '') {
  const l = document.createElement('label');
  l.append(label ? label + ' ' : '', el);
  if (after) l.append(after);
  $('controls').append(l);
  return el;
}
function select(opts, value, onchange) {
  const s = document.createElement('select');
  for (const [v, t] of opts) s.add(new Option(t, v));
  s.value = value;
  s.onchange = () => onchange(s.value);
  return s;
}
function check(value, onchange) {
  const c = document.createElement('input'); c.type = 'checkbox'; c.checked = value;
  c.onchange = () => onchange(c.checked);
  return c;
}
function slider(min, max, step, value, onchange, fmt = v => v) {
  const r = document.createElement('input'); r.type = 'range'; Object.assign(r, { min, max, step, value });
  const out = document.createElement('span'); out.className = 'val'; out.textContent = fmt(+value);
  r.oninput = () => { out.textContent = fmt(+r.value); onchange(+r.value); };
  return [r, out];
}

function buildControls(solver, viewer, perf) {
  $('controls').innerHTML = '';
  const keys = Object.keys(SCENES);
  row('Scene', select(keys.map(k => [k, SCENES[k].name ? `${SCENES[k].name} (${k})` : k]), sceneKey, v => {
    params.set('scene', v); params.delete('pose'); params.delete('cam');
    location.search = params.toString();
  }));
  if (!solver) return;

  const modes = solver.interpModes || ['plain', 'vis', 'fix'];
  if (!modes.includes(ui.interp)) modes.push(ui.interp);
  row('Interpolation', select(modes.map(m => [m, m]), ui.interp, v => { ui.interp = v; setParam('interp', v); }));
  row('Temporal', ...slider(0, 0.98, 0.01, ui.temporal, v => { ui.temporal = v; setParam('temporal', v); }, v => v.toFixed(2)));
  row('', check(ui.bounce, v => { ui.bounce = v; setParam('bounce', v ? 1 : 0); }), ' Bounce lighting');
  row('', check(ui.light, v => { ui.light = v; setParam('light', v ? 1 : 0); }), ' Moving objects / lights');
  row('', check(ui.refl, v => { ui.refl = v; setParam('refl', v ? 1 : 0); }), ' Reflection rays (low roughness)');
  row('Near field', select([['0', 'probes only'], ['1', 'pixel trace (cascade −1)'], ['2', 'SDF AO × probes']], String(ui.near),
    v => { ui.near = +v; setParam('near', v); }),
    ...slider(1, 16, 1, ui.nearRays, v => { ui.nearRays = v; setParam('nearRays', v); }, v => v + ' rays'));
  if (solver.movers?.info?.probes) row('', check(ui.movers, v => { ui.movers = v; setParam('movers', v ? 1 : 0); }), ` Mover probes (${solver.movers.info.probes})`);
  row('', check(ui.lod, v => { ui.lod = v; setParam('lod', v ? 1 : 0); }), ' Camera-relative LOD');
  if (!ui.lodR) ui.lodR = solver.lod?.R || 6;
  row('LOD range', ...slider(1, 48, 0.5, ui.lodR, v => { ui.lodR = v; setParam('lodR', v); }, v => v.toFixed(1) + ' m'));
  row('LOD far rate', select([['0', 'every frame'], ['2', '1/2'], ['4', '1/4'], ['8', '1/8']], String(ui.lodRR),
    v => { ui.lodRR = +v; setParam('lodRR', v); }));
  row('LOD level rate', select([['1', 'every frame'], ['1.5', '1.5^i'], ['2', '2^i'], ['3', '3^i']], String(ui.lodRate),
    v => { ui.lodRate = +v; setParam('lodRate', v); }));
  row('LOD hit bounce', select([['lod', 'finest active level'], ['c0', 'cascade 0 (stale far)']], ui.lodHit,
    v => { ui.lodHit = v; setParam('lodHit', v); }));
  row('Exposure', ...slider(0.1, 6, 0.05, ui.expo, v => { ui.expo = v; setParam('expo', v); }, v => v.toFixed(2)));
  const lv = [['-1', 'none']]; solver.cascades.forEach((c, i) => lv.push([String(i), `cascade ${i}`]));
  if (ui.probes >= solver.cascades.length) ui.probes = -1;
  row('Probe overlay', select(lv, String(ui.probes), v => { ui.probes = +v; setParam('probes', v); }));
  row('Debug view', select(Object.entries(DEBUG_VIEWS).map(([k, v]) => [k, v[0]]), ui.debug in DEBUG_VIEWS ? ui.debug : '', v => { ui.debug = v; setParam('debug', v); }));
  row('Primary rays', select([['exact', viewer.primaryModes[0]], ['sdf', 'sdf (what GI rays see)']], ui.primary, v => { ui.primary = v; setParam('primary', v); }));
  row('View', select(VIEWS.map(v => [v, { rc: 'radiance cascades', reference: 'path-traced reference', split: 'split RC | reference', diff: 'error vs reference' }[v]]),
    ui.view, v => { ui.view = v; setParam('view', v); }));
  row('', check(ui.freeze != null, v => { ui.freeze = v ? Math.round(lastTime) : null; setParam('freeze', ui.freeze); }), ' Freeze time (for reference accumulation)');
  row('Diff', select([['rel', 'relative'], ['abs', 'absolute']], ui.diffMode, v => { ui.diffMode = v; setParam('diff', v); }),
    ...slider(0.05, 2, 0.05, ui.diffScale, v => { ui.diffScale = v; setParam('diffScale', v); }, v => 'scale ' + v.toFixed(2)));
  const camSel = select([['orbit', 'orbit'], ['fly', 'fly (WASD, Q/E, shift)']], viewer.mode, v => { viewer.setMode(v); setParam('cam', v); });
  const reset = document.createElement('button'); reset.textContent = 'reset';
  reset.onclick = () => { viewer.reset(); camSel.value = viewer.mode; setParam('cam', null); setParam('pose', null); };
  row('Camera', camSel, reset);
  const sc = [0.25, 0.5, 0.75, 1]; if (devicePixelRatio > 1) sc.push(devicePixelRatio);
  if (!sc.includes(ui.scale)) sc.push(ui.scale);
  row('Resolution', select(sc.map(s => [String(s), s + '×']), String(ui.scale), v => { ui.scale = +v; setParam('scale', v); }));
  row('Timing', select([['timer', 'GPU timer' + (perf.hasTimer ? '' : ' (n/a)')], ['sync', 'sync (approx.)'], ['off', 'off']], perf.mode,
    v => { perf.setMode(v); setParam('timing', v); }));

  const secs = document.createElement('input'); secs.type = 'number'; secs.min = 2; secs.max = 120; secs.value = get('benchSec'); secs.style.width = '3.5em';
  secs.onchange = () => setParam('benchSec', secs.value);
  const b1 = document.createElement('button'); b1.textContent = 'Benchmark'; b1.onclick = () => startBench(+secs.value || 10);
  const b2 = document.createElement('button'); b2.textContent = 'All scenes';
  b2.onclick = () => { params.set('bench', 'all'); params.set('benchSec', secs.value); params.delete('benchRun'); location.search = params.toString(); };
  const b3 = document.createElement('button'); b3.textContent = 'History'; b3.onclick = () => showResults(null);
  row('', b1, ' '); $('controls').lastChild.append(secs, ' s ', b2, ' ', b3);
}

function statsTable(solver) {
  let h = '<table class="stats"><tr><th>cascade</th><th>spacing</th><th>dirs</th><th>probes</th><th>rays</th><th>interval</th></tr>';
  let N = 0, R = 0;
  solver.cascades.forEach((c, i) => {
    N += c.N; R += c.N * c.r * c.r;
    h += `<tr><td>${i}</td><td>${c.s}</td><td>${c.r * c.r}</td><td>${c.N.toLocaleString()}</td><td>${(c.N * c.r * c.r).toLocaleString()}</td><td>${(+c.start).toFixed(2)}–${(+c.end).toFixed(2)}</td></tr>`;
  });
  return h + `<tr class="tot"><td>Σ</td><td></td><td></td><td>${N.toLocaleString()}</td><td>${R.toLocaleString()}</td><td></td></tr></table>`;
}

// Active probes / rays per level for the last solver update (LOD on), or all of them (LOD off).
function lodHud(solver) {
  const st = solver.lodStats; if (!st) return '';
  const k = v => v >= 1e6 ? (v / 1e6).toFixed(1) + 'M' : v >= 1e3 ? (v / 1e3).toFixed(1) + 'k' : String(v);
  let h = `<table class="stats"><tr><th>LOD ${solver.lod?.on ? 'on, R ' + solver.lod.R + ' m' : 'off'}</th><th>active</th><th>updated</th><th>rays</th></tr>`;
  let A = 0, P = 0, R = 0, T = 0;
  st.forEach((s, i) => { A += s.active; P += s.updated; R += s.rays; T += s.total;
    h += `<tr><td>c${i}</td><td>${k(s.active)} / ${k(s.total)}</td><td>${k(s.updated)}</td><td>${k(s.rays)}</td></tr>`; });
  return h + `<tr class="tot"><td>Σ</td><td>${k(A)} / ${k(T)}</td><td>${k(P)}</td><td>${k(R)}</td></tr></table>`;
}

const syncPx = new Uint8Array(4);
function gpuSync(gl) { gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, syncPx); }

// ---- benchmark ---------------------------------------------------------------------------------------------------
const HIST_KEY = 'rc-bench-history', ALL_KEY = 'rc-bench-all';
const WARM_MS = 1000;
let ctx = null, bench = null, lastTime = 0;

function startBench(seconds) {
  if (!ctx || bench) return;
  bench = { seconds, t0: null, samples: [], syncMs: [], n: 0, pose: ctx.viewer.getPose(), drainT: 0,
    disjoint0: ctx.perf.disjoints, hidden0: ctx.perf.hiddenFrames };
  ctx.viewer.lock(true);
  $('results').hidden = true;
  msg(`Benchmark: ${seconds}s…`);
}

function benchFrame(now, state) {
  if (bench.t0 == null) bench.t0 = now;
  const el = now - bench.t0, run = el - WARM_MS, total = bench.seconds * 1000;
  if (bench.drainT) {               // path done; wait (up to 5 s) for in-flight timer queries to land
    if (!ctx.perf.pending || now - bench.drainT > 5000) finishBench();
    else $('msg').textContent = `Benchmark: waiting for ${ctx.perf.pending} timer results…`;
    return null;
  }
  if (run >= total) { bench.drainT = now; ctx.viewer.setPose(bench.pose); return null; }
  ctx.viewer.setPose(ctx.viewer.benchPose(Math.max(0, run) / total));
  state.time = Math.max(0, run);    // deterministic animation time
  state.lightOn = true;
  state.view = 'rc';                // benchmark measures the RC path only
  $('msg').textContent = run < 0 ? 'Benchmark: warming up…' : `Benchmark: ${(run / 1000).toFixed(1)} / ${bench.seconds}s`;
  return { bench: true, warm: run < 0 };
}

function finishBench() {
  const { solver, perf, canvas, gl } = ctx;
  const s = summarise(bench.samples);
  const dbg = gl.getExtension('WEBGL_debug_renderer_info');
  const result = {
    scene: sceneKey, sceneName: SCENES[sceneKey]?.name, date: new Date().toISOString(),
    settings: { near: ui.near, nearRays: ui.nearRays, lod: ui.lod, lodR: ui.lodR, lodRR: ui.lodRR, lodRate: ui.lodRate, primary: ui.primary, interp: ui.interp, temporal: ui.temporal, bounce: ui.bounce, refl: ui.refl, debug: ui.debug, probes: ui.probes, scale: ui.scale },
    resolution: [canvas.width, canvas.height], timing: perf.mode, timerSuspect: perf.suspect, warnings: perf.warnings(), disjoints: perf.disjoints - bench.disjoint0,
    hiddenFrames: perf.hiddenFrames - bench.hidden0, seconds: bench.seconds,
    gpu: dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER),
    cascades: solver.cascades.map(c => ({ s: c.s, N: c.N, dirs: c.r * c.r, rays: c.N * c.r * c.r })),
    probeBuildMs: ctx.buildMs,
    ...s,
    // Timer-independent check: every 10th frame drained + synced, CPU wall time of the whole frame (all passes).
    syncedFrame: stat(bench.syncMs),
  };
  ctx.viewer.lock(false);
  bench = null;
  msg('');
  const hist = JSON.parse(localStorage.getItem(HIST_KEY) || '[]');
  hist.push(result); while (hist.length > 100) hist.shift();
  localStorage.setItem(HIST_KEY, JSON.stringify(hist));
  console.log('%cBenchmark ' + sceneKey, 'font-weight:bold');
  console.table(Object.fromEntries([...Object.entries(result.passes), ['TOTAL GPU', result.total], ['CPU submit', result.cpu], ['frame', result.frame]]));
  console.log(JSON.stringify(result, null, 2));
  window.rcLastBench = result;

  if (params.get('bench') === 'all') {
    const run = params.get('benchRun');
    const all = JSON.parse(localStorage.getItem(ALL_KEY) || '{}');
    if (all.run !== run) { all.run = run; all.results = []; }
    all.results.push(result);
    localStorage.setItem(ALL_KEY, JSON.stringify(all));
    const keys = Object.keys(SCENES), next = keys[keys.indexOf(sceneKey) + 1];
    if (next) { params.set('scene', next); params.delete('pose'); params.delete('cam'); location.search = params.toString(); return; }
    params.delete('bench'); params.delete('benchRun'); history.replaceState(null, '', '?' + params.toString());
    console.log('%cAll-scenes benchmark', 'font-weight:bold');
    console.table(all.results.map(brief));
    console.log(JSON.stringify(all.results, null, 2));
    window.rcAllBench = all.results;
    showResults(result, all.results);
    return;
  }
  if (params.get('bench')) { params.delete('bench'); history.replaceState(null, '', '?' + params.toString()); }
  showResults(result);
}

const brief = r => ({ scene: r.scene, interp: r.settings.interp, bounce: r.settings.bounce, temporal: r.settings.temporal, refl: r.settings.refl,
  res: r.resolution.join('×'), probes: r.cascades.reduce((a, c) => a + c.N, 0), 'GPU avg': r.total.avg, 'GPU p95': r.total.p95,
  'synced ms': r.syncedFrame?.avg ?? '-', 'frame avg': r.frame.avg, fps: r.fps, date: r.date.slice(5, 16).replace('T', ' ') });

function showResults(result, compare) {
  const el = $('results');
  let h = '<button class="close" id="rclose">×</button>';
  if (result) {
    h += `<h3>Benchmark: ${esc(result.sceneName || result.scene)} — ${result.frames} frames, ${result.resolution.join('×')}, ${esc(result.timing)}</h3>`;
    h += '<table><tr><th>pass</th><th>avg</th><th>p50</th><th>p95</th><th>max</th></tr>';
    for (const [k, v] of Object.entries(result.passes)) h += `<tr><td>${esc(k)}</td><td>${v.avg.toFixed(3)}</td><td>${v.p50.toFixed(3)}</td><td>${v.p95.toFixed(3)}</td><td>${v.max.toFixed(3)}</td></tr>`;
    for (const [k, v] of [['total GPU', result.total], ['synced frame', result.syncedFrame || stat([])], ['CPU submit', result.cpu], ['frame interval', result.frame]])
      h += `<tr class="tot"><td>${k}</td><td>${v.avg.toFixed(3)}</td><td>${v.p50.toFixed(3)}</td><td>${v.p95.toFixed(3)}</td><td>${v.max.toFixed(3)}</td></tr>`;
    if (!result.frames) h += '</table><div class="err">No GPU timer samples arrived (driver latency/contention); see "synced frame".</div><table>';
    if (result.hiddenFrames) h += `</table><div class="err">${result.hiddenFrames} frames ran while the tab was hidden: results are not meaningful.</div><table>`;
    if (result.disjoints) h += `</table><div class="err">${result.disjoints} GPU disjoint events (samples dropped).</div><table>`;
    if (result.timerSuspect) h += '</table><div class="err">Timer queries look cumulative on this driver: per-pass numbers are not trustworthy; "synced frame" is the reliable total.</div><table>';
    h += `</table><div class="dim">${result.fps} fps · ${esc(result.gpu)} · JSON in console (window.rcLastBench)</div>`;
  }
  const rows = compare || JSON.parse(localStorage.getItem(HIST_KEY) || '[]').slice(-12).reverse();
  if (rows.length) {
    const b = rows.map(brief), cols = Object.keys(b[0]);
    h += `<h3>${compare ? 'All scenes' : 'Recent runs'}</h3><table><tr>${cols.map(c => `<th>${c}</th>`).join('')}</tr>`;
    for (const r of b) h += `<tr>${cols.map(c => `<td>${esc(r[c])}</td>`).join('')}</tr>`;
    h += '</table>';
  } else h += '<div class="dim">No benchmark runs yet.</div>';
  h += '<div style="margin-top:6px"><button id="rcopy">Copy JSON</button> <button id="rclear">Clear history</button></div>';
  el.innerHTML = h; el.hidden = false;
  $('rclose').onclick = () => { el.hidden = true; };
  $('rcopy').onclick = () => navigator.clipboard?.writeText(JSON.stringify(compare || result || JSON.parse(localStorage.getItem(HIST_KEY) || '[]'), null, 2)).then(() => msg('Copied.'), e => msg('Copy failed: ' + e.message));
  $('rclear').onclick = () => { localStorage.removeItem(HIST_KEY); showResults(result, compare); };
}

function refHud(viewer) {
  if (ui.view === 'rc') return '';
  if (viewer.referenceError) return `<div class="err">${esc(viewer.referenceError)}</div>`;
  let h = `<div>reference: ${viewer.samples.toLocaleString()} spp${ui.freeze == null && ui.light ? ' <span class="dim">(freeze time to converge with moving objects)</span>' : ''}</div>`;
  const e = viewer.errorStats;
  if (e) h += `<div>rel L1 ${(100 * e.relL1).toFixed(2)}% · mean rel ${(100 * e.mre).toFixed(2)}% · RMSE ${e.rmse.toFixed(4)}</div>`
    + (ui.view === 'diff' ? `<div class="dim">${ui.diffMode === 'rel' ? 'relative' : 'absolute'} luminance error; full colour = ${ui.diffScale}${ui.diffMode === 'rel' ? ` (${Math.round(ui.diffScale * 100)}%)` : ''}; red = RC too bright, blue = too dark</div>` : '');
  return h;
}

const countLegend = '<div class="dim">valid probes: ' + ['<b style="color:#f00">0</b>', ...[1, 2, 3, 4, 5, 6, 7, 8].map(k => {
  const h = .08 + .58 * (k - 1) / 7; return `<b style="color:hsl(${Math.round(h * 360)},100%,55%)">${k}</b>`; })].join(' ') + '</div>';

// ---- main --------------------------------------------------------------------------------------------------------
async function main() {
  const canvas = $('c');
  const gl = createGL(canvas);
  buildControls(null);
  const scene = SCENES[sceneKey];
  if (!scene) throw new Error('Unknown scene: ' + sceneKey);
  // Load-stage timings (window.rc.build): mesh load, SDF bake, snapper, linker, solver/viewer creation, sdf() calls.
  const build = { ms: {} }, T = performance.now();
  let tS = T;
  const lap = k => { const n = performance.now(); build.ms[k] = Math.round(n - tS); tS = n; };
  if (typeof scene.mesh === 'function' || scene.mesh?.then) { const m = await (typeof scene.mesh === 'function' ? scene.mesh() : scene.mesh); scene.mesh = m; }
  lap('meshLoad');
  if (params.get('stopAfter') === 'mesh') { window.rc = { build, mesh: scene.mesh }; msg('stopped after mesh load (stopAfter=mesh)'); return; }
  const sdf = await createSdf(gl, scene);
  lap('sdf');
  if (params.get('stopAfter') === 'sdf') { window.rc = { build, sdf }; build.sdfInfo = sdf.info; msg('stopped after sdf (stopAfter=sdf)'); return; }
  let calls = 0;
  const sdfC = (x, y, z) => { calls++; return sdf.sdf(x, y, z); };
  const t0 = performance.now();
  const levels = placeProbes(sdfC, scene.bounds, scene.probes);
  lap('snapper'); build.snapCalls = calls; calls = 0;
  const links = linkParents(levels, sdfC, scene.bounds);
  lap('linker'); build.linkCalls = calls;
  const buildMs = Math.round(performance.now() - t0);
  console.log('probe build ms', buildMs);
  const solver = createSolver(gl, { scene, sdf, levels, links, bounds: scene.bounds });
  gl.finish?.(); lap('solver');
  build.probes = levels.map(l => l.N);
  build.sdfInfo = sdf.info;
  let createReference = null;
  try { ({ createReference } = await import('./reference.js')); }
  catch (e) { console.info('reference.js not loaded (reference views disabled):', e.message); }
  const viewer = createViewer(gl, canvas, { scene, sdf, solver, createReference });
  gl.finish?.(); lap('viewer'); build.ms.total = Math.round(performance.now() - T);
  build.jsHeapMB = performance.memory ? Math.round(performance.memory.usedJSHeapSize / 1048576) : null;
  console.log('build:', JSON.stringify(build));
  viewer.split = +get('split');
  const perf = createPerf(gl, { mode: get('timing') });
  if (params.has('pose')) viewer.deserialize(params.get('pose'));
  if (params.has('cam')) viewer.setMode(params.get('cam'));
  ctx = { gl, canvas, scene, solver, viewer, perf, buildMs };
  buildControls(solver, viewer, perf);
  const stats = statsTable(solver) + `<div class="dim">probe build ${buildMs} ms</div>`;
  msg('');
  perf.onSample(s => { if (bench && s.tag?.bench && !s.tag.warm) bench.samples.push(s); });

  const state = { time: 0, perf };
  window.rc = { state, ui, ctx, startBench, showResults, build };
  let hudT = 0, viewT = 0;
  function tick(now) {
    Object.assign(state, {
      time: now, wallTime: now, lightOn: ui.light, bounce: ui.bounce, interp: ui.interp, vis: ui.interp !== 'plain',
      temporal: ui.temporal, expo: ui.expo, probes: ui.probes, debug: ui.debug, resScale: ui.scale, refl: ui.refl,
      view: ui.view, diffMode: ui.diffMode, diffScale: ui.diffScale, primary: ui.primary,
      lod: ui.lod, lodR: ui.lodR, lodRR: ui.lodRR, lodRate: ui.lodRate, lodHit: ui.lodHit, camPos: viewer.getPose().eye,
      nearTrace: ui.near, nearRays: ui.nearRays, nearDist: ui.nearDist, nearHist: ui.nearHist, nearLevel: ui.nearLv,
      moverProbes: ui.movers, moverContact: ui.moverContact,
    });
    lastTime = now;
    if (ui.freeze != null) state.time = ui.freeze;
    const tag = bench ? benchFrame(now, state) : null;
    const synced = tag && !tag.warm && bench.n++ % 10 === 5;
    if (synced) gpuSync(ctx.gl);
    perf.frameBegin(tag, now);
    const c0 = performance.now();
    if (sdf.update) { state.perf?.begin?.('sdf update'); sdf.update(state); state.perf?.end?.('sdf update'); }   // clipmap scroll / mesh movers
    solver.update(state);
    viewer.render(state);
    const cpu = performance.now() - c0;
    if (synced) { gpuSync(ctx.gl); bench.syncMs.push(performance.now() - c0); }
    perf.frameEnd(cpu);
    if (now - hudT > 250) {
      hudT = now;
      $('hud').innerHTML = hudHtml(perf, stats + lodHud(solver)) + (viewer.error ? `<div class="err">${esc(viewer.error)}</div>` : '')
        + refHud(viewer)
        + (ui.debug === 'count' ? countLegend : ui.debug === 'pnormal' ? '<div class="dim">probe normal of nearest c0 probe; red tint = disagrees with surface, magenta = no probe</div>' : '')
        + (viewer.mode === 'fly' ? `<div class="dim">fly speed ${viewer.speed.toFixed(2)} m/s (wheel)</div>` : '');
    }
    if (!bench && viewer.takeChanged()) viewT = now;
    if (viewT && now - viewT > 400) { viewT = 0; setParam('pose', viewer.serialize()); setParam('cam', viewer.mode); setParam('split', +viewer.split.toFixed(3)); }
  }
  function frame(now) { requestAnimationFrame(frame); tick(now); }
  requestAnimationFrame(frame);
  // Manual frame stepping (console/automation, e.g. when rAF is paused in a background tab).
  window.rc.tick = (now = performance.now()) => tick(now);

  const b = params.get('bench');
  if (b === 'all' && !params.get('benchRun')) {   // fresh all-scenes run: start from the first scene
    params.set('benchRun', Date.now().toString(36));
    const first = Object.keys(SCENES)[0];
    if (first !== sceneKey) { params.set('scene', first); params.delete('pose'); params.delete('cam'); location.search = params.toString(); return; }
    history.replaceState(null, '', '?' + params.toString());
  }
  if (b) setTimeout(() => startBench(+get('benchSec') || 10), 500);
}

msg('Building probes…');
setTimeout(() => main().catch(e => {
  console.error(e); msg(String(e.message || e));
  if (params.get('bench') === 'all' && params.get('benchRun')) {   // skip a broken scene in an all-scenes run
    const keys = Object.keys(SCENES), next = keys[keys.indexOf(sceneKey) + 1];
    if (next) setTimeout(() => { params.set('scene', next); params.delete('pose'); params.delete('cam'); location.search = params.toString(); }, 1500);
  }
}), 30);
