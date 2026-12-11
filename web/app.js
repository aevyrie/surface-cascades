// Control panel + timing HUD for the Bevy/WebGPU build.
// URL parameters are the setting names (scene, interp, temporal, near, nearRays, view, debug, probes, ...); the Rust
// side reads them at startup, and UI changes are written back so a reload keeps them.
// The pkg is loaded with a build id in its URLs (web/build.sh writes pkg/build-id.txt), so a browser can never pair a
// cached old surface-rc.js with a new wasm (or the reverse), whatever cache headers the server sends.
const BUILD = await fetch('./pkg/build-id.txt', { cache: 'no-store' }).then(r => r.ok ? r.text() : '').catch(() => '');
const V = encodeURIComponent(BUILD.trim() || String(Date.now()));
const { default: init, rc_set, rc_state, rc_catalog } = await import(`./pkg/surface-rc.js?v=${V}`);

const $ = id => document.getElementById(id);
const params = new URLSearchParams(location.search);
let urlTimer = 0;
function setParam(k, v) {
  if (v == null) params.delete(k); else params.set(k, v);
  clearTimeout(urlTimer);
  urlTimer = setTimeout(() => history.replaceState(null, '', '?' + params.toString()), 100);
}
const set = (k, v) => { rc_set(k, String(v)); setParam(k, v); };
// set() stringifies: the wasm export takes strings only, and a boolean or number there corrupts wasm memory
window.rc = { set: (k, v) => rc_set(String(k), String(v)), state: rc_state, catalog: rc_catalog };   // for scripting / web/shot.mjs

function row(label, ...els) {
  const l = document.createElement('label');
  l.append(label ? label + ' ' : '', ...els);
  $('controls').append(l);
  return els[0];
}
function select(opts, value, onchange) {
  const s = document.createElement('select');
  for (const [v, t] of opts) s.add(new Option(t, v));
  s.value = String(value);
  s.onchange = () => onchange(s.value);
  return s;
}
function check(value, onchange) {
  const c = document.createElement('input'); c.type = 'checkbox'; c.checked = !!value;
  c.onchange = () => onchange(c.checked);
  return c;
}
function slider(min, max, step, value, onchange, fmt = v => v) {
  const r = document.createElement('input'); r.type = 'range'; Object.assign(r, { min, max, step, value });
  const out = document.createElement('span'); out.className = 'val'; out.textContent = fmt(+value);
  r.oninput = () => { out.textContent = fmt(+r.value); onchange(+r.value); };
  return [r, out];
}

// Controls bound to a state key: initial value from the snapshot, changes go to rc_set + URL, and the panel follows
// state changed elsewhere (keyboard shortcuts, scripts) unless the control has focus.
let cur = {};
const syncs = [];
const sync = (el, f) => syncs.push(c => { if (document.activeElement !== el) f(c); });
function sel(opts, key) {
  const s = select(opts, cur[key], v => set(key, v));
  sync(s, c => { if (s.value !== String(c[key])) s.value = String(c[key]); });
  return s;
}
function chk(key) {
  const e = check(cur[key], v => set(key, v ? 1 : 0));
  sync(e, c => { e.checked = !!c[key]; });
  return e;
}
function sld(min, max, step, key, fmt = v => v) {
  const [r, out] = slider(min, max, step, cur[key], v => set(key, v), fmt);
  sync(r, c => { if (+r.value !== +c[key]) { r.value = c[key]; out.textContent = fmt(+c[key]); } });
  return [r, out];
}

function sceneRow(cat, scene) {
  row('Scene', select(cat.scenes.map(([k, n]) => [k, `${n} (${k})`]), scene, v => {
    params.set('scene', v); params.delete('cam'); params.delete('room');
    location.search = params.toString();   // a scene change reloads the page
  }));
}

// Controls from the first state snapshot (so URL-given and scene-default values show correctly).
function buildControls(cat, st) {
  $('controls').innerHTML = '';
  sceneRow(cat, st.scene);
  cur = st.controls; const c = cur;
  if (st.rooms && st.rooms.length) row('Room', sel(st.rooms.map(r => [r, r]), 'room'));   // scene camera presets (I key)
  if (st.scene.startsWith('gi-')) {   // GI showcase scenes: animation speed and light colour (live)
    row('GI anim', ...sld(0, 4, 0.05, 'giSpeed', v => (+v).toFixed(2) + '×'),
      sel([['default', 'scene default'], ['cycle', 'colour cycle'], ['white', 'white'], ['red', 'red'], ['blue', 'blue']], 'giColor'));
  }
  row('Interpolation', sel(cat.interp.map(m => [m, m]), 'interp'));
  // Temporal reuse off: every frame from scratch (no cascade blend, no near-field history, near field traced per pixel)
  row('', chk('history'), ' Temporal reuse (off: raw per-frame result)');
  row('Cascade blend', ...sld(0, 0.98, 0.01, 'temporal', v => v.toFixed(2)));
  row('Near history', ...sld(1, 31, 1, 'nearHist', v => v + ' frames'));
  row('', chk('bounce'), ' Bounce lighting');
  row('', chk('light'), ' Moving objects / lights');
  row('', chk('direct'), ' Direct light');
  row('', chk('refl'), ' Reflection rays (low roughness)');
  row('Near field', sel([['0', 'probes only'], ['1', 'pixel trace (cascade −1)'], ['2', 'SDF AO × probes']], 'near'),
    ...sld(1, 16, 1, 'nearRays', v => v + ' rays'));
  row('Near-field rate', sel([['2', 'quarter (one pixel per 2×2 per frame)'], ['1', 'every pixel']], 'nearRes'));
  row('', chk('movers'), ' Mover probes');
  row('', chk('lod'), ' Camera-relative LOD');
  row('LOD range', ...sld(1, 48, 0.5, 'lodR', v => v.toFixed(1) + ' m'));
  row('LOD far rate', sel([['0', 'every frame'], ['2', '1/2'], ['4', '1/4'], ['8', '1/8']], 'lodRR'));
  row('LOD level rate', sel([['1', 'every frame'], ['1.5', '1.5^i'], ['2', '2^i'], ['3', '3^i']], 'lodRate'));
  row('LOD hit bounce', sel([['lod', 'finest active level'], ['c0', 'cascade 0 (stale far)']], 'lodHit'));
  row('', chk('freezeCascades'), ' Freeze cascades');
  row('Exposure', ...sld(0.1, 6, 0.05, 'expo', v => v.toFixed(2)));
  row('', chk('bloom'), ' Bloom');
  row('Bloom strength', ...sld(0, 0.2, 0.005, 'bloomK', v => v.toFixed(3)));
  const lv = [['-1', 'none']]; for (let i = 0; i < st.levels; i++) lv.push([String(i), `cascade ${i}`]);
  row('Probe overlay', sel(lv, 'probes'));
  row('', chk('probeAge'), ' Colour probes by update age (white = updated this frame; grey = inactive)');
  row('Debug view', sel(cat.debug, 'debug'));
  row('Primary rays', sel([['exact', st.raster ? 'raster (exact triangles)' : 'exact'], ['sdf', 'sdf (what GI rays see)']], 'primary'));
  const VIEWN = { rc: 'radiance cascades', reference: 'path-traced reference', split: 'split RC | reference', diff: 'error vs reference' };
  row('View', sel(cat.views.map(v => [v, VIEWN[v] || v]), 'view'));
  row('', chk('freeze'), ' Freeze time (for reference accumulation)');
  row('Diff', sel([['rel', 'relative'], ['abs', 'absolute']], 'diff'),
    ...sld(0.05, 2, 0.05, 'diffScale', v => 'scale ' + v.toFixed(2)));
  row('Split', ...sld(0, 1, 0.01, 'split', v => v.toFixed(2)));
  const camSel = sel([['orbit', 'orbit'], ['fly', 'fly (WASD, Q/E, shift)']], 'cam');
  const reset = document.createElement('button'); reset.textContent = 'reset';
  reset.onclick = () => { rc_set('camReset', '1'); setParam('cam', null); };
  row('Camera', camSel, reset);
}

const esc = s => String(s).replace(/[&<>"]/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
function hudHtml(st) {
  let h = `<div class="hudtitle">${esc(st.name)} — ${st.res[0]}×${st.res[1]}</div>`;
  h += `<table><tr><th>casc</th><th>spacing</th><th>dirs</th><th>probes</th><th>rays</th></tr>`;
  let tot = 0;
  st.cascades.forEach((c, i) => { tot += c.rays; h += `<tr><td>${i}</td><td>${c.s.toFixed(4)}</td><td>${c.dirs}</td><td>${c.probes}</td><td>${c.rays}</td></tr>`; });
  h += `<tr class="tot"><td>total</td><td></td><td></td><td></td><td>${tot}</td></tr></table>`;
  h += `<div class="dim">rays/update; probe build ${Math.round(st.buildMs)} ms</div>`;
  h += `<div>fps ${st.fps.toFixed(0)} · frame ${st.frameMs.toFixed(2)} ms (CPU)${st.fly ? ` · fly ${st.speed.toFixed(2)} m/s` : ''}</div>`;
  if (st.passes.length) {
    const max = Math.max(...st.passes.map(p => p[1]), 1e-3);
    h += `<table><tr><th>GPU pass</th><th>ms</th><th></th></tr>`;
    for (const [l, ms] of st.passes) h += `<tr><td>${esc(l)}</td><td>${ms.toFixed(3)}</td><td class="bar"><i style="width:${Math.round(64 * ms / max)}px"></i></td></tr>`;
    h += `<tr class="tot"><td>total</td><td>${st.gpuTotal.toFixed(3)}</td><td></td></tr></table>`;
  } else h += `<div class="dim">GPU timestamps unavailable (WebGPU 'timestamp-query' not exposed)</div>`;
  if (st.controls.view !== 'rc') {
    const r = st.ref;
    h += `<div>reference: ${r.spp} spp (${r.res[0]}×${r.res[1]}, ${r.paths} paths/frame)</div>`;
    if (r.err) h += `<div>error (${r.err[4]} spp): relL1 ${r.err[0].toFixed(4)} · MRE ${r.err[1].toFixed(4)} · MAE ${r.err[2].toFixed(4)} · RMSE ${r.err[3].toFixed(4)} · gradL1 ${r.err[5].toFixed(4)} · ratio ${r.err[6].toFixed(3)}</div>`;
  }
  return h;
}

async function main() {
  const cat = JSON.parse(rc_catalog());
  sceneRow(cat, params.get('scene') || 'test-room');
  let built = false;
  setInterval(() => {
    const s = rc_state(); if (!s) return;
    const st = JSON.parse(s);
    if (!built) { built = true; buildControls(cat, st); $('status').textContent = ''; $('bevy').focus(); }
    for (const f of syncs) f(st.controls);   // keys / scripted changes show in the panel
    $('hud').innerHTML = hudHtml(st);
  }, 250);
}

try {
  await init({ module_or_path: `./pkg/surface-rc_bg.wasm?v=${V}` });
} catch (e) {
  // winit's web event loop exits init() with an exception used for control flow; anything else is real
  if (!String(e).includes('Using exceptions for control flow')) { $('status').textContent = 'error: ' + e; throw e; }
}
main();
