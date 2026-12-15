// Control panel + timing HUD for the Bevy/WebGPU build.
// URL parameters are the setting names (scene, temporal, near, nearRays, view, debug, probes, ...); the Rust
// side reads them at startup, and UI changes are written back so a reload keeps them.
// The page's own parameter `ui` picks the mode: absent = minimal (scene and the main settings), `advanced` = full
// (every control and the timing HUD), `hidden` = canvas only. `ui=advanced,hidden` is hidden, returning to full.
// The UI has no keys (keys fly the camera), and every UI click hands the keyboard focus back to the canvas.
// The pkg is loaded with a build id in its URLs (web/build.sh writes pkg/build-id.txt), so a browser can never pair a
// cached old surface-rc.js with a new wasm (or the reverse), whatever cache headers the server sends.
const BUILD = await fetch('./pkg/build-id.txt', { cache: 'no-store' }).then(r => r.ok ? r.text() : '').catch(() => '');
const V = encodeURIComponent(BUILD.trim() || String(Date.now()));
const { default: init, rc_set, rc_state, rc_catalog } = await import(`./pkg/surface-rc.js?v=${V}`);

const $ = id => document.getElementById(id);
const canvas = $('bevy');
const params = new URLSearchParams(location.search);
let urlTimer = 0;
function setParam(k, v) {
  if (v == null) params.delete(k); else params.set(k, v);
  clearTimeout(urlTimer);
  // a sandboxed host frame may refuse history changes: the settings still apply, they just don't survive a reload
  urlTimer = setTimeout(() => { try { history.replaceState(null, '', '?' + params.toString()); } catch {} }, 100);
}
const set = (k, v) => { rc_set(k, String(v)); setParam(k, v); };
// set() stringifies: the wasm export takes strings only, and a boolean or number there corrupts wasm memory
window.rc = { set: (k, v) => rc_set(String(k), String(v)), state: rc_state, catalog: rc_catalog };   // for scripting / web/shot.mjs

// ---- focus: the camera owns the keyboard --------------------------------------------------------------------------
const toCanvas = () => { if (document.activeElement !== canvas) canvas.focus({ preventScroll: true }); };
const inUi = t => t instanceof Element && !!t.closest('.ui');
// a select keeps focus while its list is open; it hands back on change
addEventListener('pointerup', e => { if (inUi(e.target) && !e.target.closest('select')) setTimeout(toCanvas); });
addEventListener('change', e => { if (inUi(e.target)) setTimeout(toCanvas); });
// a key while a control still holds focus (a select closed without a change) goes to the camera, not the control
addEventListener('keydown', e => { if (inUi(document.activeElement)) { e.preventDefault(); toCanvas(); } }, true);

// ---- building blocks ----------------------------------------------------------------------------------------------
const CHEV = '<svg width="10" height="6"><path d="M1 1l4 4 4-4" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>';
function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
}

// Controls bound to a state key: initial value from the snapshot, changes go to rc_set + URL, and the panel follows
// state changed elsewhere (scripts, the native key handlers) unless the control has focus.
let cur = {};
let into = null;   // the container that the row helpers append to
const syncs = [];
const sync = (e, f) => syncs.push(c => { if (document.activeElement !== e) f(c); });

function row(label, tip, ...ctl) {
  const r = el('div', 'row');
  if (tip) r.title = tip;
  const box = el('div', 'ctl'); box.append(...ctl);
  r.append(el('span', 'lab', label), box);
  into.append(r);
  return r;
}
function selectEl(opts, value, onchange) {
  const s = el('select');
  for (const [v, t] of opts) s.add(new Option(t, v));
  s.value = String(value);
  s.onchange = () => onchange(s.value);
  return s;
}
function choice(label, key, opts, tip) {
  const s = selectEl(opts, cur[key], v => set(key, v));
  sync(s, c => { if (s.value !== String(c[key])) s.value = String(c[key]); });
  row(label, tip, s);
}
function toggle(label, key, tip) {
  const r = el('label', 'row');
  if (tip) r.title = tip;
  const c = el('input', 'sw'); c.type = 'checkbox'; c.checked = !!cur[key];
  c.onchange = () => set(key, c.checked ? 1 : 0);
  sync(c, s => { c.checked = !!s[key]; });
  r.append(el('span', 'lab', label), c);
  into.append(r);
}
function range(label, key, min, max, step, fmt = v => v, tip) {
  const r = el('div', 'row slide');
  if (tip) r.title = tip;
  const out = el('span', 'val');
  const i = el('input'); i.type = 'range'; Object.assign(i, { min, max, step });
  const show = v => { i.value = v; out.textContent = fmt(+v); i.style.setProperty('--p', `${(100 * (v - min)) / (max - min)}%`); };
  show(cur[key]);
  i.oninput = () => { show(+i.value); set(key, +i.value); };
  sync(i, c => { if (+i.value !== +c[key]) show(c[key]); });
  r.append(el('span', 'lab', label), out, i);
  into.append(r);
}
// Segmented buttons: items [value, text]; `value(c)` reads the current one from the state.
function segmented(items, value, pick) {
  const g = el('div', 'seg');
  const bs = items.map(([v, t]) => {
    const b = el('button', '', t); b.type = 'button'; b.dataset.v = v;
    b.onclick = () => pick(v);
    g.append(b);
    return b;
  });
  const show = c => { const v = String(value(c)); for (const b of bs) b.classList.toggle('on', b.dataset.v === v); };
  show(cur);
  syncs.push(show);
  return g;
}
const seg = (label, key, items, tip) => row(label, tip, segmented(items, c => c[key], v => set(key, v)));

// Collapsible section of the full panel.
function section(title, open, fill) {
  const s = el('section', open ? 'sec' : 'sec shut');
  const h = el('button', 'sec-h'); h.type = 'button'; h.innerHTML = `<span>${title}</span>${CHEV}`;
  h.onclick = () => s.classList.toggle('shut');
  const b = el('div', 'sec-b'), clip = el('div'), pad = el('div', 'sec-pad');
  clip.append(pad); b.append(clip); s.append(h, b);
  $('controls').append(s);
  into = pad;
  fill();
}

// ---- settings -----------------------------------------------------------------------------------------------------
// a page that fixes its scene (<html data-args="scene=...">, e.g. a hosted single-scene copy) shows no scene picker
const pinned = new URLSearchParams(document.documentElement.dataset.args || '').get('scene');
function sceneRows(cat, st) {
  if (!pinned) {
    const s = selectEl(cat.scenes.map(([k, n]) => [k, n]), params.get('scene') || 'test-room', v => {
      params.set('scene', v); params.delete('cam'); params.delete('room');
      location.search = params.toString();   // a scene change reloads the page
    });
    row('Scene', null, s);
  }
  if (st.rooms && st.rooms.length) choice('Room', 'room', st.rooms.map(r => [r, r]), 'Camera preset of the scene');
}
function cameraRow() {
  const reset = el('button', 'icon-btn'); reset.type = 'button'; reset.title = 'Reset the camera';
  reset.innerHTML = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/></svg>';
  reset.onclick = () => { rc_set('camReset', '1'); setParam('cam', null); };
  row('Camera', null, segmented([['fly', 'Fly'], ['orbit', 'Orbit']], c => c.cam, v => set('cam', v)), reset);
}

// Quality presets: settings that trade GPU cost for quality. The control shows the preset the current settings match
// ('Custom' when none does; it is shown, not offered).
const QUALITY = {
  low: { lodPx: 16, nearRays: 2 },
  high: { lodPx: 6, nearRays: 4 },
};
const qualityOf = c => Object.keys(QUALITY).find(q => Object.entries(QUALITY[q]).every(([k, v]) => +c[k] === v)) || 'custom';
function qualityRow() {
  const g = segmented([['low', 'Low'], ['high', 'High'], ['custom', 'Custom']], qualityOf, v => {
    if (QUALITY[v]) for (const [k, x] of Object.entries(QUALITY[v])) set(k, x);
  });
  const custom = g.lastChild; custom.classList.add('ghost');
  const showCustom = c => { custom.hidden = qualityOf(c) !== 'custom'; };
  showCustom(cur); syncs.push(showCustom);
  row('Quality', 'Presets of the LOD footprint and near-field rays', g);
}

const TEX_HINT = 'Off: flat materials, each its texture\'s mean colour (the albedo the GI uses either way)';
// Minimal panel: scene, camera, GI and textures on/off and the quality preset.
function buildSimple(cat, st) {
  into = $('simple');
  sceneRows(cat, st);
  cameraRow();
  toggle('Global illumination', 'gi', 'Off: direct light and emission only');
  toggle('Textures', 'textures', TEX_HINT);
  qualityRow();
}

// Full panel: every control, grouped.
function buildControls(cat, st) {
  section('Scene', true, () => {
    sceneRows(cat, st);
    cameraRow();
    toggle('Textures', 'textures', TEX_HINT);
  });
  section('Lighting', true, () => {
    toggle('Global illumination', 'gi', 'Off: direct light and emission only');
    toggle('Direct light', 'direct');
    toggle('Bounce lighting', 'bounce');
    toggle('Moving objects and lights', 'light');
    toggle('Reflection rays', 'refl', 'Traced reflections on low-roughness surfaces');
    range('Exposure', 'expo', 0.1, 6, 0.05, v => v.toFixed(2));
    toggle('Lens glare', 'flare', 'Starburst and halo of a camera lens around bright lights');
    range('Glare strength', 'flareI', 0, 4, 0.05, v => v.toFixed(2), '1: as much light as a real lens at f/8 diffracts');
    range('Iris blades', 'flareBlades', 2, 9, 1, v => v < 3 ? 'round' : v, 'The starburst has one spike per blade (two for an even count)');
  });
  section('Quality', true, () => {
    qualityRow();
    toggle('Temporal antialiasing', 'taa');
    toggle('Camera-relative LOD', 'lod');
    range('LOD footprint', 'lodPx', 2, 24, 0.5, v => v.toFixed(1) + ' px');
    choice('LOD far rate', 'lodRR', [['0', 'Every frame'], ['2', '1/2'], ['4', '1/4'], ['8', '1/8']]);
    choice('LOD level rate', 'lodRate', [['1', 'Every frame'], ['1.5', '1.5^i'], ['2', '2^i'], ['3', '3^i']]);
    choice('LOD hit bounce', 'lodHit', [['lod', 'Finest active level'], ['c0', 'Cascade 0 (stale far)']]);
  });
  section('Cascades &amp; near field', false, () => {
    toggle('Temporal reuse', 'history', 'Off: every frame from scratch (no cascade blend, no near-field history, near field traced per pixel)');
    range('Cascade blend', 'temporal', 0, 0.98, 0.01, v => v.toFixed(2));
    range('Near history', 'nearHist', 1, 31, 1, v => v + ' frames');
    choice('Near field', 'near', [['0', 'Probes only'], ['1', 'Pixel trace (cascade −1)'], ['2', 'SDF AO × probes']]);
    range('Near rays', 'nearRays', 1, 16, 1, v => v + ' rays');
    seg('Near-field rate', 'nearRes', [['2', 'Quarter'], ['1', 'Every pixel']], 'Quarter: one pixel per 2×2 block per frame');
    toggle('Mover probes', 'movers');
    toggle('Freeze cascades', 'freezeCascades');
  });
  section('Reference &amp; compare', false, () => {
    const VIEWN = { rc: 'Radiance cascades', reference: 'Path-traced reference', split: 'Split RC | reference', diff: 'Error vs reference' };
    choice('View', 'view', cat.views.map(v => [v, VIEWN[v] || v]));
    toggle('Freeze time', 'freeze', 'Stops animation so the reference can converge');
    seg('Diff', 'diff', [['rel', 'Relative'], ['abs', 'Absolute']]);
    range('Diff scale', 'diffScale', 0.05, 2, 0.05, v => v.toFixed(2));
    range('Split', 'split', 0, 1, 0.01, v => v.toFixed(2));
  });
  section('Debug', false, () => {
    choice('Debug view', 'debug', cat.debug);
    choice('Primary rays', 'primary', [['exact', st.raster ? 'Raster (exact)' : 'Exact'], ['sdf', 'SDF (what GI sees)']]);
    const lv = [['-1', 'None']]; for (let i = 0; i < st.levels; i++) lv.push([String(i), `Cascade ${i}`]);
    choice('Probe overlay', 'probes', lv);
    toggle('Colour probes by age', 'probeAge', 'White: updated this frame; grey: inactive');
    toggle('In-canvas HUD', 'hud', 'The native overlay with its key list');
  });
}

const HINT = {
  fly: 'Drag to look · WASD to fly · Q/E down/up · Shift ×4 · wheel sets speed',
  orbit: 'Drag to orbit · wheel or pinch to zoom',
};
syncs.push(c => { $('hint').textContent = HINT[c.cam] || ''; });

// ---- modes --------------------------------------------------------------------------------------------------------
// minimal / full, and hidden on top of either (showing returns to the mode it hid). The show button fades out while
// hidden and the pointer rests.
const ui = new Set((params.get('ui') || '').split(',').filter(Boolean));
let full = ui.has('advanced') || ui.has('full');
let hidden = ui.has('hidden');
let idleTimer = 0;
function applyUi() {
  document.body.classList.toggle('full', full);
  document.body.classList.toggle('hidden', hidden);
  const mode = hidden ? 'hidden' : full ? 'full' : 'minimal';
  for (const b of $('modes').children) b.classList.toggle('on', b.dataset.mode === mode);
  setParam('ui', [full && 'advanced', hidden && 'hidden'].filter(Boolean).join(',') || null);
  wake();
}
function wake() {
  document.body.classList.remove('idle');
  clearTimeout(idleTimer);
  idleTimer = setTimeout(() => document.body.classList.add('idle'), 2000);
}
for (const b of $('modes').children) b.onclick = () => {
  const m = b.dataset.mode;
  if (m === 'hidden') hidden = true; else { hidden = false; full = m === 'full'; }
  applyUi();
};
$('showbtn').onclick = () => { hidden = false; applyUi(); };
$('title').onclick = () => $('ui').classList.toggle('collapsed');
for (const ev of ['pointermove', 'pointerdown']) addEventListener(ev, wake, { passive: true });
// small screens start with the panel as a pill and the HUD as its headline
const small = matchMedia('(max-width: 640px)').matches;
if (small) $('ui').classList.add('collapsed');
applyUi();

// ---- HUD ----------------------------------------------------------------------------------------------------------
let hudMore = !small;
$('hud').onclick = () => { hudMore = !hudMore; };
const esc = s => String(s).replace(/[&<>"]/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
function hudHtml(st) {
  const gpu = st.passes.length ? `<div><b>${st.gpuTotal.toFixed(2)}</b><small>GPU ms</small></div>` : '';
  let h = `<div class="stats"><div><b>${st.fps.toFixed(0)}</b><small>fps</small></div>`
    + `<div><b>${st.frameMs.toFixed(1)}</b><small>CPU ms</small></div>${gpu}<span class="res">${st.res[0]}×${st.res[1]}</span></div>`;
  if (!hudMore) return h;
  h += `<div class="more">`;
  if (st.passes.length) {
    const max = Math.max(...st.passes.map(p => p[1]), 1e-3);
    h += `<h4>GPU passes</h4><table>`;
    for (const [l, ms] of st.passes) h += `<tr><td>${esc(l)}</td><td class="bar"><i style="width:${(100 * ms / max).toFixed(0)}%"></i></td><td>${ms.toFixed(3)}</td></tr>`;
    h += `<tr class="tot"><td>total</td><td></td><td>${st.gpuTotal.toFixed(3)}</td></tr></table>`;
  } else h += `<div class="note">GPU timestamps unavailable (WebGPU 'timestamp-query' not exposed)</div>`;
  h += `<h4>Cascades</h4><table><tr><th>#</th><th>spacing</th><th>dirs</th><th>probes</th><th>rays</th></tr>`;
  let tot = 0;
  st.cascades.forEach((c, i) => { tot += c.rays; h += `<tr><td>${i}</td><td>${c.s.toFixed(4)}</td><td>${c.dirs}</td><td>${c.probes}</td><td>${c.rays}</td></tr>`; });
  h += `<tr class="tot"><td>total</td><td></td><td></td><td></td><td>${tot}</td></tr></table>`;
  h += `<div class="note">rays per update · probe build ${Math.round(st.buildMs)} ms${st.fly ? ` · fly ${st.speed.toFixed(2)} m/s` : ''}</div>`;
  h += `<div class="note">${esc(st.name)}</div>`;
  if (st.controls.view !== 'rc') {
    const r = st.ref;
    h += `<h4>Reference</h4><div>${r.spp} spp · ${r.res[0]}×${r.res[1]} · ${r.paths} paths/frame</div>`;
    if (r.err) h += `<table><tr><td>spp</td><td>${r.err[4]}</td></tr><tr><td>relL1</td><td>${r.err[0].toFixed(4)}</td></tr>`
      + `<tr><td>MRE</td><td>${r.err[1].toFixed(4)}</td></tr><tr><td>MAE</td><td>${r.err[2].toFixed(4)}</td></tr>`
      + `<tr><td>RMSE</td><td>${r.err[3].toFixed(4)}</td></tr><tr><td>gradL1</td><td>${r.err[5].toFixed(4)}</td></tr>`
      + `<tr><td>ratio</td><td>${r.err[6].toFixed(3)}</td></tr></table>`;
  }
  return h + `</div>`;
}

// ---- run ----------------------------------------------------------------------------------------------------------
async function main() {
  const cat = JSON.parse(rc_catalog());
  let built = false;
  setInterval(() => {
    const s = rc_state(); if (!s) return;
    const st = JSON.parse(s);
    // the panel is built from the first state snapshot (so URL-given and scene-default values show correctly);
    // the status line clears itself once the shaders have compiled (web.rs compile_progress)
    if (!built) { built = true; cur = st.controls; buildSimple(cat, st); buildControls(cat, st); toCanvas(); }
    for (const f of syncs) f(st.controls);   // scripted changes show in the panel
    if (full && !hidden) $('hud').innerHTML = hudHtml(st);
  }, 250);
}

try {
  await init({ module_or_path: `./pkg/surface-rc_bg.wasm?v=${V}` });
} catch (e) {
  // winit's web event loop exits init() with an exception used for control flow; anything else is real
  if (!String(e).includes('Using exceptions for control flow')) {
    $('status').textContent = 'error: ' + e; $('status').classList.add('err');
    throw e;
  }
}
main();
