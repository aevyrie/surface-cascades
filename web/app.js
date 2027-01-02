// Control panel + timing HUD for the Bevy/WebGPU build.
// The page initialises the wasm once and passes it each scene to load (rc_load): the first starts the app, later ones
// replace the scene in the running app, without a page reload. The scene list comes from pkg/catalog.json
// (web/build.sh writes it from the wasm's rc_catalog), so it shows before any scene has loaded, and also when the
// renderer can't run.
// URL parameters are the setting names (scene, temporal, near, nearRays, view, debug, probes, ...); the Rust
// side reads them when the scene loads, and UI changes are written back so a reload keeps them. The page's own
// defaults come first (`<html data-args="scene=cornell">`, e.g. a hosted copy's starting scene), so the URL's
// parameters override them.
// The page's own parameter `ui` picks the mode: absent = minimal (scene and the main settings), `advanced` = full
// (every control and the timing HUD), `hidden` = canvas only. `ui=advanced,hidden` is hidden, returning to full.
// `last` beside them shows where the last visit stopped, if it didn't end by leaving (last.js), and loads nothing.
// `hitch` beside them records the late frames, `cost` what a frame takes with each setting (hitch.js).
// The UI has no keys (keys fly the camera), and every UI click hands the keyboard focus back to the canvas.
// The pkg is loaded with a build id in its URLs (web/build.sh writes pkg/build-id.txt), so a browser can never pair a
// cached old surface-rc.js with a new wasm (or the reverse), whatever cache headers the server sends.
import { gpuFrames, leaveScene, pipelineProgress } from './pipelines.js';
import { given, hasGpu, onGpuLost, startScene, take } from './early.js';
import { dropTextures, textureWasm } from './textures.js';
import { gpuWork, keep, lastVisit } from './last.js';

// `ui=hitch`, `ui=cost`: recorders of the scene's frames, in place before anything asks for one (hitch.js)
if ((new URLSearchParams(location.search).get('ui') ?? '').split(',').some(u => u === 'hitch' || u === 'cost')) await import('./hitch.js');

const BUILD = await fetch('./pkg/build-id.txt', { cache: 'no-store' }).then(r => r.ok ? r.text() : '').catch(() => '');
const V = encodeURIComponent(BUILD.trim() || String(Date.now()));

const $ = id => document.getElementById(id);
const canvas = $('bevy');
const root = document.documentElement;
const params = new URLSearchParams(location.search);
const defaults = new URLSearchParams(root.dataset.args || '');
let urlTimer = 0;
function setParam(k, v) {
  if (v == null) params.delete(k); else params.set(k, v);
  clearTimeout(urlTimer);
  // a sandboxed host frame may refuse history changes: the settings still apply, they just don't survive a reload
  urlTimer = setTimeout(() => { try { history.replaceState(null, '', '?' + params.toString()); } catch {} }, 100);
}
// the status line; web.rs writes it too (progress, cleared once the shaders have compiled, or an error)
function showStatus(text, err = false) {
  $('status').textContent = text;
  $('status').classList.toggle('err', err);
}
pipelineProgress((done, total) => showStatus(done < total ? `compiling shaders (${done} of ${total})...` : ''), m => showStatus('error: ' + m, true));

const cat = await fetch(`./pkg/catalog.json?v=${V}`).then(r => r.json()).catch(() => null);
if (!cat) showStatus('error: no scene list (pkg/catalog.json); is the build complete?', true);

// Why the renderer can't run here ('' when it can, as far as the page can tell: but for the GPU: load() asks for it)
const missing = !isSecureContext ? 'error: WebGPU needs a secure page (https or localhost), so the scene can\'t be shown.'
  : !navigator.gpu ? 'error: this browser has no WebGPU, so the scene can\'t be shown. A recent Chrome, Edge or Safari has it.'
  // (the smallest module with a vector instruction)
  : !WebAssembly.validate(new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11]))
    ? 'error: this browser\'s WebAssembly has no vector instructions (SIMD), so the scene can\'t be shown. A recent Chrome, Edge or Safari has them.' : '';

// A host that doesn't serve .glb files gets each scene as base64 in JSON (`<html data-glb-json>`; files made by
// web/glb_json.py): `<name>.glb.json` holds the base64 string, or {"parts": n} for a file split into
// `<name>.glb.<i>.json` parts. Requests for a .glb (the scene's fetch, Bevy's asset loader) get its bytes.
function glbFromJson() {
  const fetch0 = window.fetch.bind(window);
  const json = async u => {
    const r = await fetch0(u);
    if (!r.ok) throw new Error(`${u}: HTTP ${r.status}`);
    return r.json();
  };
  const bytes = b64 => {
    const s = atob(b64), out = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
    return out;
  };
  const glb = async url => {
    const head = await json(url + '.json');
    const parts = typeof head === 'string' ? [head]
      : await Promise.all(Array.from({ length: head.parts }, (_, i) => json(url.replace(/\.glb$/, `.glb.${i}.json`))));
    const bufs = parts.map(bytes);
    const all = new Uint8Array(bufs.reduce((n, b) => n + b.length, 0));
    let o = 0;
    for (const b of bufs) { all.set(b, o); o += b.length; }
    return new Response(all, { headers: { 'Content-Type': 'model/gltf-binary' } });
  };
  window.fetch = (u, o) => {
    const s = String(u?.url ?? u).split('?')[0];
    return s.endsWith('.glb') ? glb(s) : fetch0(u, o);
  };
}
if ('glbJson' in root.dataset) glbFromJson();

// ---- the wasm -------------------------------------------------------------------------------------------------------
let wasm = null;      // its exports, once initialised
let ready = null;     // the initialisation
const init = () => ready ??= (async () => {
  const js = new URL(`./pkg/surface-rc.js?v=${V}`, import.meta.url).href, url = `./pkg/surface-rc_bg.wasm?v=${V}`;
  // (streamed where the server gives the wasm its MIME type)
  const [g, module] = await Promise.all([import(js), WebAssembly.compileStreaming(fetch(url)).catch(async () => WebAssembly.compile(await (await fetch(url)).arrayBuffer()))]);
  await g.default({ module_or_path: module });
  textureWasm(js, module, take);
  wasm = g;
})();
const LAST = (params.get('ui') ?? '').split(',').includes('last');
// The parameters that leave the recorded pipelines the ones a scene needs, whatever their value: its own and the panel's settings.
const SAME = new Set(('scene ui cam room textures fullRes gi direct skip bounce light expo flare flareI flareBlades flareFireflies taa motionBlur lod lodPx '
  + 'lodHit shadowQuality contactDetail giQuality history temporal near nearRays movers freezeCascades freeze diff diffScale split '
  + 'probes probeAge hud clipMB rainbow compiles').split(' '));
// The others change the view's shaders (the slowest to compile: the recorded ones would only delay them) unless they are as recorded.
const RECORDED = { refl: 'high', debug: '', primary: 'exact', view: 'rc' };
// the scene's file, its baked fields, and its pipelines unless a parameter may change them (early.js), ahead of load()
function early() {
  const key = params.get('scene') ?? defaults.get('scene') ?? cat?.default;
  const file = (cat?.scenes.find(s => s[0] === key)?.[2] ?? '').split('#')[0];
  const base = root.dataset.assetBase ?? '';
  if (file.endsWith('.glb')) {
    startScene('glbJson' in root.dataset ? null : `${base}/${file}`, base, `./pkg/scenes/${key}`, `?v=${V}`,
      [...params, ...defaults].every(([k, v]) => SAME.has(k) || RECORDED[k] === v));
  }
}
// the wasm downloads and compiles while the browser finds the GPU (its first time takes seconds); load() reports a failure
if (!missing && !LAST) {
  init().catch(() => {});
  early();
}
// A phone starts at the Low preset: the page's defaults and the URL, where a choice made in the panel goes, override it.
// The brick cache keeps to 128 MB (clipMB) on it and on any other touch device, whose memory the page shares.
const TOUCH = matchMedia('(pointer:coarse)').matches;
const PHONE = TOUCH && Math.min(screen.width, screen.height) <= 500;
let loadN = -1;       // the latest load's number: its scene's state (`load`) is the one the panel shows
// the setting goes to the renderer and the URL; the wasm export takes strings only
const set = (k, v) => { wasm?.rc_set(String(k), String(v)); setParam(k, v); };
// scripting / web/shot.mjs: the wasm exports. Frames are timed on the GPU while the timing HUD shows, or as a script says (rc.timed: true or
// false, until null); rc.state() has no GPU times and rc.marks() no frames of others
let timed = null;
window.rc = { set: (k, v) => wasm?.rc_set(String(k), String(v)), state: () => wasm?.rc_state() ?? '', catalog: () => JSON.stringify(cat), timed: on => { timed = on; }, marks: () => wasm?.rc_marks() ?? [], cpu: () => wasm?.rc_cpu() ?? '[]', quality: () => QUALITY,
  // whether the scene picked last is on the screen, lit: not the one before it, nor its own G-buffer while pipelines compile
  lit: () => { const s = wasm?.rc_state(); if (!s) return false; const { load, lit } = JSON.parse(s); return load === loadN && lit; } };

const NO_GPU = 'error: the browser gives this page no GPU. Browsers turn it off after their graphics process has crashed: quit the browser completely (Cmd+Q on a Mac) and open it again.';
// what the page is at, for the message of a lost GPU and for the next visit (`ui=last`: last.js)
const standing = () => [`build ${V}`, `scene ${params.get('scene') ?? defaults.get('scene') ?? cat?.default}`, `${(performance.now() / 1e3).toFixed(0)} s after opening`, window.rcStarting ? 'starting' : window.rcCompiling ? 'compiling' : 'running', $('status').classList.contains('err') ? '' : $('status').textContent,
  given(), gpuFrames(), gpuWork(), `${canvas.width}x${canvas.height}`, `memory ${navigator.deviceMemory ?? '?'} GB`].filter(Boolean).join('; ');
if (!LAST) keep(standing);
// (after what the renderer says of it as it stops)
onGpuLost(i => {
  const at = [standing(), i.message].filter(Boolean).join('; ');
  console.error(at);
  setTimeout(showStatus, 500, `error: the browser's graphics process stopped. Reload the page; if that doesn't help, quit the browser completely and open it again. (${at})`, true);
});

// Load the scene of the current parameters: the page's defaults, then the URL's (but `ui` and `compiles`, which are the page's).
async function load() {
  resetPanel();
  if (LAST) { showStatus(lastVisit()); return; }
  if (missing) { showStatus(missing, true); return; }
  // after an error the renderer may have stopped (a panic ends the instance): a fresh page loads the scene
  if (wasm && $('status').classList.contains('err')) { location.search = params.toString(); return; }
  try { await init(); } catch (e) { showStatus('error: ' + e, true); return; }
  // (finding the GPU can take seconds the first time, which the scene's start needn't wait for)
  if (!await Promise.race([hasGpu(), new Promise(f => setTimeout(f, 1000, true))])) { showStatus(NO_GPU, true); return; }
  const q = new URLSearchParams(params); q.delete('ui'); q.delete('compiles');
  loadN = wasm.rc_load([PHONE ? new URLSearchParams(QUALITY.low).toString() : TOUCH ? 'clipMB=128' : '', root.dataset.args || '', q.toString()].filter(Boolean).join('&'));
}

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
// The scene list, from the catalog: always there, whatever the renderer is doing. Picking a scene loads it in the
// running app and keeps it in the URL.
// The third-party model that a scene shows, where its licence asks for the credit: title, author, source, what
// is changed in it, and the licence if it isn't CC BY 4.0, with what it forbids (assets/third_party/*/CREDITS.txt). A scene's night variant shows the same model.
const ROBOT = ['Robot RoCKet', 'TeKen_art30', 'https://sketchfab.com/3d-models/robot-rocket-f04d70f5a38943098da45f76e7ebb238', 'mesh simplified, unused bones removed, glow 10 times stronger, scaled, placed in this scene'];
const CREDITS = {
  street: ['Stylized Little Japanese Town Street', 'Michał Solarek', 'https://sketchfab.com/3d-models/stylized-little-japanese-town-street-200fc33b8a2b4da98e71590feeb255a8', 'rescaled, materials simplified, lights and cameras added'],
  inn: ['Fantasy Game Inn', 'sirsaugsage', 'https://sketchfab.com/3d-models/fantasy-game-inn-192bf30a7e28425ab385aef19769d4b0', 'rescaled, material made lit, lights and cameras added'],
  tokyo: ['Littlest Tokyo', 'Glen Fox', 'https://sketchfab.com/models/94b24a60dc1b48248de50bf087c0f042', 'rescaled, outlines and glow cards removed, animation regrouped, lights and cameras added'],
  picapica: ['PICA PICA Assets', 'SEED, Electronic Arts', 'https://github.com/SEED-EA/pica-pica-assets', 'rescaled, clear coat and transparency removed, robot animated and its eyes made to glow, a sun, a sky and cameras added', ['CC BY-NC 4.0', 'https://creativecommons.org/licenses/by-nc/4.0/', ' (not for commercial use)']],
  character: ROBOT, zoo: ROBOT,
};
function credit(key) {
  const c = CREDITS[key.replace(/-night$/, '')];
  if (!c) return $('credit').replaceChildren();
  const link = (text, href) => { const a = el('a', null, text); a.href = href; a.target = '_blank'; a.rel = 'noopener'; return a; };
  const [licence, url, note = ''] = c[4] ?? ['CC BY 4.0', 'https://creativecommons.org/licenses/by/4.0/'];
  $('credit').replaceChildren('Model: ', link(`“${c[0]}”`, c[2]), ` by ${c[1]}, `, link(licence, url), `${note}. Changed: ${c[3]}.`);
}
function sceneRow() {
  if (!cat) return;
  const key = params.get('scene') || defaults.get('scene') || cat.default;
  const opts = cat.scenes.map(([k, n]) => [k, n]);
  if (!opts.some(o => o[0] === key)) opts.push([key, key]);   // a .glb path or a hidden scene
  into = $('scene');
  credit(key);
  row('Scene', null, selectEl(opts, key, v => {
    params.delete('cam'); params.delete('room');
    setParam('scene', v);
    credit(v);
    leaveScene();
    dropTextures();
    early();
    load();
  }));
}
const roomRow = st => { if (st.rooms && st.rooms.length) choice('Room', 'room', st.rooms.map(r => [r, r]), 'Camera preset of the scene'); };
function cameraRow() {
  const reset = el('button', 'icon-btn'); reset.type = 'button'; reset.title = 'Reset the camera';
  reset.innerHTML = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/></svg>';
  reset.onclick = () => { wasm?.rc_set('camReset', '1'); setParam('cam', null); };
  row('Camera', null, segmented([['walk', 'Walk'], ['fly', 'Fly'], ['orbit', 'Orbit']], c => c.cam, v => { set('cam', v); if (v === 'walk') lookAround(); }), reset);
}

// Quality presets: settings that trade GPU cost for quality. The control shows the preset the current settings match
// ('Custom' when none does; it is shown, not offered).
const QUALITY = {
  low: { lodPx: 6, nearRays: 4, giQuality: 'low', shadowQuality: 'low', contactDetail: 'medium', clipMB: 128 },
  high: { lodPx: 6, nearRays: 4, giQuality: 'high', shadowQuality: 'high', contactDetail: 'high', clipMB: TOUCH ? 128 : 'auto' },
};
const qualityOf = c => Object.keys(QUALITY).find(q => Object.entries(QUALITY[q]).every(([k, v]) => String(c[k]) === String(v))) || 'custom';
function qualityRow() {
  const g = segmented([['low', 'Low'], ['high', 'High'], ['custom', 'Custom']], qualityOf, v => {
    if (QUALITY[v]) for (const [k, x] of Object.entries(QUALITY[v])) set(k, x);
  });
  const custom = g.lastChild; custom.classList.add('ghost');
  const showCustom = c => { custom.hidden = qualityOf(c) !== 'custom'; };
  showCustom(cur); syncs.push(showCustom);
  row('Quality', 'Presets of the LOD footprint, near-field rays, contact detail, shadow quality, GI quality and the geometry cache', g);
}

const RES_HINT = 'Draws every pixel of this screen instead of every page pixel: sharper, and slower by about as much as there are more of them';
// shown where the screen has more pixels than the page
function resRow() { if (devicePixelRatio > 1.01) toggle('Full resolution', 'fullRes', RES_HINT); }
// the zoo has the wall
function rainbowRow(st) { if ((st.rooms ?? []).some(r => /^2\.1/.test(r))) toggle('LED wall (room 2.1)', 'rainbow', 'A wall of light whose colour keeps changing: how fast the bounced light follows it'); }
const TEX_HINT = 'Off: flat materials, each its texture\'s mean colour (the albedo the GI uses either way)';
// Minimal panel: scene, camera, GI and textures on/off and the quality preset.
function buildSimple(cat, st) {
  into = $('simple');
  roomRow(st);
  cameraRow();
  toggle('Global illumination', 'gi', 'Off: direct light and emission only');
  toggle('Textures', 'textures', TEX_HINT);
  qualityRow();
  resRow();
  rainbowRow(st);
}

// Full panel: every control, grouped.
function buildControls(cat, st) {
  section('View', true, () => {
    roomRow(st);
    cameraRow();
    toggle('Textures', 'textures', TEX_HINT);
  });
  section('Lighting', true, () => {
    toggle('Global illumination', 'gi', 'Off: direct light and emission only');
    toggle('Direct light', 'direct');
    toggle('Bounce lighting', 'bounce');
    toggle('Moving objects and lights', 'light');
    rainbowRow(st);
    choice('Reflections', 'refl', [['high', 'High'], ['medium', 'Medium'], ['off', 'Off']], 'Traced reflections on low-roughness surfaces. Medium: cheaper; glossy reflections a little sharper or blurrier than their roughness');
    range('Exposure', 'expo', 0.1, 6, 0.05, v => v.toFixed(2));
    toggle('Lens glare', 'flare', 'Starburst and halo of a camera lens around bright lights');
    range('Glare strength', 'flareI', 0, 4, 0.05, v => v.toFixed(2), '1: as much light as a real lens at f/8 diffracts');
    range('Iris blades', 'flareBlades', 2, 9, 1, v => v < 3 ? 'round' : v, 'The starburst has one spike per blade (two for an even count)');
    toggle('Glare firefly clamp', 'flareFireflies', 'Lone bright pixels spread no more glare than their neighbours, so flickering highlights don\'t make flickering glare. For viewing with TAA off, which otherwise averages them out');
  });
  section('Quality', true, () => {
    qualityRow();
    resRow();
    toggle('Temporal antialiasing', 'taa');
    toggle('Motion blur', 'motionBlur', 'Moving things and camera turns blur along their path, as in a photo. Needs temporal antialiasing');
    toggle('Camera-relative LOD', 'lod');
    range('LOD footprint', 'lodPx', 2, 24, 0.5, v => v.toFixed(1) + ' px');
    choice('LOD hit bounce', 'lodHit', [['lod', 'Finest active level'], ['c0', 'Cascade 0 (stale far)']]);
    choice('Shadow quality', 'shadowQuality', [['high', 'High'], ['low', 'Low'], ['reference', 'Reference']], 'Direct-light shadows are traced on a pixel grid (high: 1 pixel in 16, low: 1 in 64; reference: every pixel), the other pixels taking their grid neighbours\' on the same surface; along sharp shadow edges every pixel is traced.');
    choice('Contact detail', 'contactDetail', [['high', 'High'], ['medium', 'Medium']], 'Points per frame at which nearby geometry is traced for contact shadows. Medium: fewer, and softer contact shadows.');
    choice('GI quality', 'giQuality', [['high', 'High'], ['medium', 'Medium'], ['low', 'Low']], 'Lower GI quality: cheaper per frame, same final lighting, but lighting takes longer to catch up after lights or objects change.');
  });
  section('Cascades &amp; near field', false, () => {
    toggle('Temporal reuse', 'history', 'Off: every frame from scratch (no cascade blend)');
    range('Cascade blend', 'temporal', 0, 0.98, 0.01, v => v.toFixed(2));
    choice('Near field', 'near', [['0', 'Probes only'], ['1', 'Pixel trace (cascade −1)'], ['2', 'SDF AO × probes']]);
    range('Near rays', 'nearRays', 1, 16, 1, v => v + ' rays');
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

const HINT = matchMedia('(pointer:coarse)').matches ? {
  walk: 'Left stick walks · right stick or a drag looks · the ball shoots a light',
  fly: 'Left stick flies · right stick or a drag looks · the ball shoots a light',
  orbit: 'Drag to orbit · pinch to zoom · left stick moves · the ball shoots a light',
} : {
  walk: 'Click, then the mouse looks · a click or F shoots a light · Esc frees it · WASD to walk · Shift runs · Space jumps',
  fly: 'Drag to look · WASD to fly · Q/E down/up · Shift ×4 · wheel sets speed · F shoots a light',
  orbit: 'Drag to orbit · wheel or pinch to zoom · F shoots a light',
};
const hint = c => { $('hint').textContent = HINT[c.cam] || ''; };
// The per-scene controls are built from the scene's first state snapshot (so URL-given and scene-default values show
// correctly), and go with it.
let built = false;
function resetPanel() {
  built = false;
  $('simple').replaceChildren();
  $('controls').replaceChildren();
  $('hud').replaceChildren();
  $('hint').textContent = '';
  syncs.length = 0;
  syncs.push(hint, followCamera);
}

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
// full screen, the page with its controls; no button where the browser has none for pages (iPhones)
if (document.fullscreenEnabled) {
  const b = $('fullscreen'), icon = b.querySelector('path');
  const show = () => {
    const on = !!document.fullscreenElement;
    icon.setAttribute('d', on ? 'M9 3v6H3M15 3v6h6M9 21v-6H3M15 21v-6h6' : 'M3 9V3h6M21 9V3h-6M3 15v6h6M21 15v6h-6');
    b.title = on ? 'Leave full screen' : 'Full screen'; b.setAttribute('aria-label', b.title);
  };
  b.onclick = async () => {
    try { await (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen({ navigationUI: 'hide' })); } catch { /* the browser refused */ }
    canvas.focus();   // (or Space would press the button again)
  };
  document.addEventListener('fullscreenchange', show);
  show(); b.hidden = false;
}
for (const ev of ['pointermove', 'pointerdown']) addEventListener(ev, wake, { passive: true });
// small screens start with the panel as a pill and the HUD as its headline
const small = matchMedia('(max-width: 640px)').matches;
if (small) $('ui').classList.add('collapsed');
applyUi();

// ---- mouse look ---------------------------------------------------------------------------------------------------
// On foot the mouse turns the view with no button held (viewer.rs orbit). Browsers capture it only on a click or a key:
// a click on the view, the Walk button, or the first step. Once freed (Esc), only a click or the button captures it again.
let onFoot = false, freed = false;
const captured = () => document.pointerLockElement === canvas;
async function lookAround() {
  if (TOUCH || captured()) return;
  try { await canvas.requestPointerLock(); } catch { /* the browser refused: dragging still looks */ }
}
// A glowing ball along the view (orb.rs): a click once the mouse is captured, F with any camera, a button on touch devices.
const shoot = () => { try { wasm?.rc_set('shoot', '1'); } catch { /* the instance has stopped */ } };
canvas.addEventListener('click', e => {
  if (!onFoot || e.pointerType === 'touch') return;
  if (captured()) shoot(); else lookAround();
});
addEventListener('keydown', e => {
  if (e.repeat || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.code === 'KeyF') shoot();
  if (onFoot && !freed && /^Key[WASD]$/.test(e.code)) lookAround();
});
document.addEventListener('pointerlockchange', () => {
  if (!captured()) freed = true;
  try { wasm?.rc_set('mouseLook', captured() ? '1' : '0'); } catch { /* the instance has stopped */ }
});
// (split view: the mouse drags the divider)
const followCamera = c => { onFoot = c.cam === 'walk' && c.view !== 'split'; if (!onFoot && captured()) document.exitPointerLock(); };

// ---- thumbsticks (touch devices) ----------------------------------------------------------------------------------
// The left one flies, the right one looks (viewer.rs orbit). Each follows the finger that landed on it until that lifts.
if (TOUCH) {
  document.body.classList.add('touch');
  const at = [0, 0, 0, 0];   // right and down of the left one, then of the right one, -1..1
  const send = () => { try { wasm?.rc_set('sticks', at.map(v => v.toFixed(3)).join()); } catch { /* the instance has stopped */ } };
  ['move', 'look'].forEach((name, i) => {
    const pad = el('div', `pad ui ${name}`), knob = el('i'); pad.append(knob); document.body.append(pad);
    let id = null;
    const put = (x, y) => {
      at[2 * i] = x; at[2 * i + 1] = y; send();
      const w = pad.offsetWidth; knob.style.transform = `translate(${x * .264 * w}px,${y * .264 * w}px)`;
    };
    const follow = e => {
      if (e.pointerId !== id) return;
      const r = pad.getBoundingClientRect(), reach = .32 * r.width;
      const x = (e.clientX - r.left - r.width / 2) / reach, y = (e.clientY - r.top - r.height / 2) / reach;
      const l = Math.max(1, Math.hypot(x, y)); put(x / l, y / l);
    };
    const end = e => { if (e.pointerId === id) { id = null; pad.classList.remove('on'); put(0, 0); } };
    pad.addEventListener('pointerdown', e => {
      e.preventDefault(); if (id !== null) return;
      id = e.pointerId; pad.setPointerCapture(id); pad.classList.add('on'); follow(e);
    });
    pad.addEventListener('pointermove', follow);
    for (const ev of ['pointerup', 'pointercancel', 'lostpointercapture']) pad.addEventListener(ev, end);
    pad.addEventListener('contextmenu', e => e.preventDefault());
    // (a page put away mid-push may never hear of the finger lifting)
    document.addEventListener('visibilitychange', () => { if (document.hidden && id !== null) end({ pointerId: id }); });
  });
  // the glowing ball: on pointerdown, so that it also works with both thumbs on the sticks
  const ball = el('button', 'shoot ui'); ball.type = 'button'; ball.setAttribute('aria-label', 'Shoot a light');
  ball.addEventListener('pointerdown', e => { e.preventDefault(); shoot(); });
  ball.addEventListener('click', e => { if (e.detail === 0) shoot(); });   // (a screen reader's)
  ball.addEventListener('contextmenu', e => e.preventDefault());
  document.body.append(ball);
}

// ---- HUD ----------------------------------------------------------------------------------------------------------
let hudMore = !small;
$('hud').onclick = () => { hudMore = !hudMore; };
const esc = s => String(s).replace(/[&<>"]/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]);
function hudHtml(st) {
  const gpu = st.passes.length ? `<div><b>${st.gpuFrame.toFixed(2)}</b><small>GPU ms</small></div>` : '';
  // the page's one thread: the app's update, extraction and rendering (perf.rs), without the browser's own work
  const cpu = Object.fromEntries(st.cpu), cpuMs = (cpu.main ?? 0) + (cpu.sync ?? 0) + (cpu.render ?? 0);
  let h = `<div class="stats"><div><b>${st.fps.toFixed(0)}</b><small>fps</small></div>`
    + `<div><b>${cpuMs.toFixed(1)}</b><small>CPU ms</small></div>${gpu}<span class="res">${st.res[0]}×${st.res[1]}</span></div>`;
  if (!hudMore) return h;
  h += `<div class="more">`;
  if (st.passes.length) {
    const max = Math.max(...st.passes.map(p => p[1]), 1e-3);
    h += `<h4>GPU passes</h4><table>`;
    for (const [l, ms] of st.passes) h += `<tr><td>${esc(l)}</td><td class="bar"><i style="width:${(100 * ms / max).toFixed(0)}%"></i></td><td>${ms.toFixed(3)}</td></tr>`;
    h += `<tr class="tot"><td>total</td><td></td><td>${st.gpuTotal.toFixed(3)}</td></tr>`
      + `<tr class="tot"><td>whole frame</td><td></td><td>${st.gpuFrame.toFixed(3)}</td></tr></table>`;
  } else if (!st.timer) h += `<div class="note">GPU timestamps unavailable (WebGPU 'timestamp-query' not exposed)</div>`;
  h += `<h4>CPU</h4><table>`;
  for (const [l, ms] of st.cpu) h += `<tr><td>${esc(l)}</td><td class="bar"><i style="width:${Math.min(100, 100 * ms / Math.max(cpuMs, 1e-3)).toFixed(0)}%"></i></td><td>${ms.toFixed(3)}</td></tr>`;
  h += `</table>`;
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
const poll = setInterval(() => {
  if (!wasm) return;
  let s;
  try { wasm.rc_timed(timed ?? (full && !hidden)); s = wasm.rc_state(); } catch { clearInterval(poll); return; }   // the instance has stopped (a panic)
  if (!s) return;
  const st = JSON.parse(s);
  if (st.load !== loadN) return;   // the previous scene, still running while the next one's files are fetched
  if (!built) { built = true; cur = st.controls; buildSimple(cat, st); buildControls(cat, st); toCanvas(); }
  for (const f of syncs) f(st.controls);   // scripted changes show in the panel
  if (full && !hidden) $('hud').innerHTML = hudHtml(st);
  // the minimal mode's counter (the full one's is the HUD's headline)
  $('fps').innerHTML = st.fps > 0 ? `<b>${st.fps.toFixed(0)}</b> fps · ${(1000 / st.fps).toFixed(1)} ms` : '';
}, 250);

sceneRow();
if (cat) load();
