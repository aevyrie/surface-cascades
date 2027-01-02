// What a scene's first frame needs, asked for as the page opens, while the wasm still downloads, or as the scene is
// picked, while the renderer builds it on the CPU: the GPU device, the renderer's pipelines and the scene's files. web/record.mjs writes, per scene, the pipelines that the renderer will
// create (pkg/scenes/<scene>.json) and the scene's baked fields in one file (.fields); the renderer then asks for its
// device, pipelines and files as always, and gets these. Whatever it asks for that isn't here (other settings, a
// scene without a recording) is made or fetched then.

// ---- what the GPU has been given, for the message when it goes away -------------------------------------------------
const held = [0, 0];   // bytes of the buffers and of the textures made and not destroyed
function texBytes({ size, format, mipLevelCount = 1, sampleCount = 1 }) {
  const [w, h = 1, n = 1] = Symbol.iterator in size ? size : [size.width, size.height, size.depthOrArrayLayers];
  const packed = /^(bc|etc2|eac|astc)/.test(format) ? 8 : /^(rg11b10|rgb10a2|rgb9e5|depth24|depth32)/.test(format) ? 32 : 0;
  const [, c = 'r', bits = 8] = format.match(/^([a-z]+?)(\d+)/) ?? [];
  return w * h * n * sampleCount * (packed || (c === 'depth' ? 1 : c.length) * bits) / 8 * (mipLevelCount > 1 ? 4 / 3 : 1);
}
/// The compiles (finished, asked for; those under way, which a lost GPU may have ended just now, with their seconds; the last
/// few before them) and the memory asked for.
export function given() {
  const now = performance.now(), all = [...jobs.values()].filter(j => j.since), on = all.filter(j => !j.over || now - j.over < 300);
  const over = all.filter(j => !on.includes(j)).sort((a, b) => a.over - b.over), list = l => l.map(j => `${j.label} ${(((j.over || now) - j.since) / 1e3).toFixed(1)} s`).join(', ');
  return `shaders ${over.length} of ${jobs.size}, ${most} at a time` + (on.length ? `, compiling ${list(on)}` : '') + (over.length && over.length < jobs.size ? `, before that ${list(over.slice(-4))}` : '')
    + `; buffers ${Math.round(held[0] / 1e6)} MB, textures ${Math.round(held[1] / 1e6)} MB`;
}

// ---- pipelines by content ------------------------------------------------------------------------------------------
// A pipeline's key: everything its descriptor says, the objects in it (shader modules, layouts) by their own
// descriptors, which `remember` keeps. Two pipelines of one key are interchangeable (WebGPU compares bind group
// layouts by their entries).
const made = new WeakMap();   // shader module -> code; bind group layout -> its entries' JSON; pipeline layout -> those of its groups
const modules = new Map();    // a recorded pipeline's code -> its module, once made
export function remember(device) {
  const { createShaderModule, createBindGroupLayout, createPipelineLayout } = device;
  for (const [name, bytes, at] of [['createBuffer', d => d.size, 0], ['createTexture', texBytes, 1]]) {
    const make = device[name];
    if (!make) continue;   // (record.mjs's device)
    device[name] = function (d) {
      const o = make.call(this, d), n = bytes(d), { destroy } = o;
      held[at] += n;
      o.destroy = function () { if (o.destroy !== destroy) { held[at] -= n; o.destroy = destroy; } return destroy.call(this); };
      return o;
    };
  }
  device.createShaderModule = function (d) {
    const m = modules.get(d.code) ?? createShaderModule.call(this, d);
    if (modules.has(d.code)) modules.set(d.code, m);
    made.set(m, d.code);
    return m;
  };
  device.createBindGroupLayout = function (d) {
    const l = createBindGroupLayout.call(this, d);
    made.set(l, JSON.stringify([...d.entries]));
    return l;
  };
  device.createPipelineLayout = function (d) {
    const l = createPipelineLayout.call(this, d);
    made.set(l, [...d.bindGroupLayouts].map(g => (g ? made.get(g) : null)));
    return l;
  };
}
export function spec(desc) {
  const { module, entryPoint, constants } = desc.compute;
  return { label: desc.label, entry: entryPoint, constants: { ...constants }, groups: made.get(desc.layout), code: made.get(module) };
}
const codes = new Map();   // code -> its number, which stands for it in keys
export const key = ({ label, entry, constants, groups, code }) => {
  if (!codes.has(code)) codes.set(code, codes.size);
  return JSON.stringify([label, entry, constants, groups, codes.get(code)]);
};

// ---- compiling -----------------------------------------------------------------------------------------------------
// Slowest first (seconds each on Direct3D 12), so that none of them is left to compile alone at the end; before them
// the start view, which the first picture waits for.
const ORDER = ['start view', 'hit shade', 'view', 'direct light', 'light vis', 'cascade trace', 'direct light fill', 'reflections',
  'near trace', 'near trace glow', 'cascade resolve', 'cascade march', 'shadow marches', 'mover cascade', 'tile lights', 'direct light sum', 'near irradiance', 'mover link', 'near field', 'tile bounds', 'light vis scan', 'near filter'];
const LAST = ['near filter full', 'view from grids'];   // after all others: no picture waits for them (viewer.rs quick)
const rank = label => { const i = ORDER.indexOf(label); return LAST.includes(label) ? ORDER.length + 1 : i < 0 ? ORDER.length : i; };
const jobs = new Map();   // key -> {key, rank, load, asked, start, pipeline}: every pipeline asked for, kept for later scenes
const waiting = new Set();   // the jobs not started
let load = 0;   // the page's scene loads: a later one's pipelines go first
let running = 0, queued = false, taken = 0;
// Left alone, a browser compiles on all cores but one, and the page's own thread, which shares that one with the rest of
// the browser, hardly runs until the last is done. One core more is left free for it, so that the page answers and the
// start view moves meanwhile.
// Each compile under way takes memory in the browser's GPU process and its driver, which a phone stops for it: two at a time on
// touch devices. `compiles=n` in the URL: n.
const most = +new URLSearchParams(location.search).get('compiles') || (globalThis.matchMedia?.('(pointer:coarse)').matches ? 2 : Math.max(2, (navigator.hardwareConcurrency || 4) - 2));
/// `n` cores are for work that the scene's build waits for (textures.js): that many compiles fewer start meanwhile.
export function take(n) { taken = n; next(); }
// The browser's GPU process parses a pipeline's shader (up to 0.1 s) on the thread that draws, so while another scene is on
// the screen pipelines start one by one, each once the last one's shader is parsed and a few frames have passed.
const APART = 50;   // ms
let parsing = false, behind = false;   // whether another scene is on the screen
/// The other scene is gone (main.rs web_load): nothing is left to hold up.
globalThis.rcSceneGone = () => { behind = parsing = false; next(); };
function next() {
  queued = false;
  while (waiting.size && running < Math.max(1, most - taken) && !parsing) {
    const j = [...waiting].reduce((a, b) => (b.load - a.load || a.rank - b.rank) > 0 ? b : a);
    waiting.delete(j);
    running++;
    j.start().finally(() => { running--; next(); });
    if (behind && j.module) {
      parsing = true;
      const go = () => setTimeout(() => { parsing = false; next(); }, APART);
      j.module.getCompilationInfo().then(go, go);
    }
  }
}
/// The pipeline of key `k`, of the descriptor that `desc()` makes, compiled in its label's turn. `asked`: by the
/// renderer (else ahead of it).
export function compile(device, k, label, desc, asked) {
  let j = jobs.get(k);
  if (!j) {
    j = { key: k, label, rank: rank(label), asked: false };
    j.pipeline = new Promise((done, failed) => { j.start = async () => {
      j.since = performance.now();
      try {
        const d = desc();
        j.module = d.compute.module;
        done(await device.createComputePipelineAsync(d));
      } catch (e) { failed(e); }
      j.over = performance.now();
    }; });
    jobs.set(k, j);
    waiting.add(j);
    if (!queued) { queued = true; queueMicrotask(next); }   // when the task has asked for all of its own
  }
  j.load = load;
  j.asked ||= asked;
  return j.pipeline;
}
/// Drop the earlier loads' compiles that haven't started: all of them, or those the renderer hasn't asked for.
export function drop(all) {
  for (const j of waiting) if (j.load < load && (all || !j.asked)) { waiting.delete(j); jobs.delete(j.key); }
}

// ---- the device ----------------------------------------------------------------------------------------------------
const OPTIONS = { powerPreference: 'high-performance' };   // as bevy_render asks for its adapter
// every feature wgpu may ask for, where the adapter has it (wgpu webgpu.rs FEATURES_MAPPING)
const FEATURES = ['depth-clip-control', 'depth32float-stencil8', 'texture-compression-bc', 'texture-compression-bc-sliced-3d',
  'texture-compression-etc2', 'texture-compression-astc', 'texture-compression-astc-sliced-3d', 'timestamp-query',
  'indirect-first-instance', 'shader-f16', 'rg11b10ufloat-renderable', 'bgra8unorm-storage', 'float32-filterable',
  'float32-blendable', 'dual-source-blending', 'clip-distances'];
// the limits above WebGPU's defaults (main.rs device_limits)
const LIMITS = ['maxBufferSize', 'maxStorageBufferBindingSize'];

const fits = (device, { requiredFeatures = [], requiredLimits = {} }) => [...requiredFeatures].every(f => device.features.has(f))
  && Object.entries(requiredLimits).every(([k, v]) => v === undefined || (k.startsWith('min') ? device.limits[k] <= v : device.limits[k] >= v));

// the adapter the renderer will be given, and its device, made at once
let adapter = Promise.resolve(null);
let device = Promise.resolve(null);
let dropped = false;   // the renderer took another device
/// Whether the browser gives the page a GPU. After crashes of its GPU process it has WebGPU but refuses every page one.
export const hasGpu = () => adapter.then(a => !!a);
/// Runs `f` when the browser takes the GPU away (its GPU process stopped, say).
export const onGpuLost = f => { device.then(d => d?.lost).then(i => { if (i && i.reason !== 'destroyed') f(i); }); };
if (navigator.gpu) {
  const requestAdapter = GPU.prototype.requestAdapter;
  adapter = requestAdapter.call(navigator.gpu, OPTIONS).catch(() => null);
  device = adapter.then(a => a?.requestDevice({
    requiredFeatures: FEATURES.filter(f => a.features.has(f)),
    requiredLimits: Object.fromEntries(LIMITS.map(k => [k, a.limits[k]])),
  })).catch(() => null);
  // the first renderer to ask for its adapter and device gets these, if they are what it asks for
  let given = false;
  GPU.prototype.requestAdapter = async function (o = {}) {
    const a = given || o.powerPreference !== OPTIONS.powerPreference ? null : await adapter;
    if (!a) return requestAdapter.call(this, o);
    a.requestDevice = async d => {
      const early = given ? null : await device;
      given = true;
      if (early && fits(early, d)) return early;
      // another device: nothing made early belongs to it
      console.warn('the device made early is not the one the renderer needs');
      dropped = true;
      waiting.clear();
      jobs.clear();
      modules.clear();
      early?.destroy();
      return (await requestAdapter.call(this, o)).requestDevice(d);
    };
    return a;
  };
}

// ---- a scene's recording -------------------------------------------------------------------------------------------
/// Texts as runs of their distinct lines, which most of the pipelines' sources share: {lines, texts: [[from, count, ...]]}
export function packTexts(texts) {
  const at = new Map(), lines = [];
  return { lines, texts: texts.map(t => {
    const runs = [];
    for (const l of t.split('\n')) {
      let i = at.get(l);
      if (i === undefined) { i = lines.length; at.set(l, i); lines.push(l); }
      const n = runs.length;
      if (n && runs[n - 2] + runs[n - 1] === i) runs[n - 1]++; else runs.push(i, 1);
    }
    return runs;
  }) };
}
export function unpackTexts({ lines, texts }) {
  return texts.map(runs => {
    const out = [];
    for (let i = 0; i < runs.length; i += 2) for (let k = 0; k < runs[i + 1]; k++) out.push(lines[runs[i] + k]);
    return out.join('\n');
  });
}

/// Compile the pipelines of the recording at `url`.
async function compileEarly(url) {
  const mine = load;
  const [d, r] = await Promise.all([device, fetch(url).then(r => (r.ok ? r.json() : null))]);
  if (!d || !r || dropped || mine !== load) return;
  const texts = unpackTexts(r), groups = r.groups.map(g => (g === null ? null : d.createBindGroupLayout({ entries: JSON.parse(g) })));
  for (const code of texts) if (!modules.has(code)) modules.set(code, undefined);
  for (const p of r.pipes) {
    const code = texts[p.text];
    const c = compile(d, key({ ...p, groups: p.groups.map(i => r.groups[i]), code }), p.label, () => ({
      label: p.label,
      layout: d.createPipelineLayout({ bindGroupLayouts: p.groups.map(i => groups[i]) }),
      compute: { module: d.createShaderModule({ label: p.label, code }), entryPoint: p.entry, constants: p.constants },
    }), false);
    c.catch(() => {});   // the renderer that asks for it reports the error
  }
}

// ---- a scene's files -----------------------------------------------------------------------------------------------
// Files in one: a u32 (little endian) of the JSON's length, the JSON {path: length} padded to 4 bytes, their bytes.
const files = new Map();   // absolute URL -> the promise of its bytes, until they are asked for
const abs = u => new URL(u, document.baseURI).href;
const fetch1 = window.fetch.bind(window);
// A dropped connection is tried again, twice: a scene asks for up to a hundred files at once and needs them all.
const fetch0 = (u, o, tries = 2) => fetch1(u, o).catch(e => {
  if (!tries || e.name === 'AbortError' || (o?.method ?? u?.method ?? 'GET') !== 'GET') throw e;
  return new Promise(r => setTimeout(r, 300)).then(() => fetch0(u, o, tries - 1));
});
let leaving = new AbortController();   // ends the load's downloads
function fetchEarly(url) {
  const bytes = fetch0(url, { signal: leaving.signal }).then(r => (r.ok ? r.arrayBuffer() : Promise.reject()));
  bytes.catch(() => {});   // asked for again by whoever needs it
  files.set(abs(url), bytes);
}
let pack = null;   // [the URL its files start with, the promise of {URL: bytes}, the base their paths are relative to]
/// Fetch the files under `base`/`dir` that are packed in the one at `url` (their paths there are relative to `base`).
function fetchPack(url, base, dir) {
  const files = fetch0(url, { signal: leaving.signal }).then(r => (r.ok ? r.arrayBuffer() : Promise.reject())).then(buf => {
    const n = new DataView(buf).getUint32(0, true), out = new Map();
    let at = 4 + n;
    for (const [p, len] of Object.entries(JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n))))) {
      out.set(abs(`${base}/${p}`), new Uint8Array(buf, at, len));
      at += len;
    }
    return out;
  });
  files.catch(() => {});   // without it each file is fetched by itself
  pack = [abs(`${base}/${dir}`), files, abs(`${base}/`)];
}
/// What the pack holds at `path` (src/stored.rs; deflated), if anything: no request is made for it.
window.rcStored = async path => {
  if (window.rcStore || !pack) return undefined;
  const at = pack[2] + path, b = (await pack[1].catch(() => null))?.get(at);
  return b && new Uint8Array(await new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('deflate-raw'))).arrayBuffer());
};
/// The scene's start light (src/light.rs), once it is here: a start doesn't wait for it.
let light;
window.rcLight = () => light;
function fetchLight(url) {
  const { signal } = leaving;
  light = undefined;
  fetch0(url, { signal, priority: 'low' }).then(r => (r.ok ? new Response(r.body.pipeThrough(new DecompressionStream('deflate-raw'))).arrayBuffer() : null))
    .then(b => { if (b && !signal.aborted) light = new Uint8Array(b); }).catch(() => {});
}
window.fetch = async (u, o) => {
  const s = abs(String(u?.url ?? u)), { signal } = leaving;
  const early = files.get(s) ?? (pack && s.startsWith(pack[0]) ? pack[1].then(m => m.get(s)) : undefined);
  files.delete(s);
  const bytes = await early?.catch(() => { if (signal.aborted) throw signal.reason; });
  return bytes ? new Response(bytes) : fetch0(u, o);
};

/// Start loading a scene, in place of the one still loading: its glb (null: not to be fetched here), the recording's
/// fields for the files under `base`, and with `pipelines` the recording's pipelines. `recording`: its URL up to the
/// extension, and its query.
export function startScene(glb, base, recording, query, pipelines) {
  behind = ++load > 1;
  leaving.abort();
  leaving = new AbortController();
  files.clear();
  drop(false);
  if (glb) fetchEarly(glb);
  fetchPack(`${recording}.fields${query}`, base, 'assets/scenes/fields/');
  fetchLight(`${recording}.light${query}`);
  if (pipelines) compileEarly(`${recording}.json${query}`).catch(() => {});
}
