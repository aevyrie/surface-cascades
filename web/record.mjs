// Record what each scene's first frame needs, for the page to ask for as it opens (early.js):
//   node web/record.mjs <site> [scene ...]      the scenes of <site>/pkg/catalog.json, or those named
// Writes <site>/pkg/scenes/<scene>.json, the compute pipelines the renderer creates for the scene, and .fields, its
// baked fields and what its start computes (src/stored.rs) in one file. The wasm builds the scene as in the browser and creates its passes (web.rs rc_record) on a
// stand-in for WebGPU that keeps the pipelines' descriptors; no GPU is used. A scene that can't be recorded (its
// baked fields missing, say) is an error, so that no site goes out without it: the page works without a recording, but starts slowly.
import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { availableParallelism } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { deflateRawSync } from 'node:zlib';

const [site, ...names] = [resolve(process.argv[2]), ...process.argv.slice(3)];
if (process.env.RECORD_SCENE) await record(process.env.RECORD_SCENE);
else {
  const scenes = names.length ? names : JSON.parse(readFileSync(join(site, 'pkg/catalog.json'))).scenes.map(s => s[0]);
  mkdirSync(join(site, 'pkg/scenes'), { recursive: true });
  // a process per scene, as an instance of the wasm holds one; a few at a time
  const next = async () => {
    for (let scene; (scene = scenes.shift());) {
      const env = { ...process.env, RECORD_SCENE: scene };
      const code = await new Promise(done => spawn(process.execPath, [fileURLToPath(import.meta.url), site], { env, stdio: 'inherit' })
        .on('close', done).on('error', done));
      if (code !== 0) { console.error(`ERROR: scene '${scene}' not recorded`); process.exitCode = 1; }
    }
  };
  await Promise.all(Array.from({ length: Math.min(4, availableParallelism()) }, next));
}

async function record(scene) {
  const t0 = performance.now();
  // the browser, as far as the scene build and the passes use it
  const fields = {}, never = new Promise(() => {});
  globalThis.Window = class Window {};
  Object.setPrototypeOf(globalThis, Window.prototype);
  globalThis.window = globalThis.self = globalThis;
  globalThis.location = { href: 'http://site/' };
  globalThis.document = { baseURI: 'http://site/', getElementById: () => null, documentElement: { getAttribute: n => (n === 'data-asset-base' ? '.' : null) } };
  globalThis.fetch = async url => {
    const path = String(url).replace(/^\.\//, ''), file = join(site, path);
    if (!existsSync(file)) return new Response(null, { status: 404 });
    const bytes = readFileSync(file);
    if (path.startsWith('assets/scenes/fields/')) fields[path] = bytes;
    return new Response(bytes);
  };
  // what the scene's start computes goes with its fields (src/stored.rs)
  let stored = 0;
  globalThis.rcStore = (path, bytes) => { fields[path] = deflateRawSync(bytes, { level: 9, memLevel: 9 }); stored++; };
  const limits = { maxTextureDimension1D: 8192, maxTextureDimension2D: 8192, maxTextureDimension3D: 2048, maxTextureArrayLayers: 256,
    maxBindGroups: 4, maxBindGroupsPlusVertexBuffers: 24, maxBindingsPerBindGroup: 1000, maxDynamicUniformBuffersPerPipelineLayout: 8,
    maxDynamicStorageBuffersPerPipelineLayout: 4, maxSampledTexturesPerShaderStage: 16, maxSamplersPerShaderStage: 16,
    maxStorageBuffersPerShaderStage: 8, maxStorageTexturesPerShaderStage: 4, maxUniformBuffersPerShaderStage: 12,
    maxUniformBufferBindingSize: 65536, maxStorageBufferBindingSize: 2 ** 31, minUniformBufferOffsetAlignment: 256,
    minStorageBufferOffsetAlignment: 256, maxVertexBuffers: 8, maxBufferSize: 2 ** 31, maxVertexAttributes: 16,
    maxVertexBufferArrayStride: 2048, maxInterStageShaderVariables: 16, maxColorAttachments: 8, maxColorAttachmentBytesPerSample: 32,
    maxComputeWorkgroupStorageSize: 16384, maxComputeInvocationsPerWorkgroup: 256, maxComputeWorkgroupSizeX: 256,
    maxComputeWorkgroupSizeY: 256, maxComputeWorkgroupSizeZ: 64, maxComputeWorkgroupsPerDimension: 65535 };
  const info = { vendor: '', architecture: '', device: '', description: '', subgroupMinSize: 4, subgroupMaxSize: 128 };
  const pipes = [];
  // any other method does nothing and returns another such object
  const thing = own => new Proxy(own, { get: (o, k) => (k in o ? o[k] : k === 'then' ? undefined : typeof k === 'symbol' ? undefined : () => thing({})) });
  const { packTexts, remember, spec } = await import('./early.js');
  const device = {
    limits, features: new Set(), adapterInfo: info, lost: never, queue: thing({}),
    createBuffer: d => { const b = d.mappedAtCreation ? new ArrayBuffer(d.size) : null; return thing({ size: d.size, usage: d.usage, getMappedRange: (at = 0, n) => (at === 0 && (n === undefined || n === b.byteLength) ? b : b.slice(at, at + n)) }); },
    createShaderModule: () => ({}), createBindGroupLayout: () => ({}), createPipelineLayout: () => ({}),
    createComputePipeline: d => { pipes.push(spec(d)); return thing({}); },
    popErrorScope: async () => null,
  };
  remember(device);
  const adapter = { limits, features: new Set(), info, requestDevice: async () => thing(device) };
  Object.defineProperty(globalThis, 'navigator', { value: { gpu: { requestAdapter: async () => adapter, wgslLanguageFeatures: new Set(), getPreferredCanvasFormat: () => 'bgra8unorm' } } });

  console.log = () => {};
  const { default: init, rc_record } = await import(pathToFileURL(join(site, 'pkg/surface-rc.js')));
  await init({ module_or_path: readFileSync(join(site, 'pkg/surface-rc_bg.wasm')) });
  // its start light (src/light.rs), where one is baked
  let light = Buffer.alloc(0);
  globalThis.rcLight = path => { if (existsSync(join(site, path))) light = deflateRawSync(readFileSync(join(site, path)), { level: 9, memLevel: 9 }); };
  await rc_record(`scene=${scene}`);

  // each distinct source and bind group layout once
  const index = (all, v) => { const i = all.indexOf(v); return i < 0 ? all.push(v) - 1 : i; };
  const texts = [], groups = [];
  const list = pipes.map(p => ({ label: p.label, entry: p.entry, constants: p.constants, groups: p.groups.map(g => index(groups, g)), text: index(texts, p.code) }));
  const out = join(site, 'pkg/scenes', scene);
  writeFileSync(`${out}.json`, JSON.stringify({ pipes: list, groups, ...packTexts(texts) }));
  const head = Buffer.from(JSON.stringify(Object.fromEntries(Object.entries(fields).map(([p, b]) => [p, b.length]))));
  const n = Buffer.alloc(4); n.writeUInt32LE(head.length);
  writeFileSync(`${out}.light`, light);
  writeFileSync(`${out}.fields`, Buffer.concat([n, head, ...Object.values(fields)]));
  console.info(`${scene}: ${list.length} pipelines of ${texts.length} sources, ${Object.keys(fields).length - stored} fields, ${stored} stored results, ${light.length} B of light; ${((performance.now() - t0) / 1e3).toFixed(1)} s`);
  process.exit(0);
}
