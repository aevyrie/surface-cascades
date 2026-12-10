// Small WebGPU helpers shared by every module (the WebGPU counterpart of proto/gl.js).
//
// Binding convention (replaces WebGL texture units): every pass that shades or traces the scene uses the shared
// "world" bind group, @group(0):
//   0      uniform Frame        main.js / scene.uniforms(state)  (lights + scene parameters, see scenes/common.js)
//   1..4   sdf.js               1 texture_3d<f32> volume (or clipmap), 2 linear sampler, 3 storage mesh material table
//                               (+ field data), 4 uniform; 10 field brick pool (texture_3d), 11 uniform SdfX (fields,
//                               clip levels, mesh movers), see sdf.js / mesh/fields.js
//   5..9   solver.js            5 cell->probe index, 6 probes (pos,nrm), 7 per-probe irradiance/SH,
//                               8 merged radiance (all levels), 9 uniform level table + frame settings
// Pass-specific resources go in @group(1).

export const MAXLV = 8;

export async function createGPU(canvas) {
  if (!('gpu' in navigator)) throw new Error('WebGPU not available in this browser (navigator.gpu missing)');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('WebGPU: no adapter');
  const want = ['timestamp-query', 'float32-filterable', 'texture-formats-tier1'];
  const requiredFeatures = want.filter(f => adapter.features.has(f));
  const L = adapter.limits, requiredLimits = {};
  for (const k of ['maxStorageBufferBindingSize', 'maxBufferSize', 'maxStorageBuffersPerShaderStage', 'maxComputeWorkgroupsPerDimension',
    'maxTextureDimension3D', 'maxTextureDimension2D', 'maxComputeInvocationsPerWorkgroup', 'maxComputeWorkgroupSizeX',
    'maxStorageBuffersInFragmentStage', 'maxStorageBuffersInVertexStage'])
    if (k in L && L[k]) requiredLimits[k] = L[k];
  let device;
  try { device = await adapter.requestDevice({ requiredFeatures, requiredLimits }); }
  catch (e) {   // older implementations reject unknown limit names
    for (const k of ['maxStorageBuffersInFragmentStage', 'maxStorageBuffersInVertexStage']) delete requiredLimits[k];
    device = await adapter.requestDevice({ requiredFeatures, requiredLimits });
  }
  device.lost.then(i => console.error('WebGPU device lost:', i.reason, i.message));
  // Release the device on navigation: re-navigating a tab with a live device can stall the next requestAdapter().
  addEventListener('pagehide', () => { try { device.destroy(); } catch {} });
  const errors = [];
  device.addEventListener('uncapturederror', e => { errors.push(e.error.message); console.error('WebGPU:', e.error.message); });
  let ctx = null, format = navigator.gpu.getPreferredCanvasFormat();
  if (canvas) {
    ctx = canvas.getContext('webgpu');
    ctx.configure({ device, format, alphaMode: 'opaque' });
  }
  const info = adapter.info || {};
  return {
    device, adapter, ctx, format, errors,
    hasTimestamps: device.features.has('timestamp-query'),
    adapterName: [info.vendor, info.architecture, info.device, info.description].filter(Boolean).join(' ') || 'unknown adapter',
  };
}

const U = GPUBufferUsage;
export function buffer(device, data, usage, label) {
  const size = Math.max(16, Math.ceil((typeof data === 'number' ? data : data.byteLength) / 4) * 4);
  const b = device.createBuffer({ size, usage: usage | U.COPY_DST, label, mappedAtCreation: typeof data !== 'number' });
  if (typeof data !== 'number') {
    const Ctor = data.constructor;
    new Ctor(b.getMappedRange(0, data.byteLength)).set(data);
    b.unmap();
  }
  return b;
}
export const storage = (device, data, label) => buffer(device, data, U.STORAGE, label);
export const uniform = (device, data, label) => buffer(device, data, U.UNIFORM, label);

// Shader module with readable compile errors (line numbers + offending source line).
export async function shader(device, code, label) {
  const m = device.createShaderModule({ code, label });
  const info = await m.getCompilationInfo();
  const errs = info.messages.filter(x => x.type === 'error');
  if (errs.length) {
    const lines = code.split('\n');
    const txt = errs.map(e => `${label}:${e.lineNum}:${e.linePos} ${e.message}\n    ${lines[e.lineNum - 1] ?? ''}`).join('\n');
    console.error(txt);
    throw new Error(`WGSL compile error in ${label}: ${errs[0].message} (line ${errs[0].lineNum})`);
  }
  for (const w of info.messages.filter(x => x.type === 'warning')) console.warn(label, w.lineNum, w.message);
  return m;
}

// Bind group layout from a compact description: [[binding, visibility, kind, extra], ...]
// kind: 'uniform' | 'storage' (read-only) | 'rw' | 'tex3d' | 'tex2d' | 'utex2d' (unfilterable float) | 'sampler'
export function layout(device, entries, label) {
  return device.createBindGroupLayout({
    label,
    entries: entries.map(([binding, visibility, kind]) => {
      const e = { binding, visibility };
      if (kind === 'uniform') e.buffer = { type: 'uniform' };
      else if (kind === 'storage') e.buffer = { type: 'read-only-storage' };
      else if (kind === 'rw') e.buffer = { type: 'storage' };
      else if (kind === 'tex3d') e.texture = { sampleType: 'float', viewDimension: '3d' };
      else if (kind === 'tex2d') e.texture = { sampleType: 'float' };
      else if (kind === 'utex2d') e.texture = { sampleType: 'unfilterable-float' };
      else if (kind === 'sampler') e.sampler = { type: 'filtering' };
      return e;
    }),
  });
}

export const CS = GPUShaderStage.COMPUTE, FS = GPUShaderStage.FRAGMENT, VS = GPUShaderStage.VERTEX;

// The shared world layout (@group(0)), see the table at the top.
let worldLayoutCache = new WeakMap();
export function worldLayout(device) {
  if (!worldLayoutCache.has(device)) {
    const v = CS | FS;
    worldLayoutCache.set(device, layout(device, [
      [0, v, 'uniform'], [1, v, 'tex3d'], [2, v, 'sampler'], [3, v, 'storage'], [4, v, 'uniform'],
      [5, v, 'storage'], [6, v, 'storage'], [7, v, 'storage'], [8, v, 'storage'], [9, v, 'uniform'],
      [10, v, 'tex3d'], [11, v, 'uniform'],
    ], 'world'));
  }
  return worldLayoutCache.get(device);
}

// Dispatch size for n invocations with a 1D workgroup of `wg`, folded into 2D when it exceeds the per-dimension
// limit. Shaders recover the linear id as gid.x + gid.y * nwg.x * wg.
export function dispatch1D(pass, n, wg = 64, maxDim = 65535) {
  const groups = Math.max(1, Math.ceil(n / wg));
  const x = Math.min(groups, maxDim), y = Math.ceil(groups / x);
  pass.dispatchWorkgroups(x, y);
}

// f32 -> f16 bits (round to nearest), for uploading rg16float volumes.
const f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer);
export function toHalf(v) {
  f32[0] = v; const x = u32[0];
  const s = (x >>> 16) & 0x8000, e = ((x >>> 23) & 0xff) - 112, m = x & 0x7fffff;
  if (e >= 31) return s | 0x7bff;                 // clamp to max finite half
  if (e <= 0) { if (e < -10) return s; return s | (((m | 0x800000) >>> (1 - e)) + 0x1000 >>> 13); }
  return s | ((e << 10) + ((m + 0x1000) >>> 13));
}
export function halfArray(src) {
  if (typeof Float16Array !== 'undefined') return new Uint16Array(new Float16Array(src).buffer);
  const o = new Uint16Array(src.length);
  for (let i = 0; i < src.length; i++) o[i] = toHalf(src[i]);
  return o;
}

export const FULLSCREEN_VS = `
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(p * 2. - 1., 0., 1.);
}`;
