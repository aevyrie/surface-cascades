// Checks each WGSL scene port against (a) its JS sdf() and (b) the original GLSL scene: by default the frozen snapshot the
// ports were made from (.ported-from/); &orig=live compares with the current proto/ (via the /orig symlink) instead
// at random points: sceneStatic, sceneDynamic, material() of both ids, isDirectLight, sky. One small GPU dispatch and
// one small WebGL draw per scene (well under a second each).
// URL: scene-test.html[?scene=key[,key...]][&n=4096][&t=1234][&orig=live]   Result also in window.sceneTest (JSON).
import { SCENES } from './scenes/index.js';
import { packFrame, FRAME_FLOATS } from './scenes/common.js';
import { createGPU, layout, CS } from './gpu.js';

const q = new URLSearchParams(location.search);
const N = +(q.get('n') || 4096), T = +(q.get('t') || 1234.5);
const ORIG = q.get('orig') === 'live' ? './orig' : './.ported-from';
const keys = q.get('scene') ? q.get('scene').split(',') : Object.keys(SCENES);
const out = document.getElementById('out');

// Deterministic random points in the bounds grown by 10%, plus random unit directions for sky().
function points(b, n) {
  let s = 12345; const r = () => (s = (s * 1103515245 + 12345) >>> 0) / 4294967296;
  const P = new Float32Array(n * 4), D = new Float32Array(n * 4);
  for (let i = 0; i < n; i++) {
    for (let a = 0; a < 3; a++) P[4 * i + a] = b.min[a] - 0.1 * b.size[a] + 1.2 * b.size[a] * r();
    let x, y, z, l; do { x = 2 * r() - 1; y = 2 * r() - 1; z = 2 * r() - 1; l = Math.hypot(x, y, z); } while (l > 1 || l < .1);
    D.set([x / l, y / l, z / l, 0], 4 * i);
  }
  return { P, D };
}
// 16 floats per point: s.xy d.xy | alb_s em_s.x | em_s.yz rough_s metal_s | alb_d.xyz isDirect(s.y) ... sky packed below
const OUTF = 20;
const STUB_WGSL = `
fn sdfBaked(p: vec3f) -> vec2f { return vec2f(1e9, 0.); }
fn sdfMeshMaterial(id: f32) -> Mat { return Mat(vec3f(.123), vec3f(0.), 1., 0.); }
fn sdfMeshMovers(p: vec3f) -> vec2f { return vec2f(1e9, -1.); }`;
const EVAL_WGSL = `
@group(1) @binding(0) var<storage, read> pts: array<vec4f>;
@group(1) @binding(1) var<storage, read> dirs: array<vec4f>;
@group(1) @binding(2) var<storage, read_write> res: array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x; if (i >= arrayLength(&pts)) { return; }
  let p = pts[i].xyz; let s = sceneStatic(p); let d = sceneDynamic(p);
  let ms = material(p, s.y); let md = material(p, d.y); let sk = sky(dirs[i].xyz);
  let v = array<f32, ${OUTF}>(s.x, s.y, d.x, d.y, ms.alb.x, ms.alb.y, ms.alb.z, ms.em.x, ms.em.y, ms.em.z, ms.rough, ms.metal,
    md.alb.x, md.alb.y, md.alb.z, md.em.x + md.em.y + md.em.z, select(0., 1., isDirectLight(s.y)), sk.x, sk.y, sk.z);
  for (var k = 0u; k < ${OUTF}u; k++) { res[i * ${OUTF}u + k] = v[k]; }
}`;
async function evalWgsl(gpu, scene, P, D, state) {
  const { device } = gpu;
  const mod = device.createShaderModule({ code: scene.wgsl + (scene.mesh ? STUB_WGSL : '') + EVAL_WGSL });
  const info = await mod.getCompilationInfo();
  const errs = info.messages.filter(m => m.type === 'error');
  if (errs.length) throw new Error('WGSL: ' + errs.map(e => `${e.lineNum}: ${e.message}`).join('; '));
  const g0 = layout(device, [[0, CS, 'uniform']]), g1 = layout(device, [[0, CS, 'storage'], [1, CS, 'storage'], [2, CS, 'rw']]);
  const pipe = device.createComputePipeline({ layout: device.createPipelineLayout({ bindGroupLayouts: [g0, g1] }), compute: { module: mod, entryPoint: 'main' } });
  const mk = (data, usage) => { const b = device.createBuffer({ size: data.byteLength, usage: usage | GPUBufferUsage.COPY_DST }); device.queue.writeBuffer(b, 0, data); return b; };
  const fb = mk(packFrame(new Float32Array(FRAME_FLOATS), scene.uniforms(state), state), GPUBufferUsage.UNIFORM);
  const pb = mk(P, GPUBufferUsage.STORAGE), db = mk(D, GPUBufferUsage.STORAGE);
  const n = P.length / 4, rb = device.createBuffer({ size: n * OUTF * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const rd = device.createBuffer({ size: n * OUTF * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const enc = device.createCommandEncoder(), pass = enc.beginComputePass();
  pass.setPipeline(pipe);
  pass.setBindGroup(0, device.createBindGroup({ layout: g0, entries: [{ binding: 0, resource: { buffer: fb } }] }));
  pass.setBindGroup(1, device.createBindGroup({ layout: g1, entries: [{ binding: 0, resource: { buffer: pb } }, { binding: 1, resource: { buffer: db } }, { binding: 2, resource: { buffer: rb } }] }));
  pass.dispatchWorkgroups(Math.ceil(n / 64)); pass.end();
  enc.copyBufferToBuffer(rb, 0, rd, 0, rd.size);
  device.queue.submit([enc.finish()]);
  await rd.mapAsync(GPUMapMode.READ);
  const r = new Float32Array(rd.getMappedRange().slice(0)); rd.unmap();
  for (const b of [fb, pb, db, rb, rd]) b.destroy();
  return r;
}

// Same quantities from the original GLSL scene, in WebGL2: one fragment per (point, output vec4 group).
const STUB_GLSL = `
vec2 sdfBaked(vec3 p){ return vec2(1e9, 0.); }
vec2 sdfMeshMovers(vec3 p){ return vec2(1e9, 0.); }
void sdfMeshMaterial(float id, out vec3 alb, out vec3 em, out float rough, out float metal){ alb=vec3(.123); em=vec3(0); rough=1.; metal=0.; }`;
const FS_EVAL = `
uniform sampler2D uP, uD; out vec4 o;
void main(){
  ivec2 c=ivec2(gl_FragCoord.xy); int i=c.x+${'${W}'}*(c.y/5), slot=c.y%5;
  vec3 p=texelFetch(uP,ivec2(i%${'${W}'},i/${'${W}'}),0).xyz, dir=texelFetch(uD,ivec2(i%${'${W}'},i/${'${W}'}),0).xyz;
  vec2 s=sceneStatic(p), d=sceneDynamic(p);
  vec3 a,e,a2,e2; float r,m,r2,m2; material(p,s.y,a,e,r,m); material(p,d.y,a2,e2,r2,m2); vec3 sk=sky(dir);
  float v[20]=float[20](s.x,s.y,d.x,d.y,a.x,a.y,a.z,e.x,e.y,e.z,r,m,a2.x,a2.y,a2.z,e2.x+e2.y+e2.z,isDirectLight(s.y)?1.:0.,sk.x,sk.y,sk.z);
  o=vec4(v[slot*4],v[slot*4+1],v[slot*4+2],v[slot*4+3]);
}`;
async function evalGlsl(key, P, D, state) {
  const orig = (await import(`${ORIG}/scenes/${key}.js`)).default;
  const { createGL, program, VS_FULL, HEADER, dataTex, bindT } = await import(`${ORIG}/gl.js`);
  const cv = new OffscreenCanvas(1, 1), gl = createGL(cv);
  try {
    const n = P.length / 4, W = 256, H = Math.ceil(n / W);
    const pad = a => { const x = new Float32Array(W * H * 4); x.set(a); return x; };
    const prog = program(gl, VS_FULL, HEADER + orig.glsl + (orig.mesh ? STUB_GLSL : '') + FS_EVAL.replaceAll('${W}', W));
    gl.useProgram(prog);
    orig.bind(gl, prog, state);
    const tp = dataTex(gl, W, H, pad(P), gl.RGBA32F, gl.RGBA), td = dataTex(gl, W, H, pad(D), gl.RGBA32F, gl.RGBA);
    bindT(gl, prog, 'uP', 0, tp); bindT(gl, prog, 'uD', 1, td);
    // output texture on its own unit: binding it on the still-active unit 1 would replace uD (dirs read as the render target)
    gl.activeTexture(gl.TEXTURE2);
    const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t); gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32F, W, H * 5);
    const fb = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fb); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
    gl.viewport(0, 0, W, H * 5); gl.bindVertexArray(gl.fullVao); gl.drawArrays(gl.TRIANGLES, 0, 3);
    const px = new Float32Array(W * H * 5 * 4); gl.readPixels(0, 0, W, H * 5, gl.RGBA, gl.FLOAT, px);
    const r = new Float32Array(n * OUTF);
    for (let i = 0; i < n; i++) for (let s = 0; s < 5; s++) for (let k = 0; k < 4; k++) {
      const x = i % W, y = (i / W | 0) * 5 + s;
      r[i * OUTF + s * 4 + k] = px[(y * W + x) * 4 + k];
    }
    return { r, orig };
  } finally { gl.getExtension('WEBGL_lose_context')?.loseContext(); }
}

const NAMES = ['static d', 'static id', 'dyn d', 'dyn id', 'alb.r', 'alb.g', 'alb.b', 'em.r', 'em.g', 'em.b', 'rough', 'metal', 'dyn alb.r', 'dyn alb.g', 'dyn alb.b', 'dyn em sum', 'isDirect', 'sky.r', 'sky.g', 'sky.b'];
async function main() {
  const gpu = await createGPU(null);
  const results = {};
  let html = `<div>n=${N} points per scene, t=${T} ms, lightOn=1, GLSL from ${ORIG}. Max abs differences (WGSL vs GLSL; static d also vs JS sdf). Distances compared only where |d| &lt; 50.</div>`;
  for (const key of keys) {
    const scene = SCENES[key];
    const res = results[key] = { ok: false };
    try {
      if (!scene) throw new Error('no WGSL port');
      const state = { time: T, lightOn: true };
      const b = scene.bounds || (await import(`${ORIG}/scenes/${key}.js`)).default.bounds || { min: [-10, -1, -10], size: [20, 10, 20] };
      const { P, D } = points(b, N);
      const w = await evalWgsl(gpu, scene, P, D, state);
      const { r: g } = await evalGlsl(key, P, D, state);
      (window.dbg ||= {})[key] = { w, g, P };
      const maxd = new Array(OUTF).fill(0); let idMis = 0, jsMax = 0, jsN = 0, nan = 0;
      for (let i = 0; i < N; i++) {
        const o = i * OUTF;
        for (let k = 0; k < OUTF; k++) {
          const a = w[o + k], c = g[o + k];
          if (Number.isNaN(a) !== Number.isNaN(c)) { nan++; continue; }
          if ((k === 0 || k === 2) && (Math.abs(c) > 50)) continue;
          const dd = Math.abs(a - c);
          if (k === 1 || k === 3) { if (dd > 0.01) idMis++; continue; }
          if (dd > maxd[k]) maxd[k] = dd;
        }
        if (!scene.mesh) { const js = scene.sdf(P[4 * i], P[4 * i + 1], P[4 * i + 2]); if (Math.abs(js) < 50) { jsMax = Math.max(jsMax, Math.abs(js - w[o])); jsN++; } }
      }
      res.maxDiff = Object.fromEntries(NAMES.map((n, k) => [n, +maxd[k].toExponential(2)]).filter(([n]) => !n.includes(' id')));
      res.idMismatch = idMis; res.nanMismatch = nan; res.jsSdfMax = +jsMax.toExponential(2); res.jsN = jsN;
      const worst = Math.max(...maxd);
      res.ok = worst < 2e-3 && idMis <= N * 0.002 && nan === 0 && (!!scene.mesh || jsMax < 2e-3);
      html += `<h3 class="${res.ok ? 'ok' : 'bad'}">${key}: ${res.ok ? 'OK' : 'MISMATCH'}</h3><div>JS sdf vs WGSL static: max ${res.jsSdfMax} (${jsN} pts); id mismatches ${idMis}; NaN mismatches ${nan}</div><table><tr>`
        + Object.entries(res.maxDiff).map(([k, v]) => `<td class="${v > 2e-3 ? 'bad' : ''}">${k}<br>${v}</td>`).join('') + '</tr></table>';
    } catch (e) {
      console.error(e); res.error = String(e.message || e);
      html += `<h3 class="bad">${key}: ERROR</h3><div>${res.error.replace(/</g, '&lt;')}</div>`;
    }
    out.innerHTML = html;
  }
  window.sceneTest = results;
  out.innerHTML = html + '<div>done</div>';
}
main().catch(e => { out.textContent = 'failed: ' + e.message; window.sceneTest = { error: e.message }; });
