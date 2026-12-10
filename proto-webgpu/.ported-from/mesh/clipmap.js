// Camera-centred SDF clipmaps composited from per-mesh fields (mesh/fields.js). Used by sdf.js 'clipmap' mode.
//
// Levels L = 0..NL-1: N³ voxels (N = 128), voxel h_L = h0·2^L, window = world voxels [o_L, o_L + N) with o_L a
// multiple of 8, kept around the camera (re-centred when the camera is > 8 voxels off centre). Storage is toroidal:
// world voxel v lives at slot v mod N, so scrolling only recomposites the slabs that entered the window.
// All levels share one RG16F 3D texture (N × N × (N+1)·NL): level L occupies layers [L(N+1), L(N+1)+N]; layer N of a
// level duplicates slot 0, so z wraps with hardware trilinear (x/y use REPEAT). r = distance, g = material id.
// Composite (GPU, one draw per layer and scissor rect): per voxel min over the instances whose world box (+ cap)
// overlaps its 8³-voxel brick (CPU brick lists from a BVH, rebuilt for a level when it scrolls) plus the dynamic
// instances (uniform list, box-tested). Values are clamped to cap = CAP·h_L. A moving instance recomposites only
// (old box ∪ new box) + cap in each level.
// Lookups (CLIP_GLSL): the finest level whose window contains p (1-voxel margin); if the value is saturated
// (≥ 0.9 cap) the next coarser level is consulted too (max of the two lower bounds), so empty space is skipped in
// big steps. Outside every window: distance to the top window + its cap.
import { HEADER, VS_FULL, program, U } from '../gl.js';
import { FIELD_GLSL, buildBvh } from './fields.js';

export const CLIP_N = 128;
const N = CLIP_N, NZ = N + 1, CAP = 4, MAXL = 8, MAXD = 16;

const FS_COMPOSITE = `
precision highp isampler2D;
${FIELD_GLSL}
uniform highp isampler2D uCTab, uCList;
uniform float uCH, uCCap; uniform ivec3 uCO; uniform int uCZ;
uniform int uDynN; uniform int uDynI[${MAXD}]; uniform vec3 uDynMin[${MAXD}], uDynMax[${MAXD}];
out vec4 o;
void evalInst(int i, vec3 p, inout float best, inout ivec4 bmc){
  vec3 q; int f=instLocal(i,p,q); ivec4 mc; float d=fieldD(f,q,mc);
  if(d<best){ best=d; bmc=mc; }
}
void main(){
  ivec2 t=ivec2(gl_FragCoord.xy);
  ivec3 v=ivec3(uCO.xy+((t-uCO.xy)&${N - 1}), uCZ);
  vec3 p=(vec3(v)+.5)*uCH;
  ivec3 s=(v>>3)&15; int e=s.x+16*(s.y+16*s.z);
  ivec2 en=texelFetch(uCTab, ivec2(e,0), 0).xy;
  float best=uCCap; ivec4 bmc=ivec4(-2);
  for(int k=0;k<en.y;k++){ int j=en.x+k; evalInst(texelFetch(uCList, ivec2(j&4095, j>>12), 0).x, p, best, bmc); }
  for(int k=0;k<${MAXD};k++){
    if(k>=uDynN) break;
    if(any(lessThan(p,uDynMin[k]-uCCap))||any(greaterThan(p,uDynMax[k]+uCCap))) continue;
    evalInst(uDynI[k], p, best, bmc);
  }
  o=vec4(best, bmc.x==-2 ? -1. : fieldMat(bmc), 0, 1);
}`;

// Lookup GLSL (part of sdf.glsl in clipmap mode). Texture unit/uniforms bound by clip.bind().
export const CLIP_GLSL = `
uniform highp sampler3D uClip; uniform vec4 uClipLv[${MAXL}]; uniform int uClipN; uniform float uClipCap;
float clipSample(int L, vec3 p, float h){
  vec3 s=p/h-.5; float tz=mod(s.z,${N}.);
  return textureLod(uClip, vec3((s.xy+.5)*(1./${N}.), (float(L*${NZ})+tz+.5)/float(${NZ}*uClipN)), 0.).r;
}
// distance (lower bound), finest level containing p (-1: outside all) and its voxel size
float clipDH(vec3 p, out float h, out int lv){
  float d=-1e9; lv=-1; h=uClipLv[0].x;
  for(int L=0;L<${MAXL};L++){
    if(L>=uClipN) break;
    vec4 c=uClipLv[L]; vec3 g=p/c.x-c.yzw;
    if(any(lessThan(g,vec3(1.)))||any(greaterThan(g,vec3(${N - 1}.)))) continue;
    float dl=clipSample(L,p,c.x);
    if(lv<0){ lv=L; h=c.x; }
    d=max(d,dl);
    if(dl<.9*uClipCap*c.x) break;
  }
  if(lv<0){
    vec4 c=uClipLv[uClipN-1]; vec3 lo=c.yzw*c.x, hi=lo+${N}.*c.x; h=c.x;
    return length(p-clamp(p,lo,hi))+uClipCap*c.x;
  }
  return d;
}
// material id: of the 8 voxels around p (level lv), the one closest to a surface
float clipId(vec3 p, int lv){
  if(lv<0) return 0.;
  vec4 c=uClipLv[lv]; ivec3 b=ivec3(floor(p/c.x-.5));
  float best=1e9, id=0.;
  for(int j=0;j<8;j++){
    ivec3 v=b+ivec3(j&1,(j>>1)&1,j>>2), s=v&${N - 1};
    vec2 r=texelFetch(uClip, ivec3(s.xy, lv*${NZ}+s.z), 0).rg;
    if(abs(r.x)<best){ best=abs(r.x); id=r.y; }
  }
  return id;
}
`;

const mod = (a, n) => ((a % n) + n) % n;

// lib: field library (uploaded). opts: { h0, levels, cam:[x,y,z] }
export function createClipmap(gl, lib, opts) {
  const NL = Math.min(MAXL, opts.levels);
  const statics = lib.instances.map((x, i) => i).filter(i => !lib.instances[i].dynamic);
  const bvh = buildBvh(statics.map(i => lib.instances[i].box));
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_3D, tex);
  gl.texStorage3D(gl.TEXTURE_3D, 1, gl.RG16F, N, N, NZ * NL);
  for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_3D, p, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_S, gl.REPEAT);
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_T, gl.REPEAT);
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_R, gl.CLAMP_TO_EDGE);
  const prog = program(gl, VS_FULL, HEADER + FS_COMPOSITE);
  const fb = gl.createFramebuffer();
  const levels = [];
  for (let L = 0; L < NL; L++) {
    const tab = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tab);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG32I, 4096, 1, 0, gl.RG_INTEGER, gl.INT, null);
    for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.NEAREST);
    levels.push({ h: opts.h0 * 2 ** L, o: null, tab, list: gl.createTexture(), listN: 0 });
  }
  const lvArr = new Float32Array(MAXL * 4);
  const stats = { frame: {}, totals: { voxels: 0, draws: 0, listMs: 0 } };
  let dyn = [];          // [{i, box}] active dynamic instances

  // CPU brick lists for level L's current window
  function rebuildLists(lv) {
    const t0 = performance.now();
    const { h, o } = lv, cap = CAP * h, B = 8 * h;
    const tabD = new Int32Array(4096 * 2), list = [];
    const bo = o.map(v => v >> 3);
    for (let z = 0; z < 16; z++) for (let y = 0; y < 16; y++) for (let x = 0; x < 16; x++) {
      const wb = [bo[0] + x, bo[1] + y, bo[2] + z], s = wb.map(v => mod(v, 16)), e = s[0] + 16 * (s[1] + 16 * s[2]);
      const mn = wb.map(v => v * B - cap), mx = wb.map(v => (v + 1) * B + cap);
      const off = list.length;
      bvh.overlap(mn, mx, k => list.push(statics[k]));
      tabD[2 * e] = off; tabD[2 * e + 1] = list.length - off;
    }
    gl.bindTexture(gl.TEXTURE_2D, lv.tab);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 4096, 1, gl.RG_INTEGER, gl.INT, tabD);
    const rows = Math.max(1, Math.ceil(list.length / 4096)), L = new Int32Array(rows * 4096);
    L.set(list);
    gl.bindTexture(gl.TEXTURE_2D, lv.list);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32I, 4096, rows, 0, gl.RED_INTEGER, gl.INT, L);
    for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.NEAREST);
    lv.listN = list.length;
    const ms = performance.now() - t0;
    stats.totals.listMs += ms; stats.frame.listMs = (stats.frame.listMs || 0) + ms;
  }

  // Recomposite world voxels [a, b) of level index li (clamped to the window).
  function composite(li, a, b) {
    const lv = levels[li], o = lv.o;
    a = a.map((v, k) => Math.max(v, o[k])); b = b.map((v, k) => Math.min(v, o[k] + N));
    if (a.some((v, k) => v >= b[k])) return;
    gl.useProgram(prog);
    // the clip texture is the render target: make sure no unit still has it bound (sdf.bind uses unit 12)
    for (let u = 0; u < 16; u++) { gl.activeTexture(gl.TEXTURE0 + u); gl.bindTexture(gl.TEXTURE_3D, null); }
    lib.bind(gl, prog, U, 14, 15);
    gl.activeTexture(gl.TEXTURE12); gl.bindTexture(gl.TEXTURE_2D, lv.tab); gl.uniform1i(U(gl, prog, 'uCTab'), 12);
    gl.activeTexture(gl.TEXTURE13); gl.bindTexture(gl.TEXTURE_2D, lv.list); gl.uniform1i(U(gl, prog, 'uCList'), 13);
    gl.uniform1f(U(gl, prog, 'uCH'), lv.h); gl.uniform1f(U(gl, prog, 'uCCap'), CAP * lv.h);
    gl.uniform3i(U(gl, prog, 'uCO'), ...o);
    const nd = Math.min(MAXD, dyn.length);
    gl.uniform1i(U(gl, prog, 'uDynN'), nd);
    if (nd) {
      gl.uniform1iv(U(gl, prog, 'uDynI'), Int32Array.from(dyn.slice(0, nd).map(d => d.i)));
      gl.uniform3fv(U(gl, prog, 'uDynMin'), new Float32Array(dyn.slice(0, nd).flatMap(d => d.box.min)));
      gl.uniform3fv(U(gl, prog, 'uDynMax'), new Float32Array(dyn.slice(0, nd).flatMap(d => d.box.max)));
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    gl.drawBuffers([gl.COLOR_ATTACHMENT0]);
    gl.viewport(0, 0, N, N);
    gl.bindVertexArray(gl.fullVao);
    gl.disable(gl.DEPTH_TEST); gl.disable(gl.BLEND);
    gl.enable(gl.SCISSOR_TEST);
    // slot ranges in x / y (may wrap)
    const spans = k => {
      const s0 = mod(a[k], N), n = b[k] - a[k];
      return s0 + n <= N ? [[s0, n]] : [[s0, N - s0], [0, s0 + n - N]];
    };
    const rects = [];
    for (const [x0, nx] of spans(0)) for (const [y0, ny] of spans(1)) rects.push([x0, y0, nx, ny]);
    const uz = U(gl, prog, 'uCZ');
    let draws = 0;
    for (let z = a[2]; z < b[2]; z++) {
      const s = mod(z, N);
      gl.uniform1i(uz, z);
      for (const layer of s === 0 ? [li * NZ, li * NZ + N] : [li * NZ + s]) {
        gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, tex, 0, layer);
        for (const r of rects) { gl.scissor(...r); gl.drawArrays(gl.TRIANGLES, 0, 3); draws++; }
      }
    }
    gl.disable(gl.SCISSOR_TEST);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    const vox = (b[0] - a[0]) * (b[1] - a[1]) * (b[2] - a[2]);
    stats.frame.voxels = (stats.frame.voxels || 0) + vox; stats.frame.draws = (stats.frame.draws || 0) + draws;
    stats.totals.voxels += vox; stats.totals.draws += draws;
  }

  function desiredOrigin(lv, cam, force) {
    const c = cam.map(v => v / lv.h);
    if (!lv.o || force) return c.map(v => 8 * Math.round((v - N / 2) / 8));
    const o = lv.o.slice();
    for (let k = 0; k < 3; k++) if (Math.abs(c[k] - (o[k] + N / 2)) > 8) o[k] = 8 * Math.round((c[k] - N / 2) / 8);
    return o;
  }

  // per frame: cam = [x,y,z]; moved = [{old:{min,max}|null, now:{min,max}|null}] for dynamic instances that changed;
  // dynList = [{i, box}] currently active dynamic instances.
  function update(cam, moved = [], dynList = dyn, force = false) {
    stats.frame = {};
    const t0 = performance.now();
    dyn = dynList;
    levels.forEach((lv, li) => {
      const o2 = desiredOrigin(lv, cam, force);
      if (lv.o && !force && o2.every((v, k) => v === lv.o[k])) return;
      const old = lv.o;
      lv.o = o2;
      rebuildLists(lv);
      stats.frame.scrolled = (stats.frame.scrolled || 0) + 1;
      if (!old || force || o2.some((v, k) => Math.abs(v - old[k]) >= N)) { composite(li, o2, o2.map(v => v + N)); return; }
      for (let k = 0; k < 3; k++) {
        if (o2[k] === old[k]) continue;
        const a = o2.slice(), b = o2.map(v => v + N);
        if (o2[k] > old[k]) { a[k] = old[k] + N; } else { b[k] = old[k]; }
        composite(li, a, b);
      }
    });
    for (const m of moved) {
      levels.forEach((lv, li) => {
        const cap = CAP * lv.h, boxes = [m.old, m.now].filter(Boolean);
        if (!boxes.length) return;
        const vox = bx => [bx.min.map(v => Math.floor((v - cap) / lv.h)), bx.max.map(v => Math.ceil((v + cap) / lv.h))];
        const r = boxes.map(vox);
        const vol = ([a, b]) => (b[0] - a[0]) * (b[1] - a[1]) * (b[2] - a[2]);
        if (r.length === 2) {
          const u = [r[0][0].map((v, k) => Math.min(v, r[1][0][k])), r[0][1].map((v, k) => Math.max(v, r[1][1][k]))];
          if (vol(u) <= vol(r[0]) + vol(r[1])) { composite(li, ...u); return; }
        }
        for (const x of r) composite(li, ...x);
      });
    }
    stats.frame.cpuMs = performance.now() - t0;
    return stats.frame;
  }

  function bind(gl, prog, unit) {
    gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_3D, tex);
    gl.uniform1i(U(gl, prog, 'uClip'), unit);
    levels.forEach((lv, L) => lvArr.set([lv.h, ...(lv.o || [0, 0, 0])], 4 * L));
    gl.uniform4fv(U(gl, prog, 'uClipLv'), lvArr);
    gl.uniform1i(U(gl, prog, 'uClipN'), NL);
    gl.uniform1f(U(gl, prog, 'uClipCap'), CAP);
  }

  update(opts.cam || [0, 0, 0], [], [], true);
  return {
    update, bind, levels, stats, NL, N, cap: CAP, bvh,
    gpuMB: N * N * NZ * NL * 4 / 1048576,
    window: L => ({ min: levels[L].o.map(v => v * levels[L].h), max: levels[L].o.map(v => (v + N) * levels[L].h) }),
  };
}
