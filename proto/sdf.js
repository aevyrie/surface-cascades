// SDF provider: how the scene's distance field is represented and traced. See INTERFACES.md.
//
// v2: baked static field.
//   The static scene is baked once into a 3D texture (RG16F: signed distance, material id; linear filtering)
//   covering scene.bounds plus a 2-voxel margin. map() = baked static ∪ analytic sceneDynamic.
//   - Analytic scenes: sceneStatic() is evaluated per voxel on the GPU (one draw per z slice).
//   - Mesh scenes (scene.mesh, format in mesh/README section below): GPU bake in mesh/bake.js
//     (brick triangle lists -> exact near-band distance -> 3D jump flooding -> flood-fill sign).
//   The volume is read back once; sdf() samples it trilinearly on the CPU for the snapper and linker.
//
// v3 (mesh scenes, scene.sdfMode / ?sdf=clipmap): per-mesh sparse-brick fields (mesh/fields.js), one per glTF mesh
//   (mesh.parts; instances with rigid transforms share a field), composited at runtime into camera-centred clipmaps
//   (mesh/clipmap.js). sdf.update(state) scrolls them with state.camPos and refreshes moving mesh instances.
//   CPU sdf() evaluates the per-mesh fields directly (BVH + cell lists over instance boxes). See INTERFACES.md.
// Mesh movers (any mesh mode): scene.movers entries with `mesh` get a field too; sdf.js fills in their `sdf` and
//   `bounds`, poses come from mover.pose(state) in sdf.update(). Scene GLSL calls sdfMeshMovers(p) in sceneDynamic.
//
// Options (scene fields, overridable from the URL for comparisons):
//   scene.sdfMode / ?sdf=   'baked' (default) | 'hybrid' (baked far from surfaces, exact sceneStatic within
//                           2 voxels: analytic scenes only) | 'analytic' (v1 behaviour, no bake; analytic only)
//                           | 'clipmap' (mesh scenes only; analytic scenes fall back to 'baked')
//   scene.sdfClip = { voxel (finest clip voxel, m), levels, meshVoxel (field voxel, default = voxel) }
//                           / ?clipVoxel= ?clipLevels= ?meshVoxel= ?sdfMovers=clip|direct
//   scene.sdfVoxel          voxel size in metres (takes precedence), or
//   scene.sdfRes / ?sdfRes= voxels along the longest bounds axis (default 160 analytic, 256 mesh)
//   scene.sdfBounds        optional {min, size} bake region (default scene.bounds) for walls with openings that
//                           extend past the bounds: outside the volume solid stays solid, sealing such openings
//   GPU memory of the runtime field: 4 bytes/voxel. CPU copy for sdf(): 4 bytes/voxel.
//
// Mesh scenes: scene.mesh = {
//   positions: Float32Array (xyz per vertex, world metres), indices: Uint32Array (3 per triangle),
//   triMat: Uint16Array|Int32Array (material index per triangle),
//   materials: [{ albedo:[r,g,b] linear, emission:[r,g,b] radiance, rough, metal, name? }],
//   outside?: [[x,y,z], ...]   optional points known to be in empty space (sign hints; camera target is added)
// }
// scene.mesh may also be a Promise or an async function returning that object (lazy loading, e.g. glTF via
// mesh/gltf.js). If scene.bounds is missing it is filled in from the mesh. Mesh scene GLSL must declare the
// prototypes in MESH_SCENE_GLSL (mesh/scene.js): sceneStatic() -> sdfBaked(), material table via
// sdfMeshMaterial(id, ...) (ids 0..materials.length-1; use ids >= 1000 for dynamic objects).
import { HEADER, VS_FULL, program, U } from './gl.js';
import { bakeMesh, renderSlices, readSlices } from './mesh/bake.js';
import { createFieldLib, FIELD_GLSL, decompose, buildBvh } from './mesh/fields.js';
import { createClipmap, CLIP_GLSL, CLIP_N } from './mesh/clipmap.js';

const UNIT_VOL = 12, UNIT_MAT = 13, UNIT_POOL = 14, UNIT_FDATA = 15;
const MAXMV = 8;        // mesh movers evaluated directly by sdfMeshMovers()
const ID3 = [1, 0, 0, 0, 1, 0, 0, 0, 1];

// Mesh movers, evaluated directly from their fields (primary visibility in sceneDynamic; also map() in baked mode).
// In clipmap mode with movers in the clipmap, map() sets sdfInMap so they are not counted twice.
function moversGlsl(has) {
  if (!has) return `bool sdfInMap=false;\nvec2 sdfMeshMovers(vec3 p){ return vec2(1e9,-1.); }\n`;
  return `
bool sdfInMap=false;
uniform int uSdfMvN; uniform vec4 uSdfMv[${5 * MAXMV}]; uniform bool uSdfMvClip;
vec2 sdfMeshMovers(vec3 p){
  vec2 r=vec2(1e9,-1.);
  if(sdfInMap && uSdfMvClip) return r;
  for(int i=0;i<${MAXMV};i++){
    if(i>=uSdfMvN) break;
    vec4 S=uSdfMv[5*i+3], M=uSdfMv[5*i+4];      // (world centre, radius; < 0 = off), (field, material)
    if(S.w<0.) continue;
    float ds=length(p-S.xyz)-S.w;
    if(ds>.25){ if(ds<r.x) r=vec2(ds,M.y); continue; }
    vec4 r0=uSdfMv[5*i], r1=uSdfMv[5*i+1], r2=uSdfMv[5*i+2];
    vec3 q=vec3(dot(r0.xyz,p)+r0.w, dot(r1.xyz,p)+r1.w, dot(r2.xyz,p)+r2.w);
    ivec4 mc; float d=fieldD(int(M.x),q,mc);
    if(d<r.x) r=vec2(d,M.y);
  }
  return r;
}
`;
}

const MAT_GLSL = `
void sdfMeshMaterial(float id, out vec3 alb, out vec3 em, out float rough, out float metal){
  int i=int(id+.5); vec4 a=texelFetch(uSdfMat,ivec2(2*i,0),0), b=texelFetch(uSdfMat,ivec2(2*i+1,0),0);
  alb=a.rgb; rough=a.a; em=b.rgb; metal=b.a;
}`;

function clipmapGlsl(hasMovers) {
  return FIELD_GLSL + CLIP_GLSL + moversGlsl(hasMovers) + `
uniform sampler2D uSdfMat;
vec2 sdfBaked(vec3 p){ float h; int lv; float d=clipDH(p,h,lv); return vec2(d, clipId(p,lv)); }
${MAT_GLSL}
vec2 map(vec3 p){ sdfInMap=true; vec2 r=opU(sdfBaked(p), sceneDynamic(p)); sdfInMap=false; return r; }
float mapDH(vec3 p, out float h){ int lv; sdfInMap=true; float d=min(clipDH(p,h,lv), sceneDynamic(p).x); sdfInMap=false; return d; }
float mapD(vec3 p){ float h; return mapDH(p,h); }
vec3 calcN(vec3 p){
  float h; mapDH(p,h); vec2 e=vec2(max(.002,.35*h),0);
  return normalize(vec3(mapD(p+e.xyy)-mapD(p-e.xyy),mapD(p+e.yxy)-mapD(p-e.yxy),mapD(p+e.yyx)-mapD(p-e.yyx)));
}
float trace(vec3 ro, vec3 rd, float tmin, float tmax){
  float t=tmin;
  // as the baked trace, with the near-surface step floor at 1/8 of the local clip level's voxel
  for(int i=0;i<192;i++){
    float h; float d=mapDH(ro+rd*t,h);
    if(d<.002) return t;
    t+=max(d,min(.125*h,d*4.)); if(t>tmax) return -1.;
  }
  return t;
}
`;
}

const ANALYTIC_GLSL = `
vec2 map(vec3 p){ return opU(sceneStatic(p), sceneDynamic(p)); }
vec3 calcN(vec3 p){vec2 e=vec2(.002,0);return normalize(vec3(map(p+e.xyy).x-map(p-e.xyy).x,map(p+e.yxy).x-map(p-e.yxy).x,map(p+e.yyx).x-map(p-e.yyx).x));}
float trace(vec3 ro, vec3 rd, float tmin, float tmax){
  float t=tmin;
  for(int i=0;i<128;i++){
    float d=map(ro+rd*t).x;
    if(d<.002) return t;
    t+=d; if(t>tmax) return -1.;
  }
  return t;   // step budget exhausted (grazing ray): report a hit rather than leak sky
}
`;

// mode: 'baked' | 'hybrid'; mesh: bool
function bakedGlsl(mode, mesh, hasMovers) {
  const hybrid = mode === 'hybrid';
  return (hasMovers ? FIELD_GLSL : '') + moversGlsl(hasMovers) + `
uniform highp sampler3D uSdfVol; uniform sampler2D uSdfMat;
uniform vec3 uSdfMin, uSdfExt; uniform float uSdfH; uniform ivec3 uSdfDims;
// baked static distance; outside the voxel-centre box use a Lipschitz lower bound
float sdfVolD(vec3 p){
  vec3 q=clamp(p,uSdfMin+.5*uSdfH,uSdfMin+uSdfExt-.5*uSdfH);
  float d=texture(uSdfVol,(q-uSdfMin)/uSdfExt).r, o=length(p-q);
  return o>0.?(d<0.?d-o:max(o,d-o)):d;   // solid at the volume edge stays solid outside it
}
// material id: of the 8 voxels around p, take the one closest to a surface (smallest |d|); its nearest
// surface is almost always the one p lies on (nearest-voxel picks neighbours' ids near contact lines).
float sdfVolId(vec3 p){
  vec3 g=(p-uSdfMin)/uSdfH-.5; ivec3 b=ivec3(floor(g));
  float best=1e9, id=0.;
  for(int j=0;j<8;j++){
    ivec3 c=clamp(b+ivec3(j&1,(j>>1)&1,j>>2),ivec3(0),uSdfDims-1);
    vec2 v=texelFetch(uSdfVol,c,0).rg;
    if(abs(v.r)<best){best=abs(v.r);id=v.g;}
  }
  return id;
}
vec2 sdfBaked(vec3 p){ return vec2(sdfVolD(p), sdfVolId(p)); }
${MAT_GLSL}
float sdfStaticD(vec3 p){
  float d=sdfVolD(p);
  ${hybrid ? 'if(d<2.*uSdfH) d=sceneStatic(p).x;' : ''}
  return d;
}
vec2 map(vec3 p){ return opU(${hybrid ? 'sceneStatic(p)' : 'sdfBaked(p)'}, sceneDynamic(p)); }
float mapD(vec3 p){ return min(sdfStaticD(p), sceneDynamic(p).x); }
vec3 calcN(vec3 p){
  // ${hybrid ? 'exact near surfaces' : 'wider stencil smooths the piecewise-trilinear gradient'}
  vec2 e=vec2(${hybrid ? '.002' : 'max(.002,.35*uSdfH)'},0);
  return normalize(vec3(mapD(p+e.xyy)-mapD(p-e.xyy),mapD(p+e.yxy)-mapD(p-e.yxy),mapD(p+e.yyx)-mapD(p-e.yyx)));
}
float trace(vec3 ro, vec3 rd, float tmin, float tmax){
  float t=tmin;
  // grazing rays: near-surface steps are floored at 1/8 voxel (the trilinear field has no detail below that),
  // and the step budget is generous; running out counts as a hit (occluded), never as a miss.
  float hmin=.125*uSdfH;
  // sceneDynamic is re-evaluated only when its 1-Lipschitz lower bound (value at tE minus distance marched since)
  // drops to the static distance; above it min(static, dynamic) = static exactly. TRACE_EAGER = old loop.
  float dyn=-1e9, tE=tmin;
  for(int i=0;i<192;i++){
#ifdef TRACE_EAGER
    float d=mapD(ro+rd*t);
#else
    vec3 q=ro+rd*t; float d=sdfStaticD(q);
    if(dyn-(t-tE)<=d){ dyn=sceneDynamic(q).x; tE=t; d=min(d,dyn); }
#endif
    if(d<.002) return t;
    t+=max(d,min(hmin,d*4.)); if(t>tmax) return -1.;
  }
  return t;
}
`;
}

const FS_BAKE = `
uniform vec3 uMin; uniform float uH; uniform int uZ;
out vec4 o;
void main(){ vec3 p=uMin+vec3(gl_FragCoord.xy,float(uZ)+.5)*uH; o=vec4(sceneStatic(p),0,1); }`;

function param(name) { try { return new URLSearchParams(location.search).get(name); } catch { return null; } }

function computeBounds(mesh, pad = 0.05) {
  const P = mesh.positions, mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < P.length; i += 3) for (let a = 0; a < 3; a++) { const v = P[i + a]; if (v < mn[a]) mn[a] = v; if (v > mx[a]) mx[a] = v; }
  return { min: mn.map(v => v - pad), size: mx.map((v, a) => v - mn[a] + 2 * pad) };
}

function makeGrid(gl, bounds, voxel, res) {
  const maxDim = Math.min(1023, gl.getParameter(gl.MAX_3D_TEXTURE_SIZE));
  const longest = Math.max(...bounds.size);
  let h = voxel || longest / res;
  const dimsFor = h => bounds.size.map(s => Math.ceil(s / h) + 4);
  while (Math.max(...dimsFor(h)) > maxDim) h *= 1.05;
  const dims = dimsFor(h);
  const min = bounds.min.map((m, a) => m - (dims[a] * h - bounds.size[a]) / 2);
  return { min, h, dims, ext: dims.map(d => d * h) };
}

// Trilinear CPU sampler over a Float32Array volume (same convention and out-of-box bound as the GLSL).
function cpuSampler(vol, grid) {
  const [nx, ny, nz] = grid.dims, sxy = nx * ny, inv = 1 / grid.h;
  const m0 = grid.min[0], m1 = grid.min[1], m2 = grid.min[2];
  return (x, y, z) => {
    let gx = (x - m0) * inv - .5, gy = (y - m1) * inv - .5, gz = (z - m2) * inv - .5;
    let o = 0;
    if (gx < 0 || gy < 0 || gz < 0 || gx > nx - 1 || gy > ny - 1 || gz > nz - 1) {
      const cx = Math.min(Math.max(gx, 0), nx - 1), cy = Math.min(Math.max(gy, 0), ny - 1), cz = Math.min(Math.max(gz, 0), nz - 1);
      o = Math.hypot(gx - cx, gy - cy, gz - cz) * grid.h; gx = cx; gy = cy; gz = cz;
    }
    let ix = gx | 0, iy = gy | 0, iz = gz | 0;
    if (ix > nx - 2) ix = nx - 2; if (iy > ny - 2) iy = ny - 2; if (iz > nz - 2) iz = nz - 2;
    const fx = gx - ix, fy = gy - iy, fz = gz - iz;
    const i = ix + nx * iy + sxy * iz;
    const c00 = vol[i] + (vol[i + 1] - vol[i]) * fx;
    const c10 = vol[i + nx] + (vol[i + nx + 1] - vol[i + nx]) * fx;
    const c01 = vol[i + sxy] + (vol[i + sxy + 1] - vol[i + sxy]) * fx;
    const c11 = vol[i + sxy + nx] + (vol[i + sxy + nx + 1] - vol[i + sxy + nx]) * fx;
    const c0 = c00 + (c10 - c00) * fy, c1 = c01 + (c11 - c01) * fy;
    const d = c0 + (c1 - c0) * fz;
    return o > 0 ? (d < 0 ? d - o : Math.max(o, d - o)) : d;
  };
}

function uploadVolume(gl, grid, dist, mat) {
  const [nx, ny, nz] = grid.dims, sxy = nx * ny;
  const t = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_3D, t);
  gl.texStorage3D(gl.TEXTURE_3D, 1, gl.RG16F, nx, ny, nz);
  setVolParams(gl);
  // upload in chunks of slices to keep the temporary interleaved buffer small
  const per = Math.max(1, Math.floor((16 << 20) / (sxy * 8)));
  const rg = new Float32Array(2 * sxy * per);
  for (let z0 = 0; z0 < nz; z0 += per) {
    const cnt = Math.min(per, nz - z0), o = z0 * sxy;
    for (let i = 0; i < cnt * sxy; i++) { rg[2 * i] = dist[o + i]; rg[2 * i + 1] = mat ? mat[o + i] : 0; }
    gl.texSubImage3D(gl.TEXTURE_3D, 0, 0, 0, z0, nx, ny, cnt, gl.RG, gl.FLOAT, rg, 0);
  }
  return t;
}
function setVolParams(gl) {
  for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_3D, p, gl.LINEAR);
  for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, p, gl.CLAMP_TO_EDGE);
}

function materialTexture(gl, materials) {
  const n = Math.max(1, materials.length), d = new Float32Array(n * 8);
  materials.forEach((m, i) => {
    d.set([...(m.albedo || [.7, .7, .7]), m.rough ?? 1], 8 * i);
    d.set([...(m.emission || [0, 0, 0]), m.metal ?? 0], 8 * i + 4);
  });
  const t = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, 2 * n, 1, 0, gl.RGBA, gl.FLOAT, d);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  return t;
}

const resolve = async m => typeof m === 'function' ? m() : m;
const syncGl = gl => { const px = new Uint8Array(4); gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px); };

// Local copy of a part's triangles: positions R^T (p - t), indices remapped, global material per triangle.
function partSource(mesh, part, R, t) {
  const I = mesh.indices, P = mesh.positions, M = mesh.triMat, n = part.nTri, t0 = part.tri0;
  let lo = Infinity, hi = -1;
  for (let k = 3 * t0; k < 3 * (t0 + n); k++) { const v = I[k]; if (v < lo) lo = v; if (v > hi) hi = v; }
  const remap = new Int32Array(hi - lo + 1).fill(-1), pos = [];
  const idx = new Uint32Array(3 * n), tm = new Uint16Array(n);
  for (let k = 0; k < n; k++) {
    for (let v = 0; v < 3; v++) {
      const i = I[3 * (t0 + k) + v];
      let r = remap[i - lo];
      if (r < 0) {
        r = remap[i - lo] = pos.length / 3;
        const x = P[3 * i] - t[0], y = P[3 * i + 1] - t[1], z = P[3 * i + 2] - t[2];
        pos.push(R[0] * x + R[3] * y + R[6] * z, R[1] * x + R[4] * y + R[7] * z, R[2] * x + R[5] * y + R[8] * z);
      }
      idx[3 * k + v] = r;
    }
    tm[k] = M ? M[t0 + k] : 0;
  }
  return { name: part.name, positions: new Float32Array(pos), indices: idx, triMat: tm };
}
const toLocal = (R, t, p) => { const x = p[0] - t[0], y = p[1] - t[1], z = p[2] - t[2]; return [R[0] * x + R[3] * y + R[6] * z, R[1] * x + R[4] * y + R[7] * z, R[2] * x + R[5] * y + R[8] * z]; };
const extentOf = P => { const mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < P.length; i += 3) for (let a = 0; a < 3; a++) { mn[a] = Math.min(mn[a], P[i + a]); mx[a] = Math.max(mx[a], P[i + a]); }
  return { min: mn, max: mx, size: mx.map((v, a) => v - mn[a]) }; };

// Mesh movers: bake one field each (shared between movers with the same mesh object), dynamic instances first.
async function addMeshMovers(gl, lib, scene, hT) {
  const out = [], cache = new Map();
  for (const m of (scene.movers || []).filter(m => m.mesh)) {
    if (out.length >= MAXMV) { console.warn('sdf: more than', MAXMV, 'mesh movers; ignoring', m.name); continue; }
    const src = await resolve(m.mesh);
    let f = cache.get(src);
    const e = extentOf(src.positions);
    if (f === undefined) {
      const nT = src.indices.length / 3;
      const h = m.sdfVoxel || Math.min(hT, Math.max(hT / 4, Math.max(...e.size) / 24));
      [f] = lib.addMesh(gl, { name: m.name, positions: src.positions, indices: src.indices, triMat: new Uint16Array(nT).fill(m.mat ?? 0) }, { h, single: true });
      cache.set(src, f);
    }
    const inst = lib.addInstance(f, ID3, [0, 0, 0], true, m.name);
    m.sdf = (x, y, z) => lib.sample(lib.fields[f], x, y, z);     // local frame, for movers.js probes
    if (!m.bounds) m.bounds = { min: e.min, size: e.size };
    out.push({ m, f, inst, on: false, key: '' });
  }
  return out;
}

// Mover poses -> instances (+ the direct-evaluation uniform block). Returns moved [{old, now}] boxes.
function moverPoses(lib, movers, state, uni) {
  const moved = [];
  movers.forEach((mv, k) => {
    const p = mv.m.pose ? mv.m.pose(state) || {} : {};
    const on = p.on !== false, R = p.rot || ID3, t = p.pos || [0, 0, 0];
    const key = on + '|' + R.join() + '|' + t.join();
    const inst = lib.instances[mv.inst], f = lib.fields[mv.f];
    if (key !== mv.key) {
      const old = mv.on ? inst.box : null;
      lib.setPose(mv.inst, R, t);
      mv.on = on; mv.key = key;
      moved.push({ old, now: on ? lib.instances[mv.inst].box : null });
    }
    const I = lib.instances[mv.inst], c = f.lo.map((v, a) => (v + f.hi[a]) / 2), r = Math.hypot(...f.ext) / 2;
    const wc = [0, 1, 2].map(a => I.R[3 * a] * c[0] + I.R[3 * a + 1] * c[1] + I.R[3 * a + 2] * c[2] + I.t[a]);
    uni.set([...I.inv, ...wc, mv.on ? r : -1, mv.f, mv.m.mat ?? 0, 0, 0], 20 * k);
  });
  return moved;
}

// CPU sdf() over static instances: per-cell candidate lists (instances whose box is within R of the cell, built
// lazily with the BVH) answer |d| < R; farther points fall back to a BVH nearest query (exact min, pruned by box
// distance, since every instance value is >= its box distance).
function cpuInstanceSdf(lib, statics, bvh, bounds) {
  const inst = statics.map(i => lib.instances[i]);
  const ext = Math.max(...bounds.size), C = Math.min(4, Math.max(0.25, ext / 128)), R = C;
  const gmin = bounds.min.map(v => v - R), dims = bounds.size.map(v => Math.ceil((v + 2 * R) / C));
  const cells = new Array(dims[0] * dims[1] * dims[2]);
  const val = (k, x, y, z) => lib.instValue(inst[k], x, y, z);
  return (x, y, z) => {
    const cx = Math.floor((x - gmin[0]) / C), cy = Math.floor((y - gmin[1]) / C), cz = Math.floor((z - gmin[2]) / C);
    let best = Infinity;
    if (cx >= 0 && cy >= 0 && cz >= 0 && cx < dims[0] && cy < dims[1] && cz < dims[2]) {
      const ci = cx + dims[0] * (cy + dims[1] * cz);
      let list = cells[ci];
      if (!list) {
        const a = [], mn = [gmin[0] + cx * C - R, gmin[1] + cy * C - R, gmin[2] + cz * C - R];
        bvh.overlap(mn, mn.map(v => v + C + 2 * R), k => a.push(k));
        list = cells[ci] = Int32Array.from(a);
      }
      best = R;
      for (let j = 0; j < list.length; j++) { const v = val(list[j], x, y, z); if (v < best) best = v; }
      if (best < R) return best;
    }
    return bvh.nearest(x, y, z, k => val(k, x, y, z));
  };
}

async function createClipmapSdf(gl, scene, mesh) {
  const T0 = performance.now(), times = {};
  const B = scene.bounds, ext = Math.max(...B.size);
  const cfg = scene.sdfClip || {};
  const h0 = +(param('clipVoxel') || cfg.voxel || Math.max(0.01, ext / 512));
  const hT = +(param('meshVoxel') || cfg.meshVoxel || h0);
  let NL = +(param('clipLevels') || cfg.levels || 0);
  if (!NL) { NL = 1; while (NL < 8 && (CLIP_N / 2) * h0 * 2 ** (NL - 1) < ext) NL++; }
  const moverMode = param('sdfMovers') || cfg.movers || 'clip';
  const lib = createFieldLib();
  let t = performance.now();
  const movers = await addMeshMovers(gl, lib, scene, hT);
  times.movers = Math.round(performance.now() - t); t = performance.now();
  // static parts
  const parts = mesh.parts?.length ? mesh.parts : [{ name: 'mesh', tri0: 0, nTri: mesh.indices.length / 3, matrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1] }];
  const outsideW = [...(mesh.outside || []), ...(scene.camera?.target ? [scene.camera.target] : [])];
  const shared = new Map();
  let partTris = 0, sharedHits = 0;
  // Prototype (LARGE_SCENES.md): distance-matched field resolution. clipLod=1: each part's field voxel is at least
  // the voxel of the finest clip level whose window (around the initial camera) reaches the part's box, so far
  // meshes bake coarse. clipCull=k: drop parts whose extent is < k voxels of that level (small far props).
  // Static (chosen once at load from the initial camera); see LARGE_SCENES.md for the streamed version.
  const clipLod = +(param('clipLod') ?? cfg.lod ?? 0), clipCull = +(param('clipCull') ?? cfg.cull ?? 0);
  const clipR = +(param('clipR') ?? 0);     // measurement aid: only parts within clipR m (Chebyshev) of the camera

  const camL = scene.camera?.eye || scene.camera?.target || B.min.map((v, a) => v + B.size[a] / 2);
  const lodStats = { culled: 0, culledTris: 0, perLevel: new Array(NL).fill(0) };
  const partLevel = part => {      // finest clip level whose window (minus a scroll margin) reaches the part's box
    const P = mesh.positions, I = mesh.indices, lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (let k = 3 * part.tri0; k < 3 * (part.tri0 + part.nTri); k++) {
      const i = 3 * I[k]; for (let a = 0; a < 3; a++) { const v = P[i + a]; if (v < lo[a]) lo[a] = v; if (v > hi[a]) hi[a] = v; } }
    const dInf = Math.max(...[0, 1, 2].map(a => Math.max(lo[a] - camL[a], 0, camL[a] - hi[a])));
    let L = 0; while (L < NL - 1 && dInf > (CLIP_N / 2 - 8) * h0 * 2 ** L) L++;
    return { L, E: Math.max(...hi.map((v, a) => v - lo[a])), dInf };
  };
  for (const part of parts) {
    if (!part.nTri) continue;
    let L = 0;
    if (clipLod || clipCull || clipR) {
      const r = partLevel(part); L = clipLod ? r.L : 0;
      if (clipR && r.dInf > clipR) { lodStats.culled++; lodStats.culledTris += part.nTri; continue; }
      if (clipCull && r.E < clipCull * h0 * 2 ** r.L) { lodStats.culled++; lodStats.culledTris += part.nTri; continue; }
      lodStats.perLevel[L]++;
    }
    const dec = decompose(part.matrix) || { R: ID3, t: [0, 0, 0], scale: [1, 1, 1] };
    const key = part.mesh !== undefined ? part.mesh + '|' + dec.scale.map(v => v.toFixed(5)).join() + '|' + L : null;
    let fs = key && shared.get(key);
    if (fs) sharedHits++;
    else {
      const src = partSource(mesh, part, dec.R, dec.t);
      const e = extentOf(src.positions);
      const h = Math.max(Math.min(hT, Math.max(hT / 4, Math.max(...e.size) / 24)), L ? h0 * 2 ** L : 0);
      fs = lib.addMesh(gl, src, { h, outside: outsideW.map(p => toLocal(dec.R, dec.t, p)) });
      if (key) shared.set(key, fs);
      partTris += part.nTri;
    }
    for (const f of fs) lib.addInstance(f, dec.R, dec.t, false, part.name);
    if (param('bakeLog') && performance.now() - (lodStats.logT || 0) > 2000) {   // progress (bakeLog=1)
      lodStats.logT = performance.now();
      console.log('sdf bake progress', JSON.stringify({ ms: Math.round(performance.now() - t), part: parts.indexOf(part), fields: lib.fields.length,
        bakes: lib.stats.bakes, denseMvox: Math.round(lib.stats.denseVoxels / 1e6), bakeMs: Math.round(lib.stats.bakeMs), compressMs: Math.round(lib.stats.compressMs), bricks: lib.mem().bricks }));
    }
  }
  syncGl(gl);
  times.fields = Math.round(performance.now() - t); t = performance.now();
  if (param('bakeLog')) console.log('sdf fields done', JSON.stringify(times), lib.mem().bricks);
  const gpuF = lib.upload(gl);
  syncGl(gl);
  times.upload = Math.round(performance.now() - t); t = performance.now();
  const uni = new Float32Array(20 * MAXMV);
  const st0 = { time: 0, lightOn: true };
  const moved0 = moverPoses(lib, movers, st0, uni);
  lib.uploadInstances(gl, 0, movers.length);
  const dynOf = () => movers.filter(m => m.on).map(m => ({ i: m.inst, box: lib.instances[m.inst].box }));
  const cam0 = scene.camera?.eye || scene.camera?.target || B.min.map((v, a) => v + B.size[a] / 2);
  const clip = createClipmap(gl, lib, { h0, levels: NL, cam: cam0 });
  if (moverMode === 'clip' && movers.length) clip.update(cam0, moved0, dynOf());
  syncGl(gl);
  times.clipInit = Math.round(performance.now() - t); t = performance.now();
  if (param('bakeLog')) console.log('sdf clip init done', JSON.stringify(times));
  const statics = lib.instances.map((_, i) => i).filter(i => !lib.instances[i].dynamic);
  const sdf = cpuInstanceSdf(lib, statics, clip.bvh, B);
  times.total = Math.round(performance.now() - T0);
  const matTex = materialTexture(gl, mesh.materials || []);
  const m = lib.mem();
  const info = {
    mode: 'clipmap', voxel: h0, meshVoxel: hT, levels: NL, clipRes: CLIP_N,
    levelVoxels: clip.levels.map(l => +l.h.toFixed(4)), levelExtent: clip.levels.map(l => +(l.h * CLIP_N).toFixed(2)),
    parts: parts.length, sharedParts: sharedHits, fields: lib.fields.length, chunkedFields: lib.fields.filter(f => f.chunks > 1).length, bakes: lib.stats.bakes, instances: lib.instances.length,
    meshMovers: movers.length, moverMode, bricks: m.bricks, clipLod, clipCull, clipR, lod: lodStats, denseBakedVoxels: lib.stats.denseVoxels, partTris,
    gpuMB: +(clip.gpuMB + gpuF.gpuMB).toFixed(1), gpuClipMB: +clip.gpuMB.toFixed(1), gpuFieldsMB: +gpuF.gpuMB.toFixed(1),
    cpuMB: +(m.poolCpuMB + m.indMB).toFixed(1),
    bakeMs: { ...times, bakeGpu: Math.round(lib.stats.bakeMs), compress: Math.round(lib.stats.compressMs) },
  };
  console.log('sdf:', JSON.stringify(info));
  const clipMovers = moverMode === 'clip';
  globalThis.SDF = undefined;   // set below (console/debug access)
  const api = {
    glsl: clipmapGlsl(movers.length > 0),
    sdf, info, mesh, lib, clip,
    grid: { h: h0, min: clip.window(0).min, dims: [CLIP_N, CLIP_N, CLIP_N], ext: [1, 1, 1].map(() => CLIP_N * h0) },
    lastUpdate: null,
    // Per frame, before the solver: scroll the clipmaps to state.camPos, move mesh movers (refresh their regions).
    update(state) {
      const moved = moverPoses(lib, movers, state, uni);
      if (moved.length) lib.uploadInstances(gl, 0, movers.length);
      const cam = state.camPos || cam0;
      api.lastUpdate = clip.update(cam, clipMovers ? moved : [], clipMovers ? dynOf() : []);
      api.grid.min = clip.window(0).min;
      return api.lastUpdate;
    },
    // Texture units 12 (clipmap), 13 (material table), 14 (field brick pool), 15 (field data).
    bind(gl, prog) {
      clip.bind(gl, prog, UNIT_VOL);
      gl.activeTexture(gl.TEXTURE0 + UNIT_MAT); gl.bindTexture(gl.TEXTURE_2D, matTex);
      gl.uniform1i(U(gl, prog, 'uSdfMat'), UNIT_MAT);
      lib.bind(gl, prog, U, UNIT_POOL, UNIT_FDATA);
      if (movers.length) {
        gl.uniform1i(U(gl, prog, 'uSdfMvN'), movers.length);
        gl.uniform4fv(U(gl, prog, 'uSdfMv'), uni);
        gl.uniform1i(U(gl, prog, 'uSdfMvClip'), clipMovers ? 1 : 0);
      }
    },
  };
  globalThis.SDF = api;
  return api;
}

export async function createSdf(gl, scene) {
  let mesh = scene.mesh;
  if (typeof mesh === 'function') mesh = await mesh();
  else if (mesh && typeof mesh.then === 'function') mesh = await mesh;
  let mode = param('sdf') || scene.sdfMode || 'baked';
  if (mesh) { if (mode !== 'clipmap') mode = 'baked'; }
  else if (mode === 'analytic') {
    console.log('sdf: analytic');
    return { glsl: ANALYTIC_GLSL, sdf: (x, y, z) => scene.sdf(x, y, z), bind() {}, info: { mode } };
  } else if (mode === 'clipmap') { console.log('sdf: clipmap mode needs a mesh scene; using baked'); mode = 'baked'; }
  if (mesh && !scene.bounds) scene.bounds = computeBounds(mesh);
  if (mode === 'clipmap') return createClipmapSdf(gl, scene, mesh);

  const res = +(param('sdfRes') || scene.sdfRes || (mesh ? 256 : 160));
  // scene.sdfBounds: optional bake region when solid geometry with openings (e.g. a window through a wall) extends
  // past scene.bounds; outside the volume solid stays solid, which would otherwise seal those openings.
  const grid = makeGrid(gl, scene.sdfBounds || scene.bounds, param('sdfRes') ? 0 : scene.sdfVoxel, res);
  const N = grid.dims[0] * grid.dims[1] * grid.dims[2];
  const t0 = performance.now();
  let vol, dist, times, stats = {};

  if (mesh) {
    const outside = [...(mesh.outside || []), ...(scene.camera?.target ? [scene.camera.target] : [])];
    const r = bakeMesh(gl, mesh, grid, { outside });
    dist = r.dist; times = r.times; stats = r.stats;
    const t = performance.now();
    vol = uploadVolume(gl, grid, dist, r.mat);
    times.upload2 = Math.round(performance.now() - t);
  } else {
    // GPU bake of sceneStatic straight into the RG16F volume, then read back the distance channel.
    times = {};
    let t = performance.now();
    const prog = program(gl, VS_FULL, HEADER + scene.glsl + FS_BAKE);
    vol = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_3D, vol);
    gl.texStorage3D(gl.TEXTURE_3D, 1, gl.RG16F, ...grid.dims);
    setVolParams(gl);
    gl.useProgram(prog);
    gl.uniform3fv(U(gl, prog, 'uMin'), grid.min); gl.uniform1f(U(gl, prog, 'uH'), grid.h);
    renderSlices(gl, prog, [vol], grid.dims);
    const px = new Uint8Array(4); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
    times.gpu = Math.round(performance.now() - t); t = performance.now();
    dist = new Float32Array(N);
    const sxy = grid.dims[0] * grid.dims[1];
    readSlices(gl, vol, grid.dims, 'float', (buf, z) => { for (let i = 0; i < sxy; i++) dist[z * sxy + i] = buf[4 * i]; });
    times.readback = Math.round(performance.now() - t);
    gl.deleteProgram(prog);
  }
  times.total = Math.round(performance.now() - t0);
  const matTex = materialTexture(gl, mesh?.materials || []);
  // mesh movers (mesh scenes): their own fields, evaluated directly by sdfMeshMovers()
  let lib = null, movers = [], uni = null;
  if (mesh && (scene.movers || []).some(m => m.mesh)) {
    lib = createFieldLib();
    movers = await addMeshMovers(gl, lib, scene, grid.h / 2);
    lib.upload(gl);
    uni = new Float32Array(20 * MAXMV);
    moverPoses(lib, movers, { time: 0, lightOn: true }, uni);
  }

  const info = {
    mode, voxel: +grid.h.toFixed(4), dims: grid.dims, voxels: N,
    gpuMB: +(N * 4 / 1048576 + (lib ? lib.gpu.gpuMB : 0)).toFixed(1), cpuMB: +(dist.byteLength / 1048576).toFixed(1),
    bakeMs: times, ...stats, meshMovers: movers.length,
  };
  console.log('sdf:', JSON.stringify(info));

  return {
    glsl: bakedGlsl(mode, !!mesh, movers.length > 0),
    sdf: cpuSampler(dist, grid),
    info, grid, mesh, lib,
    update(state) { if (movers.length) { moverPoses(lib, movers, state, uni); lib.uploadInstances(gl, 0, movers.length); } return null; },
    // Texture units 12 (volume), 13 (mesh material table), 14/15 (mesh mover fields, if any).
    bind(gl, prog) {
      gl.activeTexture(gl.TEXTURE0 + UNIT_VOL); gl.bindTexture(gl.TEXTURE_3D, vol);
      gl.uniform1i(U(gl, prog, 'uSdfVol'), UNIT_VOL);
      gl.activeTexture(gl.TEXTURE0 + UNIT_MAT); gl.bindTexture(gl.TEXTURE_2D, matTex);
      gl.uniform1i(U(gl, prog, 'uSdfMat'), UNIT_MAT);
      gl.uniform3fv(U(gl, prog, 'uSdfMin'), grid.min);
      gl.uniform3fv(U(gl, prog, 'uSdfExt'), grid.ext);
      gl.uniform1f(U(gl, prog, 'uSdfH'), grid.h);
      gl.uniform3i(U(gl, prog, 'uSdfDims'), ...grid.dims);
      if (lib) {
        lib.bind(gl, prog, U, UNIT_POOL, UNIT_FDATA);
        gl.uniform1i(U(gl, prog, 'uSdfMvN'), movers.length);
        gl.uniform4fv(U(gl, prog, 'uSdfMv'), uni);
        gl.uniform1i(U(gl, prog, 'uSdfMvClip'), 0);
      }
    },
  };
}
