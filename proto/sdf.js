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
// Options (scene fields, overridable from the URL for comparisons):
//   scene.sdfMode / ?sdf=   'baked' (default) | 'hybrid' (baked far from surfaces, exact sceneStatic within
//                           2 voxels: analytic scenes only) | 'analytic' (v1 behaviour, no bake; analytic only)
//   scene.sdfVoxel          voxel size in metres (takes precedence), or
//   scene.sdfRes / ?sdfRes= voxels along the longest bounds axis (default 160 analytic, 256 mesh)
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

const UNIT_VOL = 12, UNIT_MAT = 13;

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
function bakedGlsl(mode, mesh) {
  const hybrid = mode === 'hybrid';
  return `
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
void sdfMeshMaterial(float id, out vec3 alb, out vec3 em, out float rough, out float metal){
  int i=int(id+.5); vec4 a=texelFetch(uSdfMat,ivec2(2*i,0),0), b=texelFetch(uSdfMat,ivec2(2*i+1,0),0);
  alb=a.rgb; rough=a.a; em=b.rgb; metal=b.a;
}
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
  for(int i=0;i<192;i++){
    float d=mapD(ro+rd*t);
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

export async function createSdf(gl, scene) {
  let mesh = scene.mesh;
  if (typeof mesh === 'function') mesh = await mesh();
  else if (mesh && typeof mesh.then === 'function') mesh = await mesh;
  let mode = param('sdf') || scene.sdfMode || 'baked';
  if (mesh) mode = 'baked';
  else if (mode === 'analytic') {
    console.log('sdf: analytic');
    return { glsl: ANALYTIC_GLSL, sdf: (x, y, z) => scene.sdf(x, y, z), bind() {}, info: { mode } };
  }
  if (mesh && !scene.bounds) scene.bounds = computeBounds(mesh);

  const res = +(param('sdfRes') || scene.sdfRes || (mesh ? 256 : 160));
  const grid = makeGrid(gl, scene.bounds, param('sdfRes') ? 0 : scene.sdfVoxel, res);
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

  const info = {
    mode, voxel: +grid.h.toFixed(4), dims: grid.dims, voxels: N,
    gpuMB: +(N * 4 / 1048576).toFixed(1), cpuMB: +(dist.byteLength / 1048576).toFixed(1),
    bakeMs: times, ...stats,
  };
  console.log('sdf:', JSON.stringify(info));

  return {
    glsl: bakedGlsl(mode, !!mesh),
    sdf: cpuSampler(dist, grid),
    info, grid, mesh,
    // Texture units 12 (volume) and 13 (mesh material table).
    bind(gl, prog) {
      gl.activeTexture(gl.TEXTURE0 + UNIT_VOL); gl.bindTexture(gl.TEXTURE_3D, vol);
      gl.uniform1i(U(gl, prog, 'uSdfVol'), UNIT_VOL);
      gl.activeTexture(gl.TEXTURE0 + UNIT_MAT); gl.bindTexture(gl.TEXTURE_2D, matTex);
      gl.uniform1i(U(gl, prog, 'uSdfMat'), UNIT_MAT);
      gl.uniform3fv(U(gl, prog, 'uSdfMin'), grid.min);
      gl.uniform3fv(U(gl, prog, 'uSdfExt'), grid.ext);
      gl.uniform1f(U(gl, prog, 'uSdfH'), grid.h);
      gl.uniform3i(U(gl, prog, 'uSdfDims'), ...grid.dims);
    },
  };
}
