// GPU signed-distance bake for triangle meshes (scene.mesh). Used by sdf.js.
//
// Pipeline (grid = voxel centres gmin + (i+.5)h, dims ≤ 1023 per axis):
//   1. CPU: drop degenerate triangles, bin triangles into 4³-voxel bricks (AABB expanded by the seed band,
//      culled by brick-vs-plane distance). Upload triangles (RGBA32F, 3 texels each), brick table, lists.
//   2. GPU seed pass (per 3D-texture slice, MRT): every voxel within BAND·h of a triangle finds its exact
//      nearest triangle among its brick's list -> seedTri (R32I), and seeds the JFA field with its own coords.
//   3. GPU 3D jump flooding (R32I, packed seed voxel coords): steps N/2 … 1, plus one extra step of 1.
//   4. GPU distance pass: exact point-triangle distance to the propagated seed's triangle, signed by which
//      side of that triangle's plane the voxel lies on ("local side") -> RG16F (u·side, material id).
//   5. CPU (after readback): robust sign. Voxels with u < 0.55h are "surface" voxels: they keep the local
//      side sign (exact nearest triangle, works for sheets and convex/concave edges). All other voxels are
//      split into 6-connected components by flood fill (surface voxels separate them watertightly), and each
//      component gets ONE sign by majority of its voxels' local sides (camera target / mesh.outside points
//      force a component to "outside"). This tolerates holes, inconsistent normals and single-sided sheets
//      without ever creating phantom zero crossings in empty space.
//   6. Upload RG16F (signed distance, material id) with linear filtering: the runtime field.
import { HEADER, VS_FULL, program, U } from '../gl.js';

const TW = 4096;        // width of the triangle / list textures
const B = 4;            // brick size in voxels
const BAND = 0.9;       // seed band, in voxels (> half diagonal 0.866, so every triangle seeds >= 1 voxel)
const SURF = 0.55;      // surface-voxel threshold, in voxels (>= 0.5 keeps flood fill watertight)

const GLSL_COMMON = `
precision highp isampler2D; precision highp isampler3D;
uniform sampler2D uTri; uniform vec3 uMin; uniform float uH; uniform int uZ; uniform ivec3 uDims;
vec3 voxP(ivec3 v){ return uMin+(vec3(v)+.5)*uH; }
vec4 triTexel(int i){ return texelFetch(uTri, ivec2(i%${TW}, i/${TW}), 0); }
void getTri(int t, out vec3 a, out vec3 b, out vec3 c){ a=triTexel(3*t).xyz; b=triTexel(3*t+1).xyz; c=triTexel(3*t+2).xyz; }
float dot2(vec3 v){ return dot(v,v); }
// squared distance point-triangle (Inigo Quilez)
float udTri2(vec3 p, vec3 a, vec3 b, vec3 c){
  vec3 ba=b-a, pa=p-a, cb=c-b, pb=p-b, ac=a-c, pc=p-c, nor=cross(ba,ac);
  return (sign(dot(cross(ba,nor),pa))+sign(dot(cross(cb,nor),pb))+sign(dot(cross(ac,nor),pc))<2.)
    ? min(min(dot2(ba*clamp(dot(ba,pa)/dot2(ba),0.,1.)-pa), dot2(cb*clamp(dot(cb,pb)/dot2(cb),0.,1.)-pb)),
          dot2(ac*clamp(dot(ac,pc)/dot2(ac),0.,1.)-pc))
    : dot(nor,pa)*dot(nor,pa)/dot2(nor);
}
int packV(ivec3 v){ return v.x | (v.y<<10) | (v.z<<20); }
ivec3 unpackV(int s){ return ivec3(s&1023, (s>>10)&1023, s>>20); }
`;

const FS_SEED = `
uniform isampler3D uBrick; uniform isampler2D uList; uniform float uBand2;
layout(location=0) out ivec4 oTri; layout(location=1) out ivec4 oJ;
void main(){
  ivec3 v=ivec3(ivec2(gl_FragCoord.xy),uZ); vec3 p=voxP(v);
  ivec2 bc=texelFetch(uBrick, v/${B}, 0).xy;
  float best=uBand2; int bt=-1;
  for(int i=0;i<bc.y;i++){
    int k=bc.x+i; int t=texelFetch(uList, ivec2(k%${TW}, k/${TW}), 0).x;
    vec3 a,b,c; getTri(t,a,b,c); float d=udTri2(p,a,b,c);
    if(d<best){best=d;bt=t;}
  }
  oTri=ivec4(bt,0,0,0); oJ=ivec4(bt>=0?packV(v):-1,0,0,0);
}`;

const FS_JFA = `
uniform isampler3D uJ; uniform int uStep;
out ivec4 o;
void main(){
  ivec3 v=ivec3(ivec2(gl_FragCoord.xy),uZ); int best=-1, bd=0x7fffffff;
  for(int dz=-1;dz<=1;dz++) for(int dy=-1;dy<=1;dy++) for(int dx=-1;dx<=1;dx++){
    ivec3 n=v+ivec3(dx,dy,dz)*uStep;
    if(any(lessThan(n,ivec3(0)))||any(greaterThanEqual(n,uDims))) continue;
    int s=texelFetch(uJ,n,0).x; if(s<0) continue;
    ivec3 d=unpackV(s)-v; int dd=d.x*d.x+d.y*d.y+d.z*d.z;
    if(dd<bd){bd=dd;best=s;}
  }
  o=ivec4(best,0,0,0);
}`;

const FS_DIST = `
uniform isampler3D uJ, uSeedTri;
out vec4 o;
void main(){
  ivec3 v=ivec3(ivec2(gl_FragCoord.xy),uZ);
  int s=texelFetch(uJ,v,0).x;
  if(s<0){ o=vec4(6e4,0,0,0); return; }
  int t=texelFetch(uSeedTri,unpackV(s),0).x;
  vec3 a,b,c; getTri(t,a,b,c); vec3 p=voxP(v);
  float d=sqrt(udTri2(p,a,b,c));
  float side=dot(p-a,cross(b-a,c-a))>=0.?1.:-1.;
  o=vec4(d*side,triTexel(3*t).w,0,0);   // (locally signed distance, material id)
}`;

function tex3D(gl, fmt, dims, filter) {
  const t = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_3D, t);
  gl.texStorage3D(gl.TEXTURE_3D, 1, fmt, dims[0], dims[1], dims[2]);
  for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_3D, p, filter || gl.NEAREST);
  for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, p, gl.CLAMP_TO_EDGE);
  return t;
}
function tex2D(gl, fmt, w, h, format, type, data) {
  const t = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texImage2D(gl.TEXTURE_2D, 0, fmt, w, h, 0, format, type, data);
  for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.NEAREST);
  for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, p, gl.CLAMP_TO_EDGE);
  return t;
}
function bind(gl, prog, name, unit, t, target) {
  gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(target, t); gl.uniform1i(U(gl, prog, name), unit);
}

// Draw a fullscreen triangle into every z slice of the given 3D textures (MRT if several).
export function renderSlices(gl, prog, targets, dims, perSlice) {
  const fb = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
  gl.drawBuffers(targets.map((_, i) => gl.COLOR_ATTACHMENT0 + i));
  gl.viewport(0, 0, dims[0], dims[1]);
  gl.bindVertexArray(gl.fullVao);
  gl.disable(gl.DEPTH_TEST); gl.disable(gl.BLEND); gl.disable(gl.SCISSOR_TEST);
  const uz = U(gl, prog, 'uZ');
  for (let z = 0; z < dims[2]; z++) {
    targets.forEach((t, i) => gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, t, 0, z));
    gl.uniform1i(uz, z);
    if (perSlice) perSlice(z);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.deleteFramebuffer(fb);
}

// Read a 3D texture back. kind 'float' (RGBA/FLOAT) or 'int' (RGBA_INTEGER/INT). Slices are copied into a
// pixel-pack buffer in chunks (~64 MB) so the GPU is synced once per chunk, not once per slice.
// pick(sliceBuf, z) consumes each slice (4 components per texel).
export function readSlices(gl, tex, dims, kind, pick) {
  const fb = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
  const n = dims[0] * dims[1] * 4, sliceBytes = n * 4;
  const per = Math.max(1, Math.min(dims[2], Math.floor((64 << 20) / sliceBytes)));
  const pbo = gl.createBuffer();
  gl.bindBuffer(gl.PIXEL_PACK_BUFFER, pbo);
  gl.bufferData(gl.PIXEL_PACK_BUFFER, per * sliceBytes, gl.STREAM_READ);
  const all = kind === 'int' ? new Int32Array(per * n) : new Float32Array(per * n);
  for (let z0 = 0; z0 < dims[2]; z0 += per) {
    const cnt = Math.min(per, dims[2] - z0);
    for (let k = 0; k < cnt; k++) {
      gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, tex, 0, z0 + k);
      gl.readPixels(0, 0, dims[0], dims[1], kind === 'int' ? gl.RGBA_INTEGER : gl.RGBA, kind === 'int' ? gl.INT : gl.FLOAT, k * sliceBytes);
    }
    gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, all, 0, cnt * n);
    for (let k = 0; k < cnt; k++) pick(all.subarray(k * n, (k + 1) * n), z0 + k);
  }
  gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
  gl.deleteBuffer(pbo);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.deleteFramebuffer(fb);
}

function syncGpuNow(gl) { const px = new Uint8Array(4); gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px); }

let progs = null;
function programs(gl) {
  if (!progs) {
    const pre = HEADER + GLSL_COMMON;
    progs = { seed: program(gl, VS_FULL, pre + FS_SEED), jfa: program(gl, VS_FULL, pre + FS_JFA), dist: program(gl, VS_FULL, pre + FS_DIST) };
  }
  return progs;
}

// mesh: { positions, indices, triMat }, grid: { min, h, dims }, opts: { outside: [[x,y,z]...], sync = true }
// opts.sync = false skips the per-stage GPU syncs (they only make the stage timings meaningful; the per-mesh field
// bakes in mesh/fields.js run hundreds of small bakes and skip them).
// Returns { dist: Float32Array (signed, per voxel x+nx*(y+ny*z)), mat: Float32Array, times, stats }.
export function bakeMesh(gl, mesh, grid, opts = {}) {
  const T0 = performance.now(), times = {};
  const lap = (k, t) => { times[k] = Math.round(performance.now() - t); return performance.now(); };
  const { min: gmin, h, dims } = grid;
  const [nx, ny, nz] = dims;
  const syncGpu = opts.sync === false ? () => {} : syncGpuNow;
  if (Math.max(nx, ny, nz) > 1023) throw new Error('sdf grid too large (max 1023 per axis)');
  const P = mesh.positions, I = mesh.indices, M = mesh.triMat;
  const nTriIn = I.length / 3;

  // 1. triangles (drop degenerate) + brick binning
  let t = performance.now();
  const keep = new Int32Array(nTriIn); let nT = 0;
  for (let k = 0; k < nTriIn; k++) {
    const a = I[3 * k] * 3, b = I[3 * k + 1] * 3, c = I[3 * k + 2] * 3;
    const ux = P[b] - P[a], uy = P[b + 1] - P[a + 1], uz = P[b + 2] - P[a + 2];
    const vx = P[c] - P[a], vy = P[c + 1] - P[a + 1], vz = P[c + 2] - P[a + 2];
    const cx = uy * vz - uz * vy, cy = uz * vx - ux * vz, cz = ux * vy - uy * vx;
    if (cx * cx + cy * cy + cz * cz > 1e-16) keep[nT++] = k;
  }
  const triRows = Math.ceil(nT * 3 / TW);
  const triData = new Float32Array(TW * triRows * 4);
  for (let j = 0; j < nT; j++) {
    const k = keep[j];
    for (let v = 0; v < 3; v++) {
      const i = I[3 * k + v] * 3, o = (3 * j + v) * 4;
      triData[o] = P[i]; triData[o + 1] = P[i + 1]; triData[o + 2] = P[i + 2];
    }
    triData[(3 * j) * 4 + 3] = M ? M[k] : 0;
  }
  const bd = [Math.ceil(nx / B), Math.ceil(ny / B), Math.ceil(nz / B)];
  const nBricks = bd[0] * bd[1] * bd[2];
  const count = new Int32Array(nBricks);
  const band = BAND * h, bh = (B - 1) * h * 0.8661 + band; // brick half-diagonal (voxel centres) + band
  const range = new Int32Array(6);
  const triRange = (j) => {
    const o = 12 * j;
    for (let ax = 0; ax < 3; ax++) {
      const lo = Math.min(triData[o + ax], triData[o + 4 + ax], triData[o + 8 + ax]) - band;
      const hi = Math.max(triData[o + ax], triData[o + 4 + ax], triData[o + 8 + ax]) + band;
      const i0 = Math.max(0, Math.ceil((lo - gmin[ax]) / h - 0.5)), i1 = Math.min(dims[ax] - 1, Math.floor((hi - gmin[ax]) / h - 0.5));
      if (i1 < i0) return false;
      range[ax] = (i0 / B) | 0; range[3 + ax] = (i1 / B) | 0;
    }
    return true;
  };
  const visit = (j, fn) => {
    if (!triRange(j)) return;
    const o = 12 * j;
    const ax = triData[o], ay = triData[o + 1], az = triData[o + 2];
    let nxx = (triData[o + 5] - ay) * (triData[o + 10] - az) - (triData[o + 6] - az) * (triData[o + 9] - ay);
    let nyy = (triData[o + 6] - az) * (triData[o + 8] - ax) - (triData[o + 4] - ax) * (triData[o + 10] - az);
    let nzz = (triData[o + 4] - ax) * (triData[o + 9] - ay) - (triData[o + 5] - ay) * (triData[o + 8] - ax);
    const l = Math.hypot(nxx, nyy, nzz); nxx /= l; nyy /= l; nzz /= l;
    for (let bz = range[2]; bz <= range[5]; bz++) for (let by = range[1]; by <= range[4]; by++) for (let bx = range[0]; bx <= range[3]; bx++) {
      const cx = gmin[0] + (bx * B + (B - 1) / 2 + 0.5) * h, cy = gmin[1] + (by * B + (B - 1) / 2 + 0.5) * h, cz = gmin[2] + (bz * B + (B - 1) / 2 + 0.5) * h;
      if (Math.abs((cx - ax) * nxx + (cy - ay) * nyy + (cz - az) * nzz) > bh) continue;
      fn(bx + bd[0] * (by + bd[1] * bz));
    }
  };
  for (let j = 0; j < nT; j++) visit(j, b => count[b]++);
  const brick = new Int32Array(nBricks * 2);
  let total = 0;
  for (let b = 0; b < nBricks; b++) { brick[2 * b] = total; brick[2 * b + 1] = count[b]; total += count[b]; }
  const listRows = Math.max(1, Math.ceil(total / TW));
  const list = new Int32Array(TW * listRows);
  const fill = new Int32Array(nBricks);
  for (let j = 0; j < nT; j++) visit(j, b => { list[brick[2 * b] + fill[b]++] = j; });
  t = lap('binCpu', t);

  // upload
  const pr = programs(gl);
  const triTex = tex2D(gl, gl.RGBA32F, TW, triRows, gl.RGBA, gl.FLOAT, triData);
  const listTex = tex2D(gl, gl.R32I, TW, listRows, gl.RED_INTEGER, gl.INT, list);
  const brickTex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_3D, brickTex);
  gl.texImage3D(gl.TEXTURE_3D, 0, gl.RG32I, bd[0], bd[1], bd[2], 0, gl.RG_INTEGER, gl.INT, brick);
  for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_3D, p, gl.NEAREST);
  const seedTri = tex3D(gl, gl.R32I, dims), jA = tex3D(gl, gl.R32I, dims), jB = tex3D(gl, gl.R32I, dims);
  const setCommon = (p) => {
    gl.useProgram(p);
    bind(gl, p, 'uTri', 0, triTex, gl.TEXTURE_2D);
    gl.uniform3fv(U(gl, p, 'uMin'), gmin); gl.uniform1f(U(gl, p, 'uH'), h); gl.uniform3i(U(gl, p, 'uDims'), nx, ny, nz);
  };
  syncGpu(gl); t = lap('upload', t);

  // 2. seed
  setCommon(pr.seed);
  bind(gl, pr.seed, 'uBrick', 1, brickTex, gl.TEXTURE_3D);
  bind(gl, pr.seed, 'uList', 2, listTex, gl.TEXTURE_2D);
  gl.uniform1f(U(gl, pr.seed, 'uBand2'), band * band);
  renderSlices(gl, pr.seed, [seedTri, jA], dims);
  syncGpu(gl); t = lap('seed', t);

  // 3. JFA
  setCommon(pr.jfa);
  let src = jA, dst = jB, passes = 0;
  const steps = [];
  for (let s = 1 << Math.ceil(Math.log2(Math.max(nx, ny, nz))) - 1; s >= 1; s >>= 1) steps.push(s);
  steps.push(1);
  for (const s of steps) {
    gl.uniform1i(U(gl, pr.jfa, 'uStep'), s);
    bind(gl, pr.jfa, 'uJ', 1, src, gl.TEXTURE_3D);
    renderSlices(gl, pr.jfa, [dst], dims);
    [src, dst] = [dst, src]; passes++;
  }
  gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_3D, null);
  syncGpu(gl); t = lap('jfa', t);

  // 4. distance to the propagated triangle, signed by its plane side
  gl.deleteTexture(dst);                       // free the spare JFA buffer before allocating the output
  const out = tex3D(gl, gl.RG16F, dims);
  setCommon(pr.dist);
  bind(gl, pr.dist, 'uJ', 1, src, gl.TEXTURE_3D);
  bind(gl, pr.dist, 'uSeedTri', 2, seedTri, gl.TEXTURE_3D);
  renderSlices(gl, pr.dist, [out], dims);
  syncGpu(gl); t = lap('dist', t);

  // readback
  const N = nx * ny * nz, sxy = nx * ny;
  const dist = new Float32Array(N), mat = new Uint16Array(N);
  readSlices(gl, out, dims, 'float', (buf, z) => {
    const o = z * sxy;
    for (let i = 0; i < sxy; i++) { dist[o + i] = buf[4 * i]; mat[o + i] = buf[4 * i + 1]; }
  });
  for (const x of [triTex, listTex, brickTex, seedTri, src, out]) gl.deleteTexture(x);
  t = lap('readback', t);

  // 5. sign: flood-fill components of non-surface voxels, majority of local sides per component
  const surf = Math.max(SURF * h, opts.surfMin || 0);   // opts.surfMin (m): close modelling gaps up to ~2·surfMin for the flood fill
  const label = new Int32Array(N).fill(-1);
  const queue = new Int32Array(N);
  const votes = [];  // per component: [pos, neg, forcedOutside, hintPos, hintNeg]
  const hint = opts.signHint;   // optional (x,y,z voxel) -> +1 / -1 / 0: a globally consistent sign (e.g. a coarse
                                // bake of the whole mesh) that overrides the local majority when it is confident
  for (let s0 = 0; s0 < N; s0++) {
    if (label[s0] >= 0 || Math.abs(dist[s0]) < surf) continue;
    const c = votes.length; let pos = 0, neg = 0, hp = 0, hn = 0, qh = 0, qt = 0;
    label[s0] = c; queue[qt++] = s0;
    while (qh < qt) {
      const i = queue[qh++];
      if (dist[i] >= 0) pos++; else neg++;
      const x = i % nx, y = ((i / nx) | 0) % ny, z = (i / sxy) | 0;
      if (hint && (i & 3) === 0) { const s = hint(x, y, z); if (s > 0) hp += 4; else if (s < 0) hn += 4; }   // every 4th voxel
      if (x > 0) { const j = i - 1; if (label[j] < 0 && Math.abs(dist[j]) >= surf) { label[j] = c; queue[qt++] = j; } }
      if (x < nx - 1) { const j = i + 1; if (label[j] < 0 && Math.abs(dist[j]) >= surf) { label[j] = c; queue[qt++] = j; } }
      if (y > 0) { const j = i - nx; if (label[j] < 0 && Math.abs(dist[j]) >= surf) { label[j] = c; queue[qt++] = j; } }
      if (y < ny - 1) { const j = i + nx; if (label[j] < 0 && Math.abs(dist[j]) >= surf) { label[j] = c; queue[qt++] = j; } }
      if (z > 0) { const j = i - sxy; if (label[j] < 0 && Math.abs(dist[j]) >= surf) { label[j] = c; queue[qt++] = j; } }
      if (z < nz - 1) { const j = i + sxy; if (label[j] < 0 && Math.abs(dist[j]) >= surf) { label[j] = c; queue[qt++] = j; } }
    }
    votes.push([pos, neg, 0, hp, hn]);
  }
  for (const q of opts.outside || []) {
    const v = q.map((x, a) => Math.floor((x - gmin[a]) / h));
    if (v.some((x, a) => x < 0 || x >= dims[a])) continue;
    const l = label[v[0] + nx * (v[1] + ny * v[2])];
    if (l >= 0) votes[l][2] = 1;
  }
  const compSign = new Int8Array(votes.length);
  let flipped = 0;
  votes.forEach((v, c) => {
    const n = v[0] + v[1], hv = v[3] + v[4];
    compSign[c] = v[2] ? 1 : hv >= Math.max(8, 0.05 * n) ? (v[3] >= v[4] ? 1 : -1) : v[0] >= v[1] ? 1 : -1;
  });
  for (let i = 0; i < N; i++) {
    const l = label[i];
    if (l < 0) continue;
    const d = Math.abs(dist[i]) * compSign[l];
    if ((d < 0) !== (dist[i] < 0)) flipped++;
    dist[i] = d;
  }
  t = lap('signCpu', t);

  times.total = Math.round(performance.now() - T0);
  return {
    dist, mat, times,
    stats: { trisIn: nTriIn, tris: nT, bricks: nBricks, listEntries: total, jfaPasses: passes, components: votes.length, flippedVoxels: flipped,
      gpuTransientPeakMB: +((N * 12 + triData.byteLength + list.byteLength + brick.byteLength) / 1048576).toFixed(1) },
  };
}
