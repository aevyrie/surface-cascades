// Mesh G-buffer by vertex pulling: the static mesh in world space, the mesh movers' triangles in their own frame,
// posed by mv, and skinned meshes by linear-blend skinning (vs_skin) (raster.rs).
// proj: tan_h, aspect, near, coplanar angle (project_ranked); jit.xy: TAA offset (NDC); mv: per mover (raster.rs MAX_MV = 8), world-from-local
// rows (zero while it is off); opts.x: base-colour textures on (1) or off (0: no textured albedo in the G-buffer, so
// primary pixels take the material's mean albedo, as the GI does), opts.yz: the image's size in pixels
// prev_*: the last frame's camera and mover rows, for the motion of what moves; eye.w, prev_eye.w: tan_h
// Prepended: camera.wgsl.
struct RasterU {
  eye: vec4f, rt: vec4f, up: vec4f, fw: vec4f, proj: vec4f, jit: vec4f, opts: vec4f,
  prev_eye: vec4f, prev_rt: vec4f, prev_up: vec4f, prev_fw: vec4f, mv: array<vec4f, 24>, prev_mv: array<vec4f, 24>,
}
@group(0) @binding(0) var<uniform> ru: RasterU;
@group(0) @binding(1) var<storage, read> vpos: array<vec4f>;   // (pos, u)
@group(0) @binding(2) var<storage, read> vnrm: array<vec4f>;   // (normal, v)
@group(0) @binding(3) var<storage, read> vmat: array<u32>;    // material per vertex (indexed draw) | (mover + 1) << 16 | coplanar rank << 20
@group(0) @binding(4) var<storage, read> mats: array<vec4f>;   // 2 per material: baseColorFactor, (layer or -1, alpha cutoff or -1, bucket, -)
@group(0) @binding(5) var base_samp: sampler;
// skinned meshes (skin.rs): 5 per vertex: (pos, u), (normal, v), joints, weights, (material, -, -, -) in the bind pose;
// 3 vertex indices per triangle; this frame's skinning matrices (joint world × inverse bind), then the last one's
@group(0) @binding(6) var<storage, read> skin_vtx: array<vec4f>;
@group(0) @binding(7) var<storage, read> skin_idx: array<u32>;
@group(0) @binding(8) var<storage, read> joints: array<mat4x4f>;
// base-colour textures by size (raster.rs TEX_BUCKETS): bucket k holds 64 << k square images
@group(0) @binding(9) var base_t0: texture_2d_array<f32>;
@group(0) @binding(10) var base_t1: texture_2d_array<f32>;
@group(0) @binding(11) var base_t2: texture_2d_array<f32>;
@group(0) @binding(12) var base_t3: texture_2d_array<f32>;
@group(0) @binding(13) var base_t4: texture_2d_array<f32>;
@group(0) @binding(14) var base_t5: texture_2d_array<f32>;
@group(0) @binding(15) var base_t6: texture_2d_array<f32>;
@group(0) @binding(16) var base_t7: texture_2d_array<f32>;

struct VOut { @builtin(position) pos: vec4f, @location(0) p: vec3f, @location(1) n: vec3f, @location(2) uv: vec2f, @location(3) @interpolate(flat) mat: u32 }

@vertex
fn vs(@builtin(vertex_index) k: u32) -> VOut {
  let a = vpos[k]; let b = vnrm[k]; let mw = vmat[k];
  var o: VOut;
  o.p = a.xyz; o.n = b.xyz; o.uv = vec2f(a.w, b.w); o.mat = mw & 0xffffu;
  o.pos = project_ranked(o.p, o.n, mw >> 20u);
  return o;
}
// what moves: a VOut and where the point was in the last frame
struct VMoving {
  @builtin(position) pos: vec4f, @location(0) p: vec3f, @location(1) n: vec3f, @location(2) uv: vec2f, @location(3) @interpolate(flat) mat: u32,
  @location(4) prev: vec3f,
}
@vertex
fn vs_mover(@builtin(vertex_index) k: u32) -> VMoving {
  let a = vec4f(vpos[k].xyz, 1.); let b = vnrm[k]; let mw = vmat[k]; let i = 3u * ((mw >> 16u) & 15u) - 3u;
  let r0 = ru.mv[i]; let r1 = ru.mv[i + 1u]; let r2 = ru.mv[i + 2u];
  var o: VMoving;
  o.p = vec3f(dot(r0, a), dot(r1, a), dot(r2, a));
  o.prev = vec3f(dot(ru.prev_mv[i], a), dot(ru.prev_mv[i + 1u], a), dot(ru.prev_mv[i + 2u], a));
  o.n = vec3f(dot(r0.xyz, b.xyz), dot(r1.xyz, b.xyz), dot(r2.xyz, b.xyz));
  o.uv = vec2f(vpos[k].w, b.w); o.mat = mw & 0xffffu;
  o.pos = project_ranked(o.p, o.n, mw >> 20u);
  return o;
}
// A surface in front of rank others it is coplanar with (raster.rs coplanar_ranks) takes the depth of a plane rank * s
// nearer along its normal. The nearer plane's reversed depth is the plane's own times 1 + s / c, c the eye's distance from
// it, at every pixel, so a flat surface stays flat. s covers what tells two triangles of one plane apart: the rounding of
// positions, and the rasterizer's rounding of vertices, a fixed angle of the pixel's distance. That is under a pixel's
// 1/128 for each rank, so nothing hidden comes into view. Seen edge-on, c is at least 1/50 of the distance.
fn project_ranked(p: vec3f, n: vec3f, rank: u32) -> vec4f {
  var o = project(p);
  if (rank > 0u) {
    let d = p - ru.eye.xyz; let r = length(d); let a = abs(p) + abs(ru.eye.xyz);
    let s = ru.proj.w * r + 1.2e-7 * max(a.x, max(a.y, a.z));
    o.z *= 1. + f32(rank) * s / max(abs(dot(d, normalize(n))), .02 * r);
  }
  return o;
}
// Reversed depth without a far plane: near / w, 1 at the near plane and 0 at infinity. A float is finest near 0, where the
// far distances land, so surfaces separate at the same fraction of their distance everywhere.
fn project(p: vec3f) -> vec4f {
  let d = p - ru.eye.xyz; let w = dot(d, ru.fw.xyz);
  return vec4f(dot(d, ru.rt.xyz) / (ru.proj.x * ru.proj.y) + ru.jit.x * w, dot(d, ru.up.xyz) / ru.proj.x + ru.jit.y * w, ru.proj.z, w);
}
// linear-blend skinning: Σ wⱼ Mⱼ applied to the bind-pose position and normal
fn skin_matrix(j: vec4u, w: vec4f) -> mat4x4f { return joints[j.x] * w.x + joints[j.y] * w.y + joints[j.z] * w.z + joints[j.w] * w.w; }
@vertex
fn vs_skin(@builtin(vertex_index) k: u32) -> VMoving {
  let v = 5u * skin_idx[k];
  let a = skin_vtx[v]; let b = skin_vtx[v + 1u]; let j = vec4u(skin_vtx[v + 2u]); let w = skin_vtx[v + 3u];
  let M = skin_matrix(j, w); let M0 = skin_matrix(j + arrayLength(&joints) / 2u, w);
  var o: VMoving;
  o.prev = (M0 * vec4f(a.xyz, 1.)).xyz;
  o.p = (M * vec4f(a.xyz, 1.)).xyz; o.n = (M * vec4f(b.xyz, 0.)).xyz; o.uv = vec2f(a.w, b.w); o.mat = u32(skin_vtx[v + 4u].x);
  o.pos = project(o.p);
  return o;
}

// distance along the pixel's ray; normal, material id + 1; albedo, textured flag; the surface's own motion, written by
// what stands still as well (raster.rs GBUF_FORMATS)
struct FOut { @location(0) o0: f32, @location(1) o1: vec4f, @location(2) o2: vec4f, @location(3) o3: vec2f }

// The texel of the material's base-colour layer (layer 0 of bucket 0, unused, for untextured materials), filtered over the
// pixel's footprint in uv: up to ANISO trilinear samples as wide as its short side, along its long side. The samplers'
// own anisotropic filtering differs between GPUs (some give up on it with explicit derivatives, and a floor or a line
// along a wall blurs away), so it is off. The derivatives are taken first: the bucket varies per pixel, and
// textureSampleGrad needs no uniform control flow.
const ANISO: f32 = 8.;
fn base_tap(k: i32, l: i32, uv: vec2f, w: f32) -> vec4f {
  switch (k) {
    case 1: { return textureSampleGrad(base_t1, base_samp, uv, l, vec2f(w, 0.), vec2f(0., w)); }
    case 2: { return textureSampleGrad(base_t2, base_samp, uv, l, vec2f(w, 0.), vec2f(0., w)); }
    case 3: { return textureSampleGrad(base_t3, base_samp, uv, l, vec2f(w, 0.), vec2f(0., w)); }
    case 4: { return textureSampleGrad(base_t4, base_samp, uv, l, vec2f(w, 0.), vec2f(0., w)); }
    case 5: { return textureSampleGrad(base_t5, base_samp, uv, l, vec2f(w, 0.), vec2f(0., w)); }
    case 6: { return textureSampleGrad(base_t6, base_samp, uv, l, vec2f(w, 0.), vec2f(0., w)); }
    case 7: { return textureSampleGrad(base_t7, base_samp, uv, l, vec2f(w, 0.), vec2f(0., w)); }
    default: { return textureSampleGrad(base_t0, base_samp, uv, l, vec2f(w, 0.), vec2f(0., w)); }
  }
}
fn base(v: VOut) -> vec4f {
  let x = mats[2u * v.mat + 1u]; let l = max(i32(x.x), 0);
  let gx = dpdx(v.uv); let gy = dpdy(v.uv);
  let lx = length(gx); let ly = length(gy); let long = select(gy, gx, lx > ly); let a = max(max(lx, ly), 1e-12);
  let w = max(abs(gx.x * gy.y - gx.y * gy.x) / a, a / ANISO); let n = clamp(ceil(a / w - .01), 1., ANISO);
  var c = vec4f(0.);
  for (var i = 0.; i < n; i += 1.) { c += base_tap(i32(x.z), l, v.uv + ((i + .5) / n - .5) * long, w); }
  return c / n;
}
// an opaque surface's texel, sampled only while textures are on
fn base_opaque(v: VOut) -> vec4f { var tx = vec4f(1.); if (ru.opts.x > .5) { tx = base(v); } return tx; }

fn cut(v: VOut, tx: vec4f) -> bool {                          // alphaMode MASK (and BLEND treated as MASK 0.5)
  let f = mats[2u * v.mat]; let x = mats[2u * v.mat + 1u];
  let a = select(f.a, f.a * tx.a, x.x >= 0.);
  return x.y >= 0. && a < x.y;
}
@fragment
fn fs(v: VOut) -> FOut {
  let tx = base(v);
  if (cut(v, tx)) { discard; }
  return shade(v, tx);
}
// opaque triangles (sorted first, see raster.rs): no discard, so early depth / HSR stay on
@fragment
fn fs_opaque(v: VOut) -> FOut { return shade(v, base_opaque(v)); }
// movers and skinned meshes: shaded like any surface
@fragment
fn fs_moving(v: VMoving) -> FOut {
  let o = still(v); let tx = base(o);
  if (cut(o, tx)) { discard; }
  return moving(shade(o, tx), v);
}
@fragment
fn fs_moving_opaque(v: VMoving) -> FOut { let o = still(v); return moving(shade(o, base_opaque(o)), v); }
fn still(v: VMoving) -> VOut { return VOut(v.pos, v.p, v.n, v.uv, v.mat); }
// In the last frame's image: where the point was, less where it would have been had it not moved. The camera's part of
// the motion is the rest (taa.wgsl). Of a point behind that camera: off the image.
fn moving(f: FOut, v: VMoving) -> FOut {
  let a = cam_px(v.p, ru.prev_eye.xyz, ru.prev_rt.xyz, ru.prev_up.xyz, ru.prev_fw.xyz, ru.opts.yz, ru.prev_eye.w);
  let b = cam_px(v.prev, ru.prev_eye.xyz, ru.prev_rt.xyz, ru.prev_up.xyz, ru.prev_fw.xyz, ru.opts.yz, ru.prev_eye.w);
  return FOut(f.o0, f.o1, f.o2, select(vec2f(6e4), clamp(b.xy - a.xy, vec2f(-6e4), vec2f(6e4)), b.z > 0.));
}

fn shade(v: VOut, tx: vec4f) -> FOut {
  let f = mats[2u * v.mat]; let x = mats[2u * v.mat + 1u];
  let textured = x.x >= 0. && ru.opts.x > .5;
  let alb = select(f, f * tx, textured); let flag = select(0., 1., textured);
  var nf = normalize(cross(dpdx(v.p), dpdy(v.p)));
  if (dot(nf, ru.eye.xyz - v.p) < 0.) { nf = -nf; }          // two-sided: face the viewer
  var ns = v.n; let l = length(ns); ns = select(nf, ns / l, l > 0.); if (dot(ns, nf) < 0.) { ns = -ns; }
  let n = select(nf, ns, dot(ns, nf) > .5);                  // vertex normals unless they disagree badly with the face
  var o: FOut;
  o.o0 = length(v.p - ru.eye.xyz); o.o1 = vec4f(n, f32(v.mat + 1u)); o.o2 = vec4f(alb.rgb, flag); o.o3 = vec2f(0.);
  return o;
}
