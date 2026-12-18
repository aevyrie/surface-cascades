// Mesh G-buffer by vertex pulling: the static mesh in world space, the mesh movers' triangles in their own frame,
// posed by mv, and skinned meshes by linear-blend skinning (vs_skin) (raster.rs).
// proj: tan_h, aspect, near, far; jit.xy: TAA offset (NDC); mv: per mover (raster.rs MAX_MV = 8), world-from-local
// rows (zero while it is off); opts.x: base-colour textures on (1) or off (0: no textured albedo in the G-buffer, so
// primary pixels take the material's mean albedo, as the GI does)
struct RasterU { eye: vec4f, rt: vec4f, up: vec4f, fw: vec4f, proj: vec4f, jit: vec4f, opts: vec4f, mv: array<vec4f, 24> }
@group(0) @binding(0) var<uniform> ru: RasterU;
@group(0) @binding(1) var<storage, read> vpos: array<vec4f>;   // (pos, u)
@group(0) @binding(2) var<storage, read> vnrm: array<vec4f>;   // (normal, v)
@group(0) @binding(3) var<storage, read> vmat: array<u32>;    // material per vertex (indexed draw) | (mover + 1) << 16
@group(0) @binding(4) var<storage, read> mats: array<vec4f>;   // 2 per material: baseColorFactor, (layer or -1, alpha cutoff or -1, bucket, -)
@group(0) @binding(5) var base_samp: sampler;
// skinned meshes (skin.rs): 5 per vertex: (pos, u), (normal, v), joints, weights, (material, -, -, -) in the bind pose;
// 3 vertex indices per triangle; this frame's skinning matrices (joint world × inverse bind)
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
  let mv = mw >> 16u;
  if (mv > 0u) {
    let r0 = ru.mv[3u * mv - 3u]; let r1 = ru.mv[3u * mv - 2u]; let r2 = ru.mv[3u * mv - 1u];
    o.p = vec3f(dot(r0.xyz, a.xyz) + r0.w, dot(r1.xyz, a.xyz) + r1.w, dot(r2.xyz, a.xyz) + r2.w);
    o.n = vec3f(dot(r0.xyz, b.xyz), dot(r1.xyz, b.xyz), dot(r2.xyz, b.xyz));
  }
  o.pos = project(o.p);
  return o;
}
fn project(p: vec3f) -> vec4f {
  let d = p - ru.eye.xyz; let w = dot(d, ru.fw.xyz);
  let n = ru.proj.z; let f = ru.proj.w;
  return vec4f(dot(d, ru.rt.xyz) / (ru.proj.x * ru.proj.y) + ru.jit.x * w, dot(d, ru.up.xyz) / ru.proj.x + ru.jit.y * w, (w - n) * f / (f - n), w);
}
// linear-blend skinning: Σ wⱼ Mⱼ applied to the bind-pose position and normal
@vertex
fn vs_skin(@builtin(vertex_index) k: u32) -> VOut {
  let v = 5u * skin_idx[k];
  let a = skin_vtx[v]; let b = skin_vtx[v + 1u]; let j = vec4u(skin_vtx[v + 2u]); let w = skin_vtx[v + 3u];
  let M = joints[j.x] * w.x + joints[j.y] * w.y + joints[j.z] * w.z + joints[j.w] * w.w;
  var o: VOut;
  o.p = (M * vec4f(a.xyz, 1.)).xyz; o.n = (M * vec4f(b.xyz, 0.)).xyz; o.uv = vec2f(a.w, b.w); o.mat = u32(skin_vtx[v + 4u].x);
  o.pos = project(o.p);
  return o;
}

struct FOut { @location(0) o0: vec4f, @location(1) o1: vec4f, @location(2) o2: vec4f }

// the texel of the material's base-colour layer (layer 0 of bucket 0, unused, for untextured materials), with the
// derivatives of the uv taken first: the bucket varies per pixel, and textureSampleGrad needs no uniform control flow
fn base(v: VOut) -> vec4f {
  let x = mats[2u * v.mat + 1u]; let l = max(i32(x.x), 0);
  let gx = dpdx(v.uv); let gy = dpdy(v.uv);
  switch (i32(x.z)) {
    case 1: { return textureSampleGrad(base_t1, base_samp, v.uv, l, gx, gy); }
    case 2: { return textureSampleGrad(base_t2, base_samp, v.uv, l, gx, gy); }
    case 3: { return textureSampleGrad(base_t3, base_samp, v.uv, l, gx, gy); }
    case 4: { return textureSampleGrad(base_t4, base_samp, v.uv, l, gx, gy); }
    case 5: { return textureSampleGrad(base_t5, base_samp, v.uv, l, gx, gy); }
    case 6: { return textureSampleGrad(base_t6, base_samp, v.uv, l, gx, gy); }
    case 7: { return textureSampleGrad(base_t7, base_samp, v.uv, l, gx, gy); }
    default: { return textureSampleGrad(base_t0, base_samp, v.uv, l, gx, gy); }
  }
}
// an opaque surface's texel, sampled only while textures are on
fn base_opaque(v: VOut) -> vec4f { var tx = vec4f(1.); if (ru.opts.x > .5) { tx = base(v); } return tx; }

@fragment
fn fs(v: VOut, @builtin(front_facing) ff: bool) -> FOut {
  let tx = base(v);
  let f = mats[2u * v.mat]; let x = mats[2u * v.mat + 1u];
  let a = select(f.a, f.a * tx.a, x.x >= 0.);
  if (x.y >= 0. && a < x.y) { discard; }                     // alphaMode MASK (and BLEND treated as MASK 0.5)
  return shade(v, tx, ff);
}
// opaque triangles (sorted first, see raster.rs): no discard, so early depth / HSR stay on
@fragment
fn fs_opaque(v: VOut, @builtin(front_facing) ff: bool) -> FOut { return shade(v, base_opaque(v), ff); }
// skinned meshes: shaded like any surface
@fragment
fn fs_skin(v: VOut, @builtin(front_facing) ff: bool) -> FOut { return shade(v, base_opaque(v), ff); }

// G-buffer normal's w: 1 on a triangle's front (its winding counter-clockwise on screen), 2 on its back, where the
// distance field holds the back shell (fields.rs SHELL), which the pixel's field-side lookups start beyond
fn shade(v: VOut, tx: vec4f, ff: bool) -> FOut {
  let f = mats[2u * v.mat]; let x = mats[2u * v.mat + 1u];
  let textured = x.x >= 0. && ru.opts.x > .5;
  let alb = select(f, f * tx, textured); let flag = select(0., 1., textured);
  var nf = normalize(cross(dpdx(v.p), dpdy(v.p)));
  if (dot(nf, ru.eye.xyz - v.p) < 0.) { nf = -nf; }          // two-sided: face the viewer
  var ns = v.n; let l = length(ns); ns = select(nf, ns / l, l > 0.); if (dot(ns, nf) < 0.) { ns = -ns; }
  let n = select(nf, ns, dot(ns, nf) > .5);                  // vertex normals unless they disagree badly with the face
  var o: FOut;
  o.o0 = vec4f(v.p, f32(v.mat)); o.o1 = vec4f(n, select(2., 1., ff)); o.o2 = vec4f(alb.rgb, flag);
  return o;
}
