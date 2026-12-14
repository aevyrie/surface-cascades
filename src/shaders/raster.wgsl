// Mesh G-buffer by vertex pulling: the static mesh in world space, and the mesh movers' triangles in their own frame,
// posed by mv (raster.rs).
// proj: tan_h, aspect, near, far; jit.xy: TAA offset (NDC); mv: per mover (raster.rs MAX_MV = 8), world-from-local
// rows (zero while it is off)
struct RasterU { eye: vec4f, rt: vec4f, up: vec4f, fw: vec4f, proj: vec4f, jit: vec4f, mv: array<vec4f, 24> }
@group(0) @binding(0) var<uniform> ru: RasterU;
@group(0) @binding(1) var<storage, read> vpos: array<vec4f>;   // (pos, u)
@group(0) @binding(2) var<storage, read> vnrm: array<vec4f>;   // (normal, v)
@group(0) @binding(3) var<storage, read> vmat: array<u32>;    // material per vertex (indexed draw) | (mover + 1) << 16
@group(0) @binding(4) var<storage, read> mats: array<vec4f>;   // 2 per material: baseColorFactor, (layer or -1, alpha cutoff or -1, -, -)
@group(0) @binding(5) var base_tex: texture_2d_array<f32>;
@group(0) @binding(6) var base_samp: sampler;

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
  let d = o.p - ru.eye.xyz; let w = dot(d, ru.fw.xyz);
  let n = ru.proj.z; let f = ru.proj.w;
  o.pos = vec4f(dot(d, ru.rt.xyz) / (ru.proj.x * ru.proj.y) + ru.jit.x * w, dot(d, ru.up.xyz) / ru.proj.x + ru.jit.y * w, (w - n) * f / (f - n), w);
  return o;
}

struct FOut { @location(0) o0: vec4f, @location(1) o1: vec4f, @location(2) o2: vec4f }

// sample unconditionally (WebGPU requires textureSample in uniform control flow), then pick
fn base(v: VOut) -> vec4f { let x = mats[2u * v.mat + 1u]; return textureSample(base_tex, base_samp, v.uv, max(i32(x.x), 0)); }

@fragment
fn fs(v: VOut) -> FOut {
  let tx = base(v);
  let f = mats[2u * v.mat]; let x = mats[2u * v.mat + 1u];
  let a = select(f.a, f.a * tx.a, x.x >= 0.);
  if (x.y >= 0. && a < x.y) { discard; }                     // alphaMode MASK (and BLEND treated as MASK 0.5)
  return shade(v, tx);
}
// opaque triangles (sorted first, see raster.rs): no discard, so early depth / HSR stay on
@fragment
fn fs_opaque(v: VOut) -> FOut { return shade(v, base(v)); }

fn shade(v: VOut, tx: vec4f) -> FOut {
  let f = mats[2u * v.mat]; let x = mats[2u * v.mat + 1u];
  let textured = x.x >= 0.;
  let alb = select(f, f * tx, textured); let flag = select(0., 1., textured);
  var nf = normalize(cross(dpdx(v.p), dpdy(v.p)));
  if (dot(nf, ru.eye.xyz - v.p) < 0.) { nf = -nf; }          // two-sided: face the viewer
  var ns = v.n; let l = length(ns); ns = select(nf, ns / l, l > 0.); if (dot(ns, nf) < 0.) { ns = -ns; }
  let n = select(nf, ns, dot(ns, nf) > .5);                  // vertex normals unless they disagree badly with the face
  var o: FOut;
  o.o0 = vec4f(v.p, f32(v.mat)); o.o1 = vec4f(n, 1.); o.o2 = vec4f(alb.rgb, flag);
  return o;
}
