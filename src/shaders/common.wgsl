// Shared by every pass: per-frame uniform + the cascade-0 lookup data (group 0).
// Assembled as: common + scene_lib + scene.wgsl + sdf + lookup + <pass>. WGSL allows any declaration order.
const PI: f32 = 3.14159265;
const MAX_LIGHTS: u32 = 8u;
const MAX_RECTS: u32 = 12u;
// Light slots, the bit or byte of each light in the shadow masks and factors: which light each one is for, a block of the
// world says (light_map.wgsl). Masks are u32, factors 8 bits, four to a word, the last byte the one factor of the lights
// past the slots (REST). The screen tiles hold N_SLOTS; everything else the scene's S_SLOTS (solver.rs Prelude::text: a slot
// for each of its lights, up to N_SLOTS, and the words filled up), with loops of constant length over them (unrolled, so the
// arrays stay in registers). Packed factors are vectors (Words: word w in component w % 4 of vector w / 4), indexed as one
// vector where the scene's fit in one.
const N_SLOTS: u32 = 23u;
const SLOT_WORDS: u32 = (N_SLOTS + 1u) / 4u;
const S_SLOTS: u32 = N_SLOTS;
const CROWDED: bool = true;   // the scene has room for more lights than slots: else none is ever past them, and slot i is light i everywhere
const S_WORDS: u32 = (S_SLOTS + 1u) / 4u;
const REST: u32 = S_SLOTS;
const REST_BIT: u32 = 1u << REST;
const ALL_SLOTS: u32 = REST_BIT - 1u;
const ALL_LIGHTS: u32 = ALL_SLOTS | REST_BIT;
const S_VEC: u32 = (S_WORDS + 3u) / 4u;
alias Words = array<vec4u, S_VEC>;
fn word(a: Words, w: u32) -> u32 { if (S_VEC == 1u) { return a[0][w]; } return a[w / 4u][w % 4u]; }
fn set_word(a: ptr<function, Words>, w: u32, v: u32) { if (S_VEC == 1u) { (*a)[0][w] = v; } else { (*a)[w / 4u][w % 4u] = v; } }
// slot i's 8-bit factor in packed factors
fn factor(a: Words, i: u32) -> f32 { return unpack4x8unorm(word(a, i / 4u))[i % 4u]; }

struct Frame {
  sun_dir: vec4f,                       // xyz toward the sun
  sun_col: vec4f,                       // irradiance on a surface facing the sun (0 = no sun), w = this frame's number
  light_pos_r: array<vec4f, 8>,         // sphere lights: center, radius
  light_col: array<vec4f, 8>,           // emitted radiance
  params: array<vec4f, 8>,              // scene-defined
  eye: vec4f, rt: vec4f, up: vec4f, fw: vec4f,
  grid_min: vec4f,                      // cascade-0 grid origin, w = s0
  grid: vec4i,                          // cascade-0 grid dims
  res: vec2f, tan_h: f32, expo: f32,
  num_lights: u32, light_on: u32, bounce: u32, gi: u32,   // gi = 0: final shading without indirect light
  direct: u32, time: f32, overlay_size: f32, debug: u32,
  overlay_col: vec4f,
  temporal: f32,                        // blend toward previous frame (0 = off)
  bias: f32, t_max: f32, refl: f32,     // viewer: primary-hit offset into the GI field, primary ray length, reflection rays on/off
  lod: vec4f,                           // camera-relative LOD: camera xyz, level-0 range R
  lod2: vec4f,                          // x = LOD on, y = blend band, z = bounce at hits reads cascade 0 (lodHit c0)
  num_rects: vec4u,                     // x = rectangle lights
  sun_ext: vec4f,                       // x = tan of the sun's angular radius (its soft-shadow cone)
  static_lights: vec4u,                 // x = 1 if a static surface can be a direct light (solver.rs static_lights), y = the frame the moving geometry last changed (vis_stamps), z = 1 if it moves other than as the mesh movers su.mv lists
  // rectangle lights: per light corner, e1, e2 (emitting toward e1 × e2), radiance (its w = frame the rectangle last moved)
  rects: array<vec4f, 4u * MAX_RECTS>,
}

// coat: how much clear coat lies over the rest (glTF KHR_materials_clearcoat), coat_rough its roughness
// spec: how much of a dielectric's 4 % reflection the surface has (glTF KHR_materials_specular)
struct Material { alb: vec3f, em: vec3f, rough: f32, metal: f32, coat: f32, coat_rough: f32, spec: f32 }
// whether any of the scene's materials has a coat: the passes' sources are rewritten for a scene with one (solver.rs Prelude)
const COATS: bool = false;
fn coated(mat: Material) -> bool { return COATS && mat.coat > 0.; }
// a material from its row of the scene's table (mesh.rs MeshMaterial::row)
fn table_material(a: vec4f, e: vec4f) -> Material {
  let m = floor(e.a * .5); let dull = floor(m / 256.); let metal = e.a - 2. * m; let spec = 1. - dull / 64.;
  if (!COATS) { return Material(a.rgb, e.rgb, a.a, metal, 0., 0., spec); }
  let c = floor(a.a * .5);
  return Material(a.rgb, e.rgb, a.a - 2. * c, metal, c / 255., (m - 256. * dull) / 255., spec);
}
// How much of its specular lobe a surface has: a metal all of it. 0: its diffuse lobe alone
fn gloss(mat: Material) -> f32 { return mix(mat.spec, 1., mat.metal); }
// The split-sum environment BRDF of the GGX lobe: spec = F0*x + y, the directional albedo for a white specular
// colour split into its F0 and Fresnel parts (single scattering, separable Smith G as in the reference). A least-squares
// fit, polynomial in roughness (degree 5) and sqrt(NoV) (degree 4), to the integral over roughness 0.02-1, NoV 0.02-1;
// error under 0.03.
fn env_brdf(rough: f32, NoV: f32) -> vec2f {
  let x = sqrt(clamp(NoV, 0., 1.));
  var ab = vec2f(-33.61620, 18.13234) + x * (vec2f(190.36686, -55.70428) + x * (vec2f(-313.44847, 85.91537) + x * (vec2f(152.70143, -105.62236) + x * (vec2f(5.21474, 58.63205)))));
  ab = vec2f(85.75335, -41.33275) + x * (vec2f(-414.11484, 63.76020) + x * (vec2f(515.19271, 8.46928) + x * (vec2f(-25.01808, 30.85943) + x * (vec2f(-161.88849, -65.35001))))) + rough * ab;
  ab = vec2f(-74.31261, 28.95214) + x * (vec2f(255.25425, 49.94238) + x * (vec2f(-42.50801, -297.12221) + x * (vec2f(-486.12205, 257.63197) + x * (vec2f(344.58433, -35.91828))))) + rough * ab;
  ab = vec2f(22.38031, -3.57415) + x * (vec2f(-12.40893, -81.42750) + x * (vec2f(-241.88508, 251.45457) + x * (vec2f(466.40280, -212.29269) + x * (vec2f(-232.98395, 44.32962))))) + rough * ab;
  ab = vec2f(0.33816, -3.03932) + x * (vec2f(-18.44374, 21.70157) + x * (vec2f(72.47801, -35.03659) + x * (vec2f(-93.94817, 9.99363) + x * (vec2f(39.32739, 6.66445))))) + rough * ab;
  ab = vec2f(0.01829, 0.92095) + x * (vec2f(-0.33557, 1.42490) + x * (vec2f(8.64137, -12.93950) + x * (vec2f(-12.62115, 18.56319) + x * (vec2f(5.31087, -7.98623))))) + rough * ab;
  return clamp(ab, vec2f(0.), vec2f(1.));
}
// The GGX lobe's directional albedo with multiple scattering (bevy_pbr's environment term, after Fdez-Agüera 2019):
// the single-scattering F0·A + B plus the energy the lobe's single scattering loses, 1 - (A + B), reflected again by
// the mean Fresnel. A rough metal keeps the light a microfacet sends into its neighbour instead of losing it.
fn spec_albedo(F0: vec3f, ab: vec2f) -> vec3f {
  let Ess = ab.x + ab.y; let FssEss = F0 * ab.x + ab.y; let Ems = 1. - Ess;
  let Favg = F0 + (1. - F0) / 21.;
  return FssEss + FssEss * Favg / (1. - Ems * Favg) * Ems;
}
// The same for light from a direction (bevy_pbr's energy compensation of the direct lights' GGX term)
fn spec_ms_gain(F0: vec3f, ab: vec2f) -> vec3f { return 1. + F0 * (1. / max(ab.x + ab.y, 1e-3) - 1.); }
// The share of light that a coated surface's coat reflects, seen at NoV: a GGX lobe of F0 .04 (an index of 1.5). What lies
// under the coat, its emission too, loses that share.
fn coat_albedo(mat: Material, NoV: f32) -> f32 { let ab = env_brdf(mat.coat_rough, NoV); return mat.coat * (.04 * ab.x + ab.y); }
// The share of light a ray hit (normal n, met along rd) reflects back along the ray: the pixel's BRDF (view.wgsl
// shade) with the light around the hit taken as uniform, so its radiance is albedo / π × irradiance. The diffuse lobe
// kd plus the specular lobe's albedo (spec_albedo): a metal has no diffuse lobe and reflects by its Fresnel colour.
fn hit_albedo(mat: Material, n: vec3f, rd: vec3f) -> vec3f {
  var a = mat.alb; let NoV = max(-dot(n, rd), 1e-3);
  if (gloss(mat) > 0.) {
    let ab = env_brdf(mat.rough, NoV); let F0 = mix(vec3f(.04), mat.alb, mat.metal);
    a = mat.alb * (1. - mat.metal) * (1. - mat.spec * (.04 * ab.x + ab.y)) + gloss(mat) * spec_albedo(F0, ab);
  }
  if (coated(mat)) { let c = coat_albedo(mat, NoV); a = a * (1. - c) + c; }
  return a;
}

@group(0) @binding(0) var<uniform> frame: Frame;
// Probe contribution marks (schedule.wgsl): a pass with g_mark set stamps every probe it reads with this frame's
// LOD frame number (frame.lod2.w), by which the schedule tells which probes reach the image.
// Per probe k: [4k] read for a visible pixel (g_mark 1), [4k+1] read at a hit of such a probe (g_mark 2), [4k+2]
// its merged radiance changed or, of a coarse probe, its light with its near field (near_irr.wgsl), [4k+3] that light's
// luminance when it last counted as changed (f32 bits), or 1 while the probe waits for its first update
// (place.wgsl). Then per slice u (64 directions of a probe, lvl.c[lv].w = the level's first slice),
// (cascade.wgsl): [4N + 4u] the stamp of its last update, [4N + 4u + 1] its total luminance (fixed point), [4N + 4u + 2] its
// total when it last counted as changed, [4N + 4u + 3] the share of its light that it misses (lookup.wgsl probe_miss).
// Then, after the slices, VIS_WORDS per probe (vis_at(k, j);
// light_vis.wgsl): 0 is free, 1 and 2 the frames its shadow factors of the
// static and of the dynamic lights (Light.moving) were computed, 3 the frame a probe-ray hit last read them,
// 4 to 4 + S_WORDS - 1 the shadow factor of each light (8 bits; slot i in byte i % 4 of word 4 + i / 4; lookup.wgsl
// hit_light), VIS_STATIC which static lights' factors were marched on the static field only, VIS_SMASK which static
// lights' static-only factors are kept (and in its top bit whether the factor of the lights past the slots is known, in VIS_ASKED whether they were marched), from VIS_SFAC those factors (packed as the factors), and at VIS_EDIR the
// direct light at the probe from those factors (rgb as two pack2x16float words; lookup.wgsl hit_light's stored light).
// At VIS_SIG and from VIS_IDS which lights the slots stood for then, as in the record of a block (light_map.wgsl).
const VIS_STATIC: i32 = 4 + i32(S_WORDS);
const VIS_SMASK: i32 = VIS_STATIC + 1;
const VIS_ASKED: u32 = 0x40000000u;
const VIS_SFAC: i32 = VIS_SMASK + 1;
const VIS_EDIR: i32 = VIS_SFAC + i32(S_WORDS);
const VIS_SIG: i32 = VIS_EDIR + 2;
const VIS_IDS: i32 = VIS_SIG + 1;
const VIS_WORDS: i32 = VIS_IDS + i32((S_SLOTS + 1u) / 2u);
// The mover probes' words follow the world probes': mover probe i (mover_common.wgsl) is k = lvl.num.y + i, lvl.a[0].y of
// them, up to lvl.num.w.
fn vis_at(k: i32, j: i32) -> i32 { return lvl.num.w - VIS_WORDS * (lvl.a[0].w + lvl.a[0].y - k) + j; }
@group(0) @binding(18) var<storage, read_write> g_need: array<u32>;   // [0, lvl.num.w): need stamps; then the cell index (g_index)
var<private> g_mark: u32 = 0u;
// A slice's luminance change that marks it as changed, relative to its own luminance or to the mean slice of its
// probe, whichever is more (a dim slice's change matters by what its readers receive): half a step of an 8-bit display,
// four times rgba16f's 0.05% rounding (the rays are deterministic: below it nothing of the inputs changed)
const CHANGE_REL: f32 = .002;
// All levels concatenated (see solver.rs): cell -> global probe index, probe pos/nrm, probe data (5 per probe).
fn g_index(i: i32) -> i32 { return bitcast<i32>(g_need[lvl.num.w + i]); }
// g_pn: probe positions [0, N), w its level entry; probe normals [N, 2N) (N = lvl.num.y), w its cell's place among the entry's in the
// cell index; then mesh materials (3 vec4 each) — one
// binding instead of three (WebGPU allows 10 storage buffers per stage).
@group(0) @binding(2) var<storage, read> g_pn: array<vec4f>;
@group(0) @binding(4) var<storage, read> g_irr: array<vec4u>;   // probe data (previous frame inside the solver; dummy in the irradiance pass)
// The clipmap's brick pool, page table, dense samples, movers' brick pool and corners' records (mesh scenes; 1x1x1 dummies otherwise), see sdf_clip.wgsl.
struct MeshMat { alb_rough: vec4f, em_metal: vec4f }
@group(0) @binding(5) var sdf_vol: texture_3d<f32>;
@group(0) @binding(6) var sdf_mat: texture_3d<u32>;
@group(0) @binding(7) var sdf_samp: sampler;
@group(0) @binding(12) var sdf_dense: texture_3d<f32>;
@group(0) @binding(13) var sdf_mv: texture_3d<f32>;
// The light from beyond the scene, for a scene's `sky(d, w)`: frame.params[0].xyz in every direction or, with a sky map
// (sky.rs), that times the map's light, turned about the vertical axis by frame.params[0].w; w: the width of the cone of
// directions around d that is asked for, in radians (0: the finest there is).
const SKY_MAP: bool = false;    // solver.rs Prelude::text: the scene has a map
const SKY_BACK: vec4f = vec4f(0.);   // and (w 1) the colour the camera sees in its place
@group(0) @binding(19) var sky_tex: texture_cube<f32>;
const SKY_TEXEL: f32 = 1.5707963 / 512.;   // the map's finest texels (sky.rs FACE)
fn sky_light(d: vec3f, w: f32) -> vec3f {
  let L = frame.params[0].xyz; if (!SKY_MAP) { return L; }
  let a = frame.params[0].w; let c = cos(a); let s = sin(a);
  return L * textureSampleLevel(sky_tex, sdf_samp, vec3f(c * d.x + s * d.z, d.y, c * d.z - s * d.x), max(log2(max(w, 1e-6) / SKY_TEXEL), 0.)).rgb;
}
// the width of the directions that a texel of a probe's map of r x r stands for
fn sky_cone(r: u32) -> f32 { return 3.5449 / f32(r); }
@group(0) @binding(14) var sdf_rec: texture_2d<u32>;   // the slots' corners (sharp.rs)
const MAXLV: i32 = 8;
struct Levels {
  a: array<vec4i, 8>,   // (r, radiance base texel, global probe base, probe count)
  b: array<vec4i, 8>,   // (nx, ny, nz, index offset)
  c: array<vec4f, 8>,   // (spacing, start, end, -)
  num: vec4i,           // x = levels, y = total probes, z = mover cells start in g_index, w = g_index start in g_need
  bmin: vec4f, bmax: vec4f,
}
@group(0) @binding(9) var<uniform> lvl: Levels;
fn mesh_mat(i: u32) -> MeshMat { let o = 2 * lvl.num.y + 3 * i32(i); return MeshMat(g_pn[o], g_pn[o + 1]); }
// the way all of a material's emission leaves (mesh.rs find_facing), or zero
// whose the material's glow is: 0 the surface's own, the small glowing solids', or the direct lights' (mesh.rs GLOW_*)
const GLOW_SOLIDS: f32 = 1.;
const GLOW_DIRECT: f32 = 2.;
fn mesh_glow(id: f32) -> f32 { return g_pn[2 * lvl.num.y + 3 * i32(max(id, 0.) + .5) + 2].w; }
fn mesh_facing(i: u32) -> vec3f { return g_pn[2 * lvl.num.y + 3 * i32(i) + 2].xyz; }
@group(0) @binding(10) var<storage, read> g_rad: array<vec2u>;  // merged radiance, all levels, rgba16f (dummy in the cascade passes)
// Unit vector along a distance field's gradient g, or zero where the gradient vanishes (the medial surface inside a
// solid, where opposite faces are equally near): such a point has no normal, and normalize(0) is NaN.
fn grad_dir(g: vec3f) -> vec3f { return g * inverseSqrt(max(dot(g, g), 1e-30)); }
fn rad_pack(v: vec4f) -> vec2u { return vec2u(pack2x16float(v.xy), pack2x16float(v.zw)); }
// A probe's light (irradiance.wgsl), 5 words of 4 per probe. Each holds one sum as it stands since the last update and as
// it was shown when that came, between which what the eye reads moves (probe_ease): xyz = the new rgb, then the old, as
// halves. w: of 0 the mark (probe_mark), of 1 the update's time (ease_stamp), of 2..4 the r, g, b of the merged
// radiance's cosine irradiance, new and old.
fn pd_new(q: vec4u) -> vec3f { return vec3f(unpack2x16float(q.x), unpack2x16float(q.y).x); }
fn pd_old(q: vec4u) -> vec3f { return vec3f(unpack2x16float(q.y).y, unpack2x16float(q.z)); }
fn pd_at(q: vec4u, e: f32) -> vec3f { return mix(pd_old(q), pd_new(q), e); }
fn pd_w(q: vec4u, e: f32) -> f32 { let v = unpack2x16float(q.w); return mix(v.y, v.x, e); }
fn pd_pack(now: vec3f, was: vec3f, w: u32) -> vec4u {
  let a = clamp(now, vec3f(-65504.), vec3f(65504.)); let b = clamp(was, vec3f(-65504.), vec3f(65504.));
  return vec4u(pack2x16float(a.rg), pack2x16float(vec2f(a.b, b.r)), pack2x16float(b.gb), w);
}
// A probe's mark: the share of its light that is missing (lookup.wgsl probe_miss), in 1/255, as the last update found it and, from
// bit 8 on, as it was shown when that came. Or that it is no probe: buried (inside something solid), or without light yet.
const MARK_BURIED: u32 = 1u << 30u;
const MARK_DARK: u32 = 2u << 30u;
// The time of an update: ms on the clock frame.static_lights.w (22 bits), and the ms over which its light comes in (10
// bits): as long as the update took to come, so the light has just arrived when the next one does. An update after
// a rest (nothing had changed) takes EASE_REST. Updates come in bursts with pauses between: a burst hardly shortens it.
const EASE_REST: u32 = 120u;
fn ease_now() -> u32 { return u32(max(bitcast<f32>(frame.static_lights.w), 0.) * 1000.) & 0x3fffffu; }
fn ease_at(t: u32) -> f32 { return min(f32((ease_now() - (t >> 10u)) & 0x3fffffu) / f32(max(t & 1023u, 1u)), 1.); }
// How far what the eye sees of a probe's light has moved (e: ease_at) from what was shown of it to what its last update found: each counts by
// how much of it is there (the probe's mark m), as the probe itself does meanwhile. So what an update without lit parents finds doesn't darken what it
// fades out, nor does what a first such update found darken what comes.
fn share_ease(m: u32, e: f32) -> f32 {
  if (m == 0u || m >= MARK_BURIED) { return e; }
  let a = (1. - e) * max(1. - f32(m >> 8u) / 255., 1. / 256.); let b = e * max(1. - f32(m & 255u) / 255., 1. / 256.);
  return b / (a + b);
}
fn ease_stamp(t: u32) -> u32 {
  let d = (ease_now() - (t >> 10u)) & 0x3fffffu;
  let ms = select(clamp(max(d, (t & 1023u) * 15u / 16u), 16u, 500u), EASE_REST, d > 600u);
  return (ease_now() << 10u) | ms;
}
fn rad_unpack(p: vec2u) -> vec4f { return vec4f(unpack2x16float(p.x), unpack2x16float(p.y)); }
// Octahedral map: e in [-1, 1]² -> the point on the octahedron |x| + |y| + |z| = 1 (the lower half folded out).
fn oct_pt(e: vec2f) -> vec3f {
  var v = vec3f(e, 1. - abs(e.x) - abs(e.y));
  if (v.z < 0.) {
    let s = select(vec2f(-1.), vec2f(1.), v.xy >= vec2f(0.));
    v = vec3f((1. - abs(v.yx)) * s, v.z);
  }
  return v;
}
fn oct_dec(e: vec2f) -> vec3f { return normalize(oct_pt(e)); }

// Flattened invocation index for 1D dispatches that may be split over y.
fn flat_id(gid: vec3u, nwg: vec3u) -> u32 { return gid.x + gid.y * nwg.x * 64u; }

// trace(): hit tolerance growing with distance, as a cone of half-angle ~g_cone (cascade rays: their direction's
// footprint; 0 = exact, every other pass)
var<private> g_cone: f32 = 0.;
