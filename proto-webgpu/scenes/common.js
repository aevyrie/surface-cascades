// Shared helpers for WGSL scenes: SDF primitives (JS + WGSL with identical behaviour), the Frame uniform (lights +
// scene parameters) and its packing.
//
// WGSL scene contract (the WebGPU counterpart of the GLSL one in proto/INTERFACES.md). scene.wgsl must define:
//   fn sceneStatic(p: vec3f) -> vec2f          (distance, material id); static, may be replaced by a baked field
//   fn sceneDynamic(p: vec3f) -> vec2f         moving objects/lights; vec2f(1e9, -1.) when none. Never baked.
//   fn material(p: vec3f, id: f32) -> Mat      Mat = { alb, em, rough, metal }
//   fn isDirectLight(id: f32) -> bool
//   fn sky(d: vec3f) -> vec3f
// and include WGSL_LIB (this file) first. Scene parameters (the GLSL scene's own uniforms) live in F.sc[0..31]
// (vec4f each); define small accessors such as `fn uLight() -> vec3f { return F.sc[0].xyz; }`.
// The scene's JS object replaces bind(gl, prog, state) with
//   uniforms(state) -> { sc: number[] (<= 128 floats, vec4-packed, in F.sc order), lights: {sunDir, sunCol, spheres} }
// Lights are what bindLights() took in the WebGL version.

export function sdBox(px, py, pz, bx, by, bz) {
  const qx = Math.abs(px) - bx, qy = Math.abs(py) - by, qz = Math.abs(pz) - bz;
  return Math.hypot(Math.max(qx, 0), Math.max(qy, 0), Math.max(qz, 0)) + Math.min(Math.max(qx, Math.max(qy, qz)), 0);
}
export function sdSphere(px, py, pz, r) { return Math.hypot(px, py, pz) - r; }

export const SC_SLOTS = 32, MAX_LIGHTS = 8;
// Frame layout in floats: sunDir(4) sunCol(4) info(4: numLights, time, lightOn, -) lightPosR(8*4) lightCol(8*4) sc(32*4)
export const FRAME_FLOATS = 12 + MAX_LIGHTS * 8 + SC_SLOTS * 4;

export const WGSL_LIB = /* wgsl */`
struct Frame {
  sunDir: vec4f, sunCol: vec4f, info: vec4f,
  lightPosR: array<vec4f, 8>, lightCol: array<vec4f, 8>,
  sc: array<vec4f, ${SC_SLOTS}>,
}
@group(0) @binding(0) var<uniform> F: Frame;
const MAX_LIGHTS: i32 = 8;
fn numLights() -> i32 { return i32(F.info.x + .5); }
fn uSunDir() -> vec3f { return F.sunDir.xyz; }
fn uSunCol() -> vec3f { return F.sunCol.xyz; }

struct Mat { alb: vec3f, em: vec3f, rough: f32, metal: f32 }

fn sdBox(p: vec3f, b: vec3f) -> f32 { let q = abs(p) - b; return length(max(q, vec3f(0.))) + min(max(q.x, max(q.y, q.z)), 0.); }
fn sdSphere(p: vec3f, r: f32) -> f32 { return length(p) - r; }
// union keeping the material id of the closer surface
fn opU(a: vec2f, b: vec2f) -> vec2f { if (a.x < b.x) { return a; } return b; }
// GLSL mod (floored), unlike WGSL % (truncated)
fn gmod(x: f32, y: f32) -> f32 { return x - y * floor(x / y); }
fn gmod2(x: vec2f, y: f32) -> vec2f { return x - y * floor(x / y); }
fn gmod3(x: vec3f, y: f32) -> vec3f { return x - y * floor(x / y); }
`;

// Pack a scene's uniforms(state) result into the Frame layout (Float32Array of FRAME_FLOATS).
export function packFrame(out, u, state) {
  out.fill(0);
  const L = u.lights || {};
  out.set(L.sunDir || [0, 1, 0], 0);
  out.set(L.sunCol || [0, 0, 0], 4);
  const s = (L.spheres || []).slice(0, MAX_LIGHTS);
  out[8] = s.length; out[9] = state.time || 0; out[10] = state.lightOn ? 1 : 0;
  s.forEach((l, i) => { out.set([...l.pos, l.r], 12 + 4 * i); out.set(l.col, 12 + 4 * MAX_LIGHTS + 4 * i); });
  if (u.sc) {
    if (u.sc.length > SC_SLOTS * 4) throw new Error('scene uniforms exceed ' + SC_SLOTS + ' vec4 slots');
    out.set(u.sc, 12 + 8 * MAX_LIGHTS);
  }
  return out;
}

// Mesh scenes (scene.mesh, see sdf.js): put this after WGSL_LIB. sceneStatic is the baked field; in material() call
// sdfMeshMaterial(id) for static ids (0 .. materials.length-1) and handle dynamic ids (>= 1000) yourself.
// (sdfBaked / sdfMeshMaterial are defined by sdf.js; WGSL needs no forward declarations.)
export const MESH_SCENE_WGSL = /* wgsl */`
fn sceneStatic(p: vec3f) -> vec2f { return sdfBaked(p); }
`;
