// WGSL port of proto/scenes/sponza.js (glTF loader call copied verbatim).
// Crytek Sponza (Khronos glTF-Sample-Assets, assets/sponza/, ~262k triangles, ~30 × 12.5 × 18 m): the
// artist-mesh test for the baked SDF (sdf.js + mesh/bake.js + mesh/gltf.js). Static geometry is the glTF
// (materials: base colour × average texture colour); sun through the open roof, so most of the arcades and
// galleries are lit by bounce light. Moving (state.lightOn): a red and a blue ball, a swinging yellow banner,
// and a small orange sphere light (direct) patrolling the ground-floor arcade. Two wooden tables (one triangle mesh,
// one shared field) slide and turn across the courtyard: mesh movers (scene.movers with `mesh`, see sdf.js).
import { WGSL_LIB, MESH_SCENE_WGSL } from './common.js';
import { loadGltf } from '../mesh/gltf.js';
import { MeshBuilder } from '../mesh/scene.js';

// Sun from -z at ~57° elevation: falls through the columns onto the +z upper-gallery floor; ground-floor arcades,
// courtyard floor and curtains are lit by bounce light only (+ a dim sky).
const SUN = (() => { const v = [0.12, 0.84, -0.53], l = Math.hypot(...v); return v.map(c => c / l); })();
const Q = new URLSearchParams(globalThis.location?.search || '');

function movers(time) {
  const t = time * 0.0004;
  return {
    red: [7 * Math.cos(t), 0.55, 1.6 * Math.sin(2 * t)],
    blue: [-9 + 3 * Math.sin(1.3 * t), 0.45 + Math.abs(Math.sin(3 * t)) * 1.2, -4.2],
    swing: 0.6 * Math.sin(1.7 * t),
    light: [10 * Math.sin(0.5 * t), 1.6, 4.3],
  };
}

// Mesh mover: a small table with a ball on it (local origin at the floor, centre of the table).
const TABLE = (() => {
  const B = new MeshBuilder(), m = B.material({ albedo: [.55, .35, .2] });
  B.box([0, .78, 0], [.7, .04, .4], m);
  for (const sx of [-1, 1]) for (const sz of [-1, 1]) B.box([.6 * sx, .37, .32 * sz], [.04, .37, .04], m);
  B.sphere([.25, 1.0, 0], .18, m, 32);
  return B.build();
})();
const rotY = a => { const c = Math.cos(a), s = Math.sin(a); return [c, 0, s, 0, 1, 0, -s, 0, c]; };
function tables(time) {
  const t = time * 0.0003;
  return [{ pos: [5 * Math.sin(t), 0, -0.9], rot: rotY(0.8 * t) }, { pos: [-5 * Math.sin(0.7 * t + 1), 0, 0.3], rot: rotY(-0.5 * t) }];
}

export default {
  name: 'Sponza (glTF, 262k tris)',
  bounds: { min: [-15.45, -1.1, -9.55], size: [29.95, 12.65, 18.5] },
  // Default favours frame rate (proto: s0=0.25/5 levels ≈ 6 fps, s0=1/4 ≈ 29 fps); ?s0= / ?levels= / ?maxRay= tunable.
  probes: { s0: +(Q.get('s0') || 1.0), levels: +(Q.get('levels') || 4), maxRay: +(Q.get('maxRay') || 20) },
  camera: { target: [-4, 3.9, 2.9], yaw: 1.571, pitch: 0.12, dist: 6, maxDist: 14 },   // +z upper gallery, looking -x
  sdfRes: 320,
  mesh: () => loadGltf(new URL('../assets/sponza/Sponza.gltf', import.meta.url)).then(m => ({ ...m, outside: [[0, 3, 0], [0, 11, 0]] })),
  sdfClip: { voxel: 0.05 },       // ?sdf=clipmap: 5 cm finest clip level (baked: 9.4 cm)
  movers: [0, 1].map(k => ({ name: 'table ' + (k + 1), mat: 1004 + k, mesh: TABLE,
    pose: s => ({ on: !!s.lightOn, ...tables(s.time)[k] }) })),

  wgsl: WGSL_LIB + MESH_SCENE_WGSL + /* wgsl */`
fn uRed() -> vec3f { return F.sc[0].xyz; }
fn uOn() -> bool { return F.sc[0].w > .5; }
fn uBlue() -> vec3f { return F.sc[1].xyz; }
fn uSwing() -> f32 { return F.sc[1].w; }
fn uLight() -> vec3f { return F.sc[2].xyz; }
fn sceneDynamic(p: vec3f) -> vec2f {
  if (!uOn()) { return vec2f(1e9, -1.); }
  var r = vec2f(sdSphere(p - uRed(), .55), 1000.);
  r = opU(r, vec2f(sdSphere(p - uBlue(), .45), 1001.));
  // banner hanging from (0,9.5,0), swinging about the z axis
  var q = p - vec3f(0., 9.5, 0.); let c = cos(uSwing()); let s = sin(uSwing()); q = vec3f(mat2x2f(c, s, -s, c) * q.xy, q.z);
  r = opU(r, vec2f(sdBox(q - vec3f(0., -2.2, 0.), vec3f(1.1, 1.6, .04)), 1002.));
  r = opU(r, vec2f(sdSphere(p - uLight(), .12), 1003.));
  r = opU(r, sdfMeshMovers(p));   // tables (ids 1004, 1005)
  return r;
}
fn material(p: vec3f, id: f32) -> Mat {
  if (id < 999.5) { return sdfMeshMaterial(id); }
  var m = Mat(vec3f(0.), vec3f(0.), .6, 0.);
  if (id < 1000.5) { m.alb = vec3f(.8, .1, .08); }
  else if (id < 1001.5) { m.alb = vec3f(.1, .25, .85); m.rough = .25; m.metal = 1.; }
  else if (id < 1002.5) { m.alb = vec3f(.9, .75, .15); }
  else if (id > 1003.5) { m.alb = vec3f(.55, .35, .2); m.rough = .7; }   // mesh-mover tables
  else { m.alb = vec3f(0.); m.em = vec3f(1., .55, .2) * 40.; }
  return m;
}
fn isDirectLight(id: f32) -> bool { return id > 1002.5 && id < 1003.5; }
fn sky(d: vec3f) -> vec3f { return mix(vec3f(.9, .95, 1.) * .2, vec3f(.35, .55, 1.) * .25, clamp(d.y, 0., 1.)); }   // dim: GI from the sun dominates
`,

  uniforms(state) {
    const m = movers(state.time);
    return {
      sc: [...m.red, state.lightOn ? 1 : 0, ...m.blue, m.swing, ...m.light, 0],
      lights: {
        sunDir: SUN, sunCol: [16, 14.2, 11.5],
        spheres: state.lightOn ? [{ pos: m.light, r: 0.12, col: [40, 22, 8] }] : [],
      },
    };
  },
};
