// WGSL port of proto/scenes/mesh-test.js (mesh builder copied verbatim).
// Mesh test: the test-room geometry rebuilt as a tessellated triangle mesh (~25k triangles), baked by
// sdf.js/mesh/bake.js. Compare with ?scene=test-room: lighting should match. Extra robustness cases in the
// front-left corner: an open-topped crate (non-watertight) and a single-sided hanging sheet.
import { WGSL_LIB, MESH_SCENE_WGSL } from './common.js';
import { MeshBuilder } from '../mesh/scene.js';

function lightPos(time) {
  const t = time * 0.0005;
  return [1.3 * Math.cos(t), 2.0 + 0.3 * Math.sin(t * 1.7), 1.3 * Math.sin(t)];
}

function buildMesh() {
  const B = new MeshBuilder();
  const white = B.material({ albedo: [.75, .75, .75] });
  const red = B.material({ albedo: [.75, .15, .12] });
  const green = B.material({ albedo: [.15, .6, .15] });
  const ceilLight = B.material({ albedo: [.75, .75, .75], emission: [5, 4.75, 4.25] });
  const blue = B.material({ albedo: [0, 0, 0], emission: [1.6, 4, 8] });
  const gold = B.material({ albedo: [1, .78, .34], rough: .35, metal: 1 });
  const crate = B.material({ albedo: [.6, .45, .3] });
  // room (inward), 10 cm tessellation; wall colours / ceiling light chosen per cell like test-room's material()
  B.box([0, 1.5, 0], [2, 1.5, 2], (face, p) => {
    if (face === '-x') return red;
    if (face === '+x') return green;
    if (face === '+y' && Math.abs(p[0]) < .5 && Math.abs(p[2]) < .5) return ceilLight;
    return white;
  }, 0.1, { inward: true });
  B.box([-.8, .9, -.6], [.4, .9, .4], white, 0.1);
  B.box([.8, .4, .5], [.45, .4, .45], white, 0.1);
  B.sphere([.8, 1.15, .5], .35, gold, 64);
  B.box([1.1, .9, -1.2], [.03, .9, .6], white, 0.1);
  B.sphere([1.55, .5, -1.2], .18, blue, 32);
  // robustness extras: open-topped crate (no +y face) and a single-sided sheet facing the room
  B.box([-1.5, .25, 1.5], [.25, .25, .25], crate, 0.05, { skip: ['+y'] });
  B.quad([-1.9, 1.6, 1.2], [0, 0, -0.6], [0, 0.6, 0], white, 6, 6);
  return B.build({ outside: [[0, 1.5, 0]] });
}

export default {
  name: 'Mesh test (test room as triangles)',
  bounds: { min: [-2, 0, -2], size: [4, 3, 4] },
  probes: { s0: 0.0625, levels: 5 },
  camera: { target: [0, 1.2, 0], yaw: 0.35, pitch: 0.12, dist: 1.8 },
  sdfRes: 160,
  sdfClip: { voxel: 0.02 },       // ?sdf=clipmap
  mesh: buildMesh,

  wgsl: WGSL_LIB + MESH_SCENE_WGSL + /* wgsl */`
fn uLight() -> vec3f { return F.sc[0].xyz; }
fn uLightOn() -> bool { return F.sc[0].w > .5; }
fn sceneDynamic(p: vec3f) -> vec2f {
  if (uLightOn()) { return vec2f(sdSphere(p - uLight(), .15), 1000.); }
  return vec2f(1e9, -1.);
}
fn material(p: vec3f, id: f32) -> Mat {
  if (id > 999.5) { return Mat(vec3f(0.), vec3f(1., .55, .2) * 12., 1., 0.); }
  return sdfMeshMaterial(id);
}
fn isDirectLight(id: f32) -> bool { return id > 999.5; }
fn sky(d: vec3f) -> vec3f { return vec3f(0.); }
`,

  uniforms(state) {
    const lp = lightPos(state.time);
    return { sc: [...lp, state.lightOn ? 1 : 0], lights: { spheres: state.lightOn ? [{ pos: lp, r: 0.15, col: [12, 6.6, 2.4] }] : [] } };
  },
};
