// WGSL port of proto/scenes/bistro-interior.js (glTF loader call copied verbatim).
// Amazon Lumberyard Bistro, interior (wine) — assets/bistro/interior, ~1.2M opaque triangles after glass/water
// (BLEND) is skipped by the loader. Large-scale perf test for the baked mesh SDF. Dark bar: low sun + sky through
// the windows, the glTF's emissive lamps (scaled up), and a person-sized box walking through the room.
import { WGSL_LIB, MESH_SCENE_WGSL } from './common.js';
import { loadGltf } from '../mesh/gltf.js';

const SUN = (() => { const v = [-0.55, 0.42, 0.6], l = Math.hypot(...v); return v.map(c => c / l); })();
const PATH = { a: [3.8, -1.2], b: [7.8, -4.6] };   // walking path across the floor (x,z)

function movers(time) {
  const t = 0.5 + 0.5 * Math.sin(time * 0.00025);
  return { person: [PATH.a[0] + (PATH.b[0] - PATH.a[0]) * t, 0.3 + 0.9, PATH.a[1] + (PATH.b[1] - PATH.a[1]) * t] };
}

export default {
  name: 'Bistro interior (glTF, 1.2M tris)',
  bounds: { min: [-3.05, 0.2, -20.45], size: [23.05, 10.85, 28.55] },
  probes: { s0: 0.25, levels: 5, maxRay: 30 },
  camera: { target: [5.5, 1.5, -2.5], yaw: 2.4, pitch: 0.15, dist: 4, maxDist: 10 },
  sdfRes: 320,
  sdfClip: { voxel: 0.04 },       // ?sdf=clipmap: 4 cm finest clip level (baked: 9 cm)
  mesh: () => loadGltf(new URL('../assets/bistro/interior/BistroInterior_Wine.gltf', import.meta.url), { emissiveScale: 6 })
    .then(m => ({ ...m, outside: [[5.5, 1.5, -2.5]] })),

  wgsl: WGSL_LIB + MESH_SCENE_WGSL + /* wgsl */`
fn uPerson() -> vec3f { return F.sc[0].xyz; }
fn uOn() -> bool { return F.sc[0].w > .5; }
fn sceneDynamic(p: vec3f) -> vec2f {
  if (!uOn()) { return vec2f(1e9, -1.); }
  return vec2f(sdBox(p - uPerson(), vec3f(.25, .9, .18)) - .05, 1000.);
}
fn material(p: vec3f, id: f32) -> Mat {
  if (id < 999.5) { return sdfMeshMaterial(id); }
  return Mat(vec3f(.7, .2, .15), vec3f(0.), .8, 0.);
}
fn isDirectLight(id: f32) -> bool { return false; }
fn sky(d: vec3f) -> vec3f { return mix(vec3f(1., .8, .6) * 1.5, vec3f(.3, .45, .9) * 1.2, clamp(d.y * 1.5, 0., 1.)); }
`,

  uniforms(state) {
    const m = movers(state.time);
    return { sc: [...m.person, state.lightOn ? 1 : 0], lights: { sunDir: SUN, sunCol: [9, 6.5, 4.2] } };
  },
};
