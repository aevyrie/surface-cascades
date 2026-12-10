// WGSL port of proto/scenes/bistro-exterior.js (glTF loader call copied verbatim).
// Amazon Lumberyard Bistro, exterior — assets/bistro/exterior, ~2.8M triangles over ~175 × 50 × 185 m.
// The large-scale perf test for the baked mesh SDF: street at dusk with a low sun, the glTF's emissive street
// lights / shop signs (scaled up), and a car-sized box driving down the street with a headlight sphere light.
import { WGSL_LIB, MESH_SCENE_WGSL } from './common.js';
import { loadGltf } from '../mesh/gltf.js';

const SUN = (() => { const v = [0.7, 0.18, -0.45], l = Math.hypot(...v); return v.map(c => c / l); })();
// car path (x,z) along the street, ground height
const PATH = { a: [30, 29], b: [88, 29], y: 0.37 };   // straight street along +x (z ≈ 26..32)

function movers(time) {
  const t = 0.5 + 0.5 * Math.sin(time * 0.0002);
  const x = PATH.a[0] + (PATH.b[0] - PATH.a[0]) * t, z = PATH.a[1] + (PATH.b[1] - PATH.a[1]) * t;
  const dir = Math.cos(time * 0.0002) >= 0 ? 1 : -1;  // driving direction (sign of dt)
  const dx = (PATH.b[0] - PATH.a[0]), dz = (PATH.b[1] - PATH.a[1]), L = Math.hypot(dx, dz);
  return {
    car: [x, PATH.y + 0.75, z], heading: Math.atan2(dz, dx),
    lamp: [x + dir * dx / L * 2.4, PATH.y + 0.7, z + dir * dz / L * 2.4],
  };
}

export default {
  name: 'Bistro exterior (glTF, 2.8M tris)',
  sdfRes: 384,
  sdfClip: { voxel: 0.1 },        // ?sdf=clipmap: 10 cm finest clip level (baked: 48 cm)
  probes: { s0: 1.0, levels: 5, maxRay: 120 },
  camera: { target: [52, 2.5, 29], yaw: -1.35, pitch: 0.12, dist: 14, maxDist: 40 },
  mesh: () => loadGltf(new URL('../assets/bistro/exterior/BistroExterior.gltf', import.meta.url), { emissiveScale: 6 })
    .then(m => ({ ...m, outside: [[52, 2.5, 29], [60, 2, 55], [0, 42, 0]] })),
  // bounds: filled in by sdf.js from the mesh

  wgsl: WGSL_LIB + MESH_SCENE_WGSL + /* wgsl */`
fn uCar() -> vec3f { return F.sc[0].xyz; }
fn uOn() -> bool { return F.sc[0].w > .5; }
fn uLamp() -> vec3f { return F.sc[1].xyz; }
fn uHeading() -> f32 { return F.sc[1].w; }
fn sceneDynamic(p: vec3f) -> vec2f {
  if (!uOn()) { return vec2f(1e9, -1.); }
  var q = p - uCar(); let c = cos(uHeading()); let s = sin(uHeading());
  let xz = mat2x2f(c, -s, s, c) * q.xz; q = vec3f(xz.x, q.y, xz.y);
  var r = vec2f(sdBox(q, vec3f(2.1, .55, .9)) - .15, 1000.);
  r = opU(r, vec2f(sdSphere(p - uLamp(), .15), 1001.));
  return r;
}
fn material(p: vec3f, id: f32) -> Mat {
  if (id < 999.5) { return sdfMeshMaterial(id); }
  var m = Mat(vec3f(0.), vec3f(0.), .3, 1.);
  if (id < 1000.5) { m.alb = vec3f(.8, .15, .1); }
  else { m.alb = vec3f(0.); m.em = vec3f(1., .9, .7) * 60.; }
  return m;
}
fn isDirectLight(id: f32) -> bool { return id > 1000.5; }
fn sky(d: vec3f) -> vec3f {
  let h = clamp(d.y, 0., 1.);
  return mix(vec3f(1., .55, .3) * .9, vec3f(.12, .18, .4) * .8, pow(h, .5));
}
`,

  uniforms(state) {
    const m = movers(state.time);
    return {
      sc: [...m.car, state.lightOn ? 1 : 0, ...m.lamp, m.heading],
      lights: {
        sunDir: SUN, sunCol: [5, 2.6, 1.2],
        spheres: state.lightOn ? [{ pos: m.lamp, r: 0.15, col: [60, 54, 42] }] : [],
      },
    };
  },
};
