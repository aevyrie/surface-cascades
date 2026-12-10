// Amazon Lumberyard Bistro, exterior — assets/bistro/exterior, ~2.8M triangles over ~175 × 50 × 185 m.
// The large-scale perf test for the baked mesh SDF: street at dusk with a low sun, the glTF's emissive street
// lights / shop signs (scaled up), and a car-sized box driving down the street with a headlight sphere light.
import { SDF_LIB, LIGHTS_GLSL, bindLights } from './common.js';
import { MESH_SCENE_GLSL } from '../mesh/scene.js';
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

  glsl: SDF_LIB + LIGHTS_GLSL + MESH_SCENE_GLSL + `
uniform vec3 uCar, uLamp; uniform float uHeading; uniform bool uOn;
vec2 sceneDynamic(vec3 p){
  if(!uOn) return vec2(1e9,-1.);
  vec3 q=p-uCar; float c=cos(uHeading), s=sin(uHeading); q.xz=mat2(c,-s,s,c)*q.xz;
  vec2 r=vec2(sdBox(q,vec3(2.1,.55,.9))-.15,1000.);
  r=opU(r,vec2(sdSphere(p-uLamp,.15),1001.));
  return r;
}
void material(vec3 p, float id, out vec3 alb, out vec3 em, out float rough, out float metal){
  if(id<999.5){ sdfMeshMaterial(id,alb,em,rough,metal); return; }
  em=vec3(0); rough=.3; metal=1.;
  if(id<1000.5) alb=vec3(.8,.15,.1);
  else { alb=vec3(0); em=vec3(1.,.9,.7)*60.; }
}
bool isDirectLight(float id){ return id>1000.5; }
vec3 sky(vec3 d){
  float h=clamp(d.y,0.,1.);
  return mix(vec3(1.,.55,.3)*.9, vec3(.12,.18,.4)*.8, pow(h,.5));
}
`,

  bind(gl, prog, state) {
    const m = movers(state.time), L = n => gl.getUniformLocation(prog, n);
    gl.uniform3fv(L('uCar'), m.car); gl.uniform3fv(L('uLamp'), m.lamp);
    gl.uniform1f(L('uHeading'), m.heading); gl.uniform1i(L('uOn'), state.lightOn ? 1 : 0);
    bindLights(gl, prog, {
      sunDir: SUN, sunCol: [5, 2.6, 1.2],
      spheres: state.lightOn ? [{ pos: m.lamp, r: 0.15, col: [60, 54, 42] }] : [],
    });
  },
};
