// Amazon Lumberyard Bistro, interior (wine) — assets/bistro/interior, ~1.2M opaque triangles after glass/water
// (BLEND) is skipped by the loader. Large-scale perf test for the baked mesh SDF. Dark bar: low sun + sky through
// the windows, the glTF's emissive lamps (scaled up), and a person-sized box walking through the room.
import { SDF_LIB, LIGHTS_GLSL, bindLights } from './common.js';
import { MESH_SCENE_GLSL } from '../mesh/scene.js';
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

  glsl: SDF_LIB + LIGHTS_GLSL + MESH_SCENE_GLSL + `
uniform vec3 uPerson; uniform bool uOn;
vec2 sceneDynamic(vec3 p){
  if(!uOn) return vec2(1e9,-1.);
  return vec2(sdBox(p-uPerson,vec3(.25,.9,.18))-.05,1000.);
}
void material(vec3 p, float id, out vec3 alb, out vec3 em, out float rough, out float metal){
  if(id<999.5){ sdfMeshMaterial(id,alb,em,rough,metal); return; }
  alb=vec3(.7,.2,.15); em=vec3(0); rough=.8; metal=0.;
}
bool isDirectLight(float id){ return false; }
vec3 sky(vec3 d){ return mix(vec3(1.,.8,.6)*1.5, vec3(.3,.45,.9)*1.2, clamp(d.y*1.5,0.,1.)); }
`,

  bind(gl, prog, state) {
    const m = movers(state.time);
    gl.uniform3fv(gl.getUniformLocation(prog, 'uPerson'), m.person);
    gl.uniform1i(gl.getUniformLocation(prog, 'uOn'), state.lightOn ? 1 : 0);
    bindLights(gl, prog, { sunDir: SUN, sunCol: [9, 6.5, 4.2] });
  },
};
