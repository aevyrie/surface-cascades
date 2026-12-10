// Crytek Sponza (Khronos glTF-Sample-Assets, assets/sponza/, ~262k triangles, ~30 × 12.5 × 18 m): the
// artist-mesh test for the baked SDF (sdf.js + mesh/bake.js + mesh/gltf.js). Static geometry is the glTF
// (materials: base colour × average texture colour); sun through the open roof, so most of the arcades and
// galleries are lit by bounce light. Moving (state.lightOn): a red and a blue ball, a swinging yellow banner,
// and a small orange sphere light (direct) patrolling the ground-floor arcade. Two wooden tables (one triangle mesh,
// one shared field) slide and turn across the courtyard: mesh movers (scene.movers with `mesh`, see sdf.js).
import { SDF_LIB, LIGHTS_GLSL, bindLights } from './common.js';
import { MESH_SCENE_GLSL, MeshBuilder } from '../mesh/scene.js';
import { loadGltf } from '../mesh/gltf.js';

// Sun from -z at ~57° elevation. Sponza's courtyard is only ~4 m wide (z ∈ [-2.6, 1.4]) and ~11 m deep, so a sun
// lower than ~50° never reaches a floor (checked by brute-force ray casts against the mesh); at 57° it falls
// through the columns onto the +z upper-gallery floor (y ≈ 3) and the top of the walls. The ground-floor arcades,
// the courtyard floor and the curtains are lit by bounce light only (+ a dim sky).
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
  // Perf (M5, 1×, other GPU users present): cost is dominated by the cascades (probe count), not by resolution,
// raster or reflections: s0=0.25/5 levels ≈ 6 fps, s0=0.5/4 ≈ 14–17 fps, s0=1/4 ≈ 29 fps; 0.5× res or refl=0
// change < 10%. Default favours frame rate; ?s0=0.5 for finer GI. ?levels= / ?maxRay= also tunable.
  probes: { s0: +(Q.get('s0') || 1.0), levels: +(Q.get('levels') || 4), maxRay: +(Q.get('maxRay') || 20) },
  camera: { target: [-4, 3.9, 2.9], yaw: 1.571, pitch: 0.12, dist: 6, maxDist: 14 },   // +z upper gallery, looking -x
  sdfRes: 320,
  mesh: () => loadGltf(new URL('../assets/sponza/Sponza.gltf', import.meta.url)).then(m => ({ ...m, outside: [[0, 3, 0], [0, 11, 0]] })),
  sdfClip: { voxel: 0.05 },       // ?sdf=clipmap: 5 cm finest clip level (baked: 9.4 cm)
  movers: [0, 1].map(k => ({ name: 'table ' + (k + 1), mat: 1004 + k, mesh: TABLE,
    pose: s => ({ on: !!s.lightOn, ...tables(s.time)[k] }) })),

  glsl: SDF_LIB + LIGHTS_GLSL + MESH_SCENE_GLSL + `
uniform vec3 uRed, uBlue, uLight; uniform float uSwing; uniform bool uOn;
vec2 sceneDynamic(vec3 p){
  if(!uOn) return vec2(1e9,-1.);
  vec2 r=vec2(sdSphere(p-uRed,.55),1000.);
  r=opU(r,vec2(sdSphere(p-uBlue,.45),1001.));
  // banner hanging from (0,9.5,0), swinging about the z axis
  vec3 q=p-vec3(0,9.5,0); float c=cos(uSwing), s=sin(uSwing); q.xy=mat2(c,s,-s,c)*q.xy;
  r=opU(r,vec2(sdBox(q-vec3(0,-2.2,0),vec3(1.1,1.6,.04)),1002.));
  r=opU(r,vec2(sdSphere(p-uLight,.12),1003.));
  r=opU(r,sdfMeshMovers(p));   // tables (ids 1004, 1005)
  return r;
}
void material(vec3 p, float id, out vec3 alb, out vec3 em, out float rough, out float metal){
  if(id<999.5){ sdfMeshMaterial(id,alb,em,rough,metal); return; }
  em=vec3(0); rough=.6; metal=0.;
  if(id<1000.5) alb=vec3(.8,.1,.08);
  else if(id<1001.5){ alb=vec3(.1,.25,.85); rough=.25; metal=1.; }
  else if(id<1002.5) alb=vec3(.9,.75,.15);
  else if(id>1003.5){ alb=vec3(.55,.35,.2); rough=.7; }
  else { alb=vec3(0); em=vec3(1.,.55,.2)*40.; }
}
bool isDirectLight(float id){ return id>1002.5 && id<1003.5; }
vec3 sky(vec3 d){ return mix(vec3(.9,.95,1.)*.2, vec3(.35,.55,1.)*.25, clamp(d.y,0.,1.)); }   // dim: GI from the sun dominates
`,

  bind(gl, prog, state) {
    const m = movers(state.time), L = (n) => gl.getUniformLocation(prog, n);
    gl.uniform3fv(L('uRed'), m.red); gl.uniform3fv(L('uBlue'), m.blue); gl.uniform3fv(L('uLight'), m.light);
    gl.uniform1f(L('uSwing'), m.swing); gl.uniform1i(L('uOn'), state.lightOn ? 1 : 0);
    bindLights(gl, prog, {
      sunDir: SUN, sunCol: [16, 14.2, 11.5],
      spheres: state.lightOn ? [{ pos: m.light, r: 0.12, col: [40, 22, 8] }] : [],
    });
  },
};
