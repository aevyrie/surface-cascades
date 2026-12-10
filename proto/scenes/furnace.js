// White furnace test. A closed room where EVERY surface (walls, objects, the moving objects) has the same
// albedo a = 0.5 and the same uniform emitted radiance Le = 1.
//
// Expected result: the radiance field is uniform. With infinite bounces every surface's outgoing radiance is
//     L = Le + a·L  =>  L = Le / (1 - a) = 1 / (1 - 0.5) = 2.0
// and the irradiance on every surface is E = π·L = 2π ≈ 6.283 (irrAt should return this everywhere).
// After n bounces of feedback L_n = Le·(1 - a^(n+1))/(1 - a), so it converges to 2.0 within a few frames.
// With bounce off (emission only) the image should be uniform at Le + a·Le = 1.5.
// Displayed value with the viewer's tonemap c = 1 - exp(-L·expo), then ^(1/2.2): at expo 1.2, L=2 -> 0.954.
// The rough-metal sphere uses the same albedo (as F0) and emission, so in a uniform field its reflection
// is also 2.0: any visible variation on it is glossy-lookup error.
//
// So ANY visible variation (edges, corners, thin walls, the narrow slot, around the moving objects) is error:
// light leaks, energy loss, missing probes, or interpolation bias. The moving objects (state.lightOn) should be
// invisible except for their silhouettes; if they cast "shadows" or halos, that's error too.
import { sdBox, sdSphere, SDF_LIB, LIGHTS_GLSL, bindLights } from './common.js';

function movers(time) {
  const t = time * 0.0007;
  return {
    sph: [0.9 * Math.cos(t), 2.4 + 0.2 * Math.sin(1.7 * t), 0.9 * Math.sin(t)],
    box: [0.05, 1.1 - 0.85 * Math.cos(0.8 * t), -0.4],   // rises from the floor to y=2 and back
  };
}

export default {
  name: 'White furnace',
  bounds: { min: [-1.5625, -0.0625, -1.5625], size: [3.125, 3.125, 3.125] },
  probes: { s0: 0.0625, levels: 5 },
  camera: { target: [0, 1.2, 0], yaw: 0.6, pitch: 0.15, dist: 1.3, maxDist: 1.6 },

  sdf(x, y, z) {
    let d = -sdBox(x, y - 1.5, z, 1.5, 1.5, 1.5);                               // closed room
    d = Math.min(d, sdSphere(x - 0.6, y - 0.6, z - 0.5, 0.6));                  // big sphere touching floor
    d = Math.min(d, sdBox(x + 0.7, y - 0.5, z + 0.6, 0.4, 0.5, 0.4));           // box
    d = Math.min(d, sdBox(x + 0.9, y - 0.9, z - 0.6, 0.6, 0.9, 0.025));         // thin wall (5 cm < s0)
    d = Math.min(d, sdBox(x - 1.0, y - 1.2, z + 1.25, 0.5, 1.2, 0.08));         // two slabs with a 4 cm slot
    d = Math.min(d, sdBox(x - 1.0, y - 1.2, z + 1.05, 0.5, 1.2, 0.08));         //  between them (narrow crevice)
    d = Math.min(d, sdSphere(x + 0.8, y - 1.55, z - 1.0, 0.3));                 // rough metal sphere (floating)
    return d;
  },

  glsl: SDF_LIB + LIGHTS_GLSL + `
uniform vec3 uSph, uBox; uniform bool uMove;
// ids: 0 diffuse furnace material, 1 rough-metal furnace material
vec2 sceneStatic(vec3 p){
  vec2 r=vec2(-sdBox(p-vec3(0,1.5,0),vec3(1.5)),0.);
  r=opU(r,vec2(sdSphere(p-vec3(.6,.6,.5),.6),0.));
  r=opU(r,vec2(sdBox(p-vec3(-.7,.5,-.6),vec3(.4,.5,.4)),0.));
  r=opU(r,vec2(sdBox(p-vec3(-.9,.9,.6),vec3(.6,.9,.025)),0.));
  r=opU(r,vec2(sdBox(p-vec3(1.,1.2,-1.25),vec3(.5,1.2,.08)),0.));
  r=opU(r,vec2(sdBox(p-vec3(1.,1.2,-1.05),vec3(.5,1.2,.08)),0.));
  r=opU(r,vec2(sdSphere(p-vec3(-.8,1.55,1.),.3),1.));
  return r;
}
vec2 sceneDynamic(vec3 p){
  if(!uMove) return vec2(1e9,-1.);
  return opU(vec2(sdSphere(p-uSph,.25),0.),vec2(sdBox(p-uBox,vec3(.25)),0.));
}
void material(vec3 p, float id, out vec3 alb, out vec3 em, out float rough, out float metal){
  alb=vec3(.5); em=vec3(1.); rough=1.; metal=0.;
  if(id>.5){ rough=.35; metal=1.; }
}
bool isDirectLight(float id){ return false; }
vec3 sky(vec3 d){ return vec3(0); }
`,

  bind(gl, prog, state) {
    const m = movers(state.time);
    gl.uniform3fv(gl.getUniformLocation(prog, 'uSph'), m.sph);
    gl.uniform3fv(gl.getUniformLocation(prog, 'uBox'), m.box);
    gl.uniform1i(gl.getUniformLocation(prog, 'uMove'), state.lightOn ? 1 : 0);
    bindLights(gl, prog, {});
  },
};
