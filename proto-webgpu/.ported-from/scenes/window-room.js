// Dark room lit only through a window: direct sun (bindLights) + sky (sky()) coming in through a 2 m × 1.2 m
// opening with a mullion in the +x wall. The sunbeam lands on a saturated red rug, so nearly all the light in
// the room is one-bounce-or-more and should be strongly tinted red (ceiling!). One side wall is bright yellow.
// A white sphere (state.lightOn) slides through the sunbeam: when it is lit it throws white bounce light
// around and its shadow on the rug dims the red bounce. A rough copper sphere and a rough steel box test glossy.
// Tests: bounce-dominated lighting, color bleeding, small-aperture sky light, dynamic indirect from a moving
// object in a beam. NOTE: with the stub directLight() the room only gets sky light through the window.
//
// Interior: x in [-3,3], y in [0,3], z in [-2.5,2.5]. Walls 0.3 m thick (outside faces are outside the bounds).
// Sun direction (toward the sun) (1,.75,.25)/|..|: the beam hits the floor at x≈0.1..1.7, z≈-1.7..0.7.
import { sdBox, sdSphere, SDF_LIB, LIGHTS_GLSL, bindLights } from './common.js';

const SUN = (() => { const v = [1, 0.75, 0.25], l = Math.hypot(...v); return v.map(c => c / l); })();

function ballPos(time) {
  const t = time * 0.0005;
  return [1.2, 0.62, -0.4 + 1.7 * Math.sin(t)];
}

export default {
  name: 'Window room (sun + sky only)',
  bounds: { min: [-3.0625, -0.0625, -2.5625], size: [6.125, 3.125, 5.125] },
  // Bake the SDF over the whole shell (walls to |x| 3.3): outside the baked volume solid stays solid, so the walls'
  // edge would otherwise extend outwards and seal the window. Bounds grown by 12 voxels a side: same voxel and grid
  // alignment as the default (160 over 6.125 m).
  sdfBounds: { min: [-3.521875, -0.521875, -3.021875], size: [7.04375, 4.04375, 6.04375] }, sdfVoxel: 6.125 / 160,
  probes: { s0: 0.0625, levels: 5 },
  camera: { target: [0.8, 0.9, -0.6], yaw: -1.13, pitch: 0.28, dist: 3.9, maxDist: 4.2 },
  // Moving objects with object-space probes (movers.js). pose() also drives the GLSL uniforms in bind().
  movers: [{ name: 'white ball', mat: 5, bounds: { min: [-0.35, -0.35, -0.35], size: [0.7, 0.7, 0.7] },
    sdf: (x, y, z) => sdSphere(x, y, z, 0.35), pose: s => ({ on: !!s.lightOn, pos: ballPos(s.time) }) }],

  sdf(x, y, z) {
    let d = Math.max(sdBox(x, y - 1.5, z, 3.3, 1.8, 2.8), -sdBox(x, y - 1.5, z, 3, 1.5, 2.5));   // room shell
    d = Math.max(d, -sdBox(x - 3.15, y - 1.6, z, 0.3, 0.6, 1.0));                                // window hole
    d = Math.min(d, sdBox(x - 3.15, y - 1.6, z, 0.15, 0.6, 0.04));                                // mullion
    d = Math.min(d, sdBox(x - 3.15, y - 1.6, z, 0.15, 0.03, 1.0));                                // transom
    d = Math.min(d, sdBox(x - 1.0, y - 0.01, z + 0.4, 1.1, 0.01, 1.2));                           // red rug
    d = Math.min(d, sdBox(x + 1.6, y - 0.375, z - 1.4, 0.5, 0.375, 0.5));                         // white table
    d = Math.min(d, sdSphere(x + 1.6, y - 1.05, z - 1.4, 0.3));                                   // copper sphere
    d = Math.min(d, sdBox(x + 2.5, y - 0.9, z + 1.6, 0.3, 0.9, 0.5));                             // steel cabinet
    d = Math.min(d, sdBox(x + 2.55, y - 0.45, z - 0.2, 0.4, 0.45, 1.1));                          // sofa block
    return d;
  },

  glsl: SDF_LIB + LIGHTS_GLSL + `
uniform vec3 uBall; uniform bool uBallOn;
// ids: 0 room, 1 white furniture, 2 rug, 3 copper, 4 steel, 5 moving white ball, 6 window frame
vec2 sceneStatic(vec3 p){
  float s=max(sdBox(p-vec3(0,1.5,0),vec3(3.3,1.8,2.8)),-sdBox(p-vec3(0,1.5,0),vec3(3,1.5,2.5)));
  s=max(s,-sdBox(p-vec3(3.15,1.6,0),vec3(.3,.6,1.)));
  vec2 r=vec2(s,0.);
  r=opU(r,vec2(min(sdBox(p-vec3(3.15,1.6,0),vec3(.15,.6,.04)),sdBox(p-vec3(3.15,1.6,0),vec3(.15,.03,1.))),6.));
  r=opU(r,vec2(sdBox(p-vec3(1.,.01,-.4),vec3(1.1,.01,1.2)),2.));
  r=opU(r,vec2(sdBox(p-vec3(-1.6,.375,1.4),vec3(.5,.375,.5)),1.));
  r=opU(r,vec2(sdSphere(p-vec3(-1.6,1.05,1.4),.3),3.));
  r=opU(r,vec2(sdBox(p-vec3(-2.5,.9,-1.6),vec3(.3,.9,.5)),4.));
  r=opU(r,vec2(sdBox(p-vec3(-2.55,.45,.2),vec3(.4,.45,1.1)),1.));
  return r;
}
vec2 sceneDynamic(vec3 p){ return uBallOn ? vec2(sdSphere(p-uBall,.35),5.) : vec2(1e9,-1.); }
void material(vec3 p, float id, out vec3 alb, out vec3 em, out float rough, out float metal){
  alb=vec3(.75); em=vec3(0); rough=1.; metal=0.;
  if(id<.5){
    if(p.z<-2.49) alb=vec3(.85,.68,.08);            // yellow wall
    else if(p.y<.01) alb=vec3(.45,.32,.2);          // wooden floor
    else if(p.y>2.99) alb=vec3(.85);                // white ceiling
  }
  else if(id<1.5) alb=vec3(.8);
  else if(id<2.5) alb=vec3(.8,.04,.03);             // red rug
  else if(id<3.5){ alb=vec3(.95,.64,.54); rough=.25; metal=1.; }
  else if(id<4.5){ alb=vec3(.62,.62,.64); rough=.45; metal=1.; }
  else if(id<5.5) alb=vec3(.9);
  else alb=vec3(.3,.25,.2);
}
bool isDirectLight(float id){ return false; }
vec3 sky(vec3 d){
  if(d.y<0.) return vec3(.32,.3,.25);               // sunlit ground outside (stand-in, no geometry there)
  return mix(vec3(.75,.85,1.)*1.2,vec3(.25,.45,.95),sqrt(d.y));
}
`,

  bind(gl, prog, state) {
    const ball = this.movers[0].pose(state);
    gl.uniform3fv(gl.getUniformLocation(prog, 'uBall'), ball.pos);
    gl.uniform1i(gl.getUniformLocation(prog, 'uBallOn'), ball.on ? 1 : 0);
    bindLights(gl, prog, { sunDir: SUN, sunCol: [8, 7.2, 6] });
  },
};
