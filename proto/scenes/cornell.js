// Cornell box: red/green side walls, white floor/back/ceiling, ceiling area light (emissive geometry),
// a short and a tall rotated block, a rough gold sphere on the short block (glossy test), and a saturated blue
// sphere orbiting under the light (state.lightOn) that occludes the light and tints the walls as it passes.
// Interior is x,z in [-1,1], y in [0,2]; the front (z=+1) is open, the camera looks in from +z.
// Tests: color bleeding between walls and blocks, contact shadows/occlusion, dynamic bounce from a moving occluder.
import { sdBox, sdSphere, SDF_LIB, LIGHTS_GLSL, bindLights } from './common.js';

// Block rotation (0.3 rad about y). Literals are shared verbatim by JS and GLSL.
const C = 0.955336489, S = 0.295520207;

function orbPos(time) {
  const t = time * 0.0006;
  return [0.6 * Math.cos(t), 1.45 + 0.08 * Math.sin(t * 2.3), 0.6 * Math.sin(t)];
}

export default {
  name: 'Cornell box',
  bounds: { min: [-1.0625, -0.0625, -1.0625], size: [2.125, 2.125, 2.125] },
  probes: { s0: 0.0625, levels: 5 },
  camera: { target: [0, 1, 0], yaw: 0, pitch: 0, dist: 3.4, maxDist: 5 },
  // Moving objects with object-space probes (movers.js). pose() also drives the GLSL uniforms in bind().
  movers: [{ name: 'blue sphere', mat: 4, bounds: { min: [-0.18, -0.18, -0.18], size: [0.36, 0.36, 0.36] },
    sdf: (x, y, z) => sdSphere(x, y, z, 0.18), pose: s => ({ on: !!s.lightOn, pos: orbPos(s.time) }) }],

  sdf(x, y, z) {
    // open-front shell, 0.2 m thick (outside faces lie outside the probe bounds)
    let d = Math.max(sdBox(x, y - 1, z, 1.2, 1.2, 1.2), -sdBox(x, y - 1, z - 0.5, 1, 1, 1.5));
    d = Math.min(d, sdBox(x, y - 2, z, 0.25, 0.01, 0.2));                       // ceiling light
    let qx = x - 0.35, qz = z - 0.35;                                           // short block, rotated -0.3
    d = Math.min(d, sdBox(C * qx + S * qz, y - 0.3, -S * qx + C * qz, 0.3, 0.3, 0.3));
    qx = x + 0.35; qz = z + 0.35;                                               // tall block, rotated +0.3
    d = Math.min(d, sdBox(C * qx - S * qz, y - 0.6, S * qx + C * qz, 0.3, 0.6, 0.3));
    d = Math.min(d, sdSphere(x - 0.35, y - 0.82, z - 0.35, 0.22));              // gold sphere
    return d;
  },

  glsl: SDF_LIB + LIGHTS_GLSL + `
uniform vec3 uOrb; uniform bool uOrbOn;
// ids: 0 walls, 1 blocks, 2 rough gold, 3 ceiling light, 4 blue orbiting sphere
vec2 sceneStatic(vec3 p){
  vec2 r=vec2(max(sdBox(p-vec3(0,1,0),vec3(1.2)),-sdBox(p-vec3(0,1,.5),vec3(1,1,1.5))),0.);
  r=opU(r,vec2(sdBox(p-vec3(0,2,0),vec3(.25,.01,.2)),3.));
  vec3 q=p-vec3(.35,0,.35);
  r=opU(r,vec2(sdBox(vec3(.955336489*q.x+.295520207*q.z,p.y-.3,-.295520207*q.x+.955336489*q.z),vec3(.3)),1.));
  q=p-vec3(-.35,0,-.35);
  r=opU(r,vec2(sdBox(vec3(.955336489*q.x-.295520207*q.z,p.y-.6,.295520207*q.x+.955336489*q.z),vec3(.3,.6,.3)),1.));
  r=opU(r,vec2(sdSphere(p-vec3(.35,.82,.35),.22),2.));
  return r;
}
vec2 sceneDynamic(vec3 p){ return uOrbOn ? vec2(sdSphere(p-uOrb,.18),4.) : vec2(1e9,-1.); }
void material(vec3 p, float id, out vec3 alb, out vec3 em, out float rough, out float metal){
  alb=vec3(.725,.71,.68); em=vec3(0); rough=1.; metal=0.;
  if(id<.5){
    if(p.x<-.99) alb=vec3(.63,.065,.05);
    else if(p.x>.99) alb=vec3(.14,.45,.091);
  } else if(id<2.5 && id>1.5){ alb=vec3(1.,.78,.34); rough=.3; metal=1.; }
  else if(id<3.5 && id>2.5){ alb=vec3(.78); em=vec3(1.,.85,.6)*16.; }
  else if(id>3.5){ alb=vec3(.05,.2,.85); }
}
bool isDirectLight(float id){ return false; }
vec3 sky(vec3 d){ return vec3(0); }
`,

  bind(gl, prog, state) {
    const orb = this.movers[0].pose(state);
    gl.uniform3fv(gl.getUniformLocation(prog, 'uOrb'), orb.pos);
    gl.uniform1i(gl.getUniformLocation(prog, 'uOrbOn'), orb.on ? 1 : 0);
    bindLights(gl, prog, {});
  },
};
