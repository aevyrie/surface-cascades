// The original v1 scene: closed room, ceiling light, moving orange light, blue light behind a thin wall.
import { sdBox, sdSphere, SDF_LIB, LIGHTS_GLSL, bindLights } from './common.js';

function lightPos(time) {
  const t = time * 0.0005;
  return [1.3 * Math.cos(t), 2.0 + 0.3 * Math.sin(t * 1.7), 1.3 * Math.sin(t)];
}

export default {
  name: 'Test room',
  bounds: { min: [-2, 0, -2], size: [4, 3, 4] },
  probes: { s0: 0.0625, levels: 5 },
  camera: { target: [0, 1.2, 0], yaw: 0.35, pitch: 0.12, dist: 1.8 },
  // The only moving object is the orange light: a direct-light emitter (black albedo), so pose only, no probes.
  movers: [{ name: 'orange light', mat: 4, probes: false, pose: s => ({ on: !!s.lightOn, pos: lightPos(s.time) }) }],

  sdf(x, y, z) {
    let d = -sdBox(x, y - 1.5, z, 2, 1.5, 2);
    d = Math.min(d, sdBox(x + 0.8, y - 0.9, z + 0.6, 0.4, 0.9, 0.4));
    d = Math.min(d, sdBox(x - 0.8, y - 0.4, z - 0.5, 0.45, 0.4, 0.45));
    d = Math.min(d, sdSphere(x - 0.8, y - 1.15, z - 0.5, 0.35));
    d = Math.min(d, sdBox(x - 1.1, y - 0.9, z + 1.2, 0.03, 0.9, 0.6));
    d = Math.min(d, sdSphere(x - 1.55, y - 0.5, z + 1.2, 0.18));
    return d;
  },

  glsl: SDF_LIB + LIGHTS_GLSL + `
uniform vec3 uLight; uniform bool uLightOn;
// ids: 0 room, 1 white objects, 2 thin wall, 3 blue emitter, 4 moving light, 5 rough gold sphere
vec2 sceneStatic(vec3 p){
  vec2 r=vec2(-sdBox(p-vec3(0,1.5,0),vec3(2,1.5,2)),0.);
  r=opU(r,vec2(sdBox(p-vec3(-.8,.9,-.6),vec3(.4,.9,.4)),1.));
  r=opU(r,vec2(sdBox(p-vec3(.8,.4,.5),vec3(.45,.4,.45)),1.));
  r=opU(r,vec2(sdSphere(p-vec3(.8,1.15,.5),.35),5.));
  r=opU(r,vec2(sdBox(p-vec3(1.1,.9,-1.2),vec3(.03,.9,.6)),2.));
  r=opU(r,vec2(sdSphere(p-vec3(1.55,.5,-1.2),.18),3.));
  return r;
}
vec2 sceneDynamic(vec3 p){ return uLightOn ? vec2(sdSphere(p-uLight,.15),4.) : vec2(1e9,-1.); }
void material(vec3 p, float id, out vec3 alb, out vec3 em, out float rough, out float metal){
  alb=vec3(.75); em=vec3(0); rough=1.; metal=0.;
  if(id<.5){
    if(p.x<-1.97) alb=vec3(.75,.15,.12);
    else if(p.x>1.97) alb=vec3(.15,.6,.15);
    if(p.y>2.97 && abs(p.x)<.5 && abs(p.z)<.5) em=vec3(1.,.95,.85)*5.;
  } else if(id>2.5 && id<3.5){ alb=vec3(0); em=vec3(.2,.5,1.)*8.; }
  else if(id>3.5 && id<4.5){ alb=vec3(0); em=vec3(1.,.55,.2)*12.; }
  else if(id>4.5){ alb=vec3(1.,.78,.34); rough=.35; metal=1.; }
}
bool isDirectLight(float id){ return id>3.5 && id<4.5; }
vec3 sky(vec3 d){ return vec3(0); }
`,

  bind(gl, prog, state) {
    const lp = this.movers[0].pose(state).pos;
    gl.uniform3fv(gl.getUniformLocation(prog, 'uLight'), lp);
    gl.uniform1i(gl.getUniformLocation(prog, 'uLightOn'), state.lightOn ? 1 : 0);
    bindLights(gl, prog, { spheres: state.lightOn ? [{ pos: lp, r: 0.15, col: [12, 6.6, 2.4] }] : [] });
  },
};
