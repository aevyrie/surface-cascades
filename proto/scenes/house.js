// Two-story house interior: multi-bounce transport through doorways, leaking through thin walls,
// overhangs / multiple floors.
//
// Plan (interior x 0..10, y 0..6, z 0..6; floor slab at y 2.9..3.1):
//   Ground floor                         Upper floor
//   A  x 0..3.9   sunroom, double height  A' mezzanine (overhang) over z 3.5..6, railing at z 3.5
//      (south windows at z=0, low+high)      upper wall x 3.8..4.2 (0.4 thick), doorway z 4.2..5.2
//   wall x 3.9..4.1 (0.2), doorway z 4..5 with a swinging door (dynamic)
//   B  x 4.1..7   hall, green, staircase   B' landing, yellow, stairwell opening x 4.1..5.5 z 0.1..4.5
//      rising +z from z 0.5 to 4.5
//   wall x 6.97..7.03 (0.06, thin), doorway z 1..2   upper wall x 6.92..7.08 (0.16), doorway z 4..5
//   C  x 7..10    blue walls, red carpet   E  bedroom, purple, moving lamp (sphere light)
//      sealed closet x 8.5..10, z 4..6 behind 0.04 walls: should stay black (any light there = leak)
// Only A sees the sun/sky; B, C and E (when the lamp is off) are lit purely by bounced light.
import { sdBox, sdSphere, SDF_LIB, LIGHTS_GLSL, bindLights } from './common.js';

const RUN = 1 / 3, RISE = 0.25, NSTEP = 12;

function doorAngle(time, on) {
  if (!on) return Math.PI / 2;  // static: fully open
  const c = 0.5 - 0.5 * Math.cos(time * 0.0006);
  return (Math.PI / 2) * c * c * (3 - 2 * c);
}
function lampPos(time) {
  const t = time * 0.0005;
  return [8.5 + 0.9 * Math.cos(t), 4.6 + 0.3 * Math.sin(t * 1.3), 3.2 + 1.5 * Math.sin(t)];
}

function stairs(x, y, z) {
  const bb = sdBox(x - 4.75, y - 1.5, z - 2.5, 0.6, 1.5, 2.0);
  if (bb > 0.3) return bb;
  let d = 1e9;
  for (let i = 0; i < NSTEP; i++) {
    const h = (i + 1) * RISE * 0.5;
    d = Math.min(d, sdBox(x - 4.75, y - h, z - (0.5 + (i + 0.5) * RUN), 0.6, h, RUN * 0.5));
  }
  return d;
}

function staticSdf(x, y, z) {
  // outer shell with two south windows
  let d = Math.max(sdBox(x - 5, y - 3, z - 3, 5.25, 3.25, 3.25), -sdBox(x - 5, y - 3, z - 3, 5, 3, 3));
  d = Math.max(d, -sdBox(x - 2, y - 1.65, z + 0.1, 1.2, 0.95, 0.4));
  d = Math.max(d, -sdBox(x - 2, y - 4.4, z + 0.1, 1.2, 0.8, 0.4));
  // floor slab with the double-height void over A and the stairwell
  let s = sdBox(x - 5, y - 3, z - 3, 5, 0.1, 3);
  s = Math.max(s, -sdBox(x - 1.95, y - 3, z - 1.75, 1.95, 0.5, 1.75));
  s = Math.max(s, -sdBox(x - 4.8, y - 3, z - 2.3, 0.7, 0.5, 2.2));
  d = Math.min(d, s);
  // interior walls (ground: y 0..3, upper: y 3..6), doorways cut out
  let w = Math.max(sdBox(x - 4, y - 1.5, z - 3, 0.1, 1.5, 3), -sdBox(x - 4, y - 1.05, z - 4.5, 0.3, 1.05, 0.5));
  w = Math.min(w, Math.max(sdBox(x - 4, y - 4.5, z - 3, 0.2, 1.5, 3), -sdBox(x - 4, y - 4.15, z - 4.7, 0.4, 1.05, 0.5)));
  w = Math.min(w, Math.max(sdBox(x - 7, y - 1.5, z - 3, 0.03, 1.5, 3), -sdBox(x - 7, y - 1.05, z - 1.5, 0.2, 1.05, 0.5)));
  w = Math.min(w, Math.max(sdBox(x - 7, y - 4.5, z - 3, 0.08, 1.5, 3), -sdBox(x - 7, y - 4.15, z - 4.5, 0.2, 1.05, 0.5)));
  // sealed closet in C (0.04 walls)
  w = Math.min(w, sdBox(x - 8.5, y - 1.5, z - 5, 0.02, 1.5, 1));
  w = Math.min(w, sdBox(x - 9.25, y - 1.5, z - 4, 0.75, 1.5, 0.02));
  d = Math.min(d, w);
  // stairs
  d = Math.min(d, stairs(x, y, z));
  // railings: mezzanine edge (top rail + posts) and stairwell edge
  let r = sdBox(x - 1.95, y - 4.0, z - 3.53, 1.95, 0.03, 0.03);
  const px = ((x % 0.65) + 0.65) % 0.65 - 0.325;
  r = Math.min(r, Math.max(sdBox(px, y - 3.55, z - 3.53, 0.02, 0.45, 0.02), sdBox(x - 1.95, y - 3.55, z - 3.53, 1.9, 0.5, 0.1)));
  r = Math.min(r, sdBox(x - 5.53, y - 4.0, z - 2.3, 0.03, 0.03, 2.2));
  d = Math.min(d, r);
  // furniture: sofa under the overhang, gold sphere in the sun, table in C, bed in E
  d = Math.min(d, sdBox(x - 2.2, y - 0.25, z - 5.4, 0.9, 0.25, 0.4));
  d = Math.min(d, sdBox(x - 2.2, y - 0.6, z - 5.75, 0.9, 0.35, 0.08));
  d = Math.min(d, sdSphere(x - 1.0, y - 0.35, z - 2.5, 0.35));
  d = Math.min(d, sdBox(x - 8.2, y - 0.76, z - 1.5, 0.6, 0.04, 0.4));
  d = Math.min(d, sdBox(x - 8.2, y - 0.38, z - 1.5, 0.08, 0.38, 0.08));
  d = Math.min(d, sdBox(x - 8.9, y - 3.35, z - 1.4, 0.9, 0.25, 1.0));
  return d;
}

const GLSL = SDF_LIB + LIGHTS_GLSL + `
uniform float uDoor; uniform vec3 uLamp; uniform bool uLightOn;
// ids: 0 structure (coloured by room/surface), 1 stairs, 2 railing (metal), 3 sofa, 4 gold sphere,
//      5 white furniture, 6 bed, 7 door, 8 lamp (direct light)
float hStairs(vec3 p){
  float bb=sdBox(p-vec3(4.75,1.5,2.5),vec3(.6,1.5,2.));
  if(bb>.3) return bb;
  float d=1e9;
  for(int i=0;i<12;i++){
    float h=float(i+1)*.125;
    d=min(d,sdBox(p-vec3(4.75,h,.5+(float(i)+.5)/3.),vec3(.6,h,1./6.)));
  }
  return d;
}
vec2 sceneStatic(vec3 p){
  float d=max(sdBox(p-vec3(5,3,3),vec3(5.25,3.25,3.25)),-sdBox(p-vec3(5,3,3),vec3(5,3,3)));
  d=max(d,-sdBox(p-vec3(2,1.65,-.1),vec3(1.2,.95,.4)));
  d=max(d,-sdBox(p-vec3(2,4.4,-.1),vec3(1.2,.8,.4)));
  float s=sdBox(p-vec3(5,3,3),vec3(5,.1,3));
  s=max(s,-sdBox(p-vec3(1.95,3,1.75),vec3(1.95,.5,1.75)));
  s=max(s,-sdBox(p-vec3(4.8,3,2.3),vec3(.7,.5,2.2)));
  d=min(d,s);
  float w=max(sdBox(p-vec3(4,1.5,3),vec3(.1,1.5,3)),-sdBox(p-vec3(4,1.05,4.5),vec3(.3,1.05,.5)));
  w=min(w,max(sdBox(p-vec3(4,4.5,3),vec3(.2,1.5,3)),-sdBox(p-vec3(4,4.15,4.7),vec3(.4,1.05,.5))));
  w=min(w,max(sdBox(p-vec3(7,1.5,3),vec3(.03,1.5,3)),-sdBox(p-vec3(7,1.05,1.5),vec3(.2,1.05,.5))));
  w=min(w,max(sdBox(p-vec3(7,4.5,3),vec3(.08,1.5,3)),-sdBox(p-vec3(7,4.15,4.5),vec3(.2,1.05,.5))));
  w=min(w,sdBox(p-vec3(8.5,1.5,5),vec3(.02,1.5,1)));
  w=min(w,sdBox(p-vec3(9.25,1.5,4),vec3(.75,1.5,.02)));
  vec2 r=vec2(min(d,w),0.);
  r=opU(r,vec2(hStairs(p),1.));
  float rl=sdBox(p-vec3(1.95,4.,3.53),vec3(1.95,.03,.03));
  float px=mod(p.x,.65)-.325;
  rl=min(rl,max(sdBox(vec3(px,p.y-3.55,p.z-3.53),vec3(.02,.45,.02)),sdBox(p-vec3(1.95,3.55,3.53),vec3(1.9,.5,.1))));
  rl=min(rl,sdBox(p-vec3(5.53,4.,2.3),vec3(.03,.03,2.2)));
  r=opU(r,vec2(rl,2.));
  r=opU(r,vec2(min(sdBox(p-vec3(2.2,.25,5.4),vec3(.9,.25,.4)),sdBox(p-vec3(2.2,.6,5.75),vec3(.9,.35,.08))),3.));
  r=opU(r,vec2(sdSphere(p-vec3(1.,.35,2.5),.35),4.));
  r=opU(r,vec2(min(sdBox(p-vec3(8.2,.76,1.5),vec3(.6,.04,.4)),sdBox(p-vec3(8.2,.38,1.5),vec3(.08,.38,.08))),5.));
  r=opU(r,vec2(sdBox(p-vec3(8.9,3.35,1.4),vec3(.9,.25,1.)),6.));
  return r;
}
vec2 sceneDynamic(vec3 p){
  // door hinged at (4, z=5): angle 0 = closed in the doorway, pi/2 = open flat against z=5 in B
  vec3 q=p-vec3(4.,0.,5.);
  vec2 dir=vec2(sin(uDoor),-cos(uDoor));
  vec3 l=vec3(dot(q.xz,dir), q.y, q.x*dir.y-q.z*dir.x);
  vec2 r=vec2(sdBox(l-vec3(.5,1.04,0.),vec3(.48,1.03,.025)),7.);
  if(uLightOn) r=opU(r,vec2(sdSphere(p-uLamp,.12),8.));
  return r;
}
vec3 roomCol(vec3 p){
  bool up=p.y>3.05;
  if(p.x<4.) return vec3(.8,.78,.72);                         // A / mezzanine: warm white
  if(p.x<7.) return up?vec3(.8,.68,.2):vec3(.2,.6,.25);       // B: green below, yellow landing
  if(up) return vec3(.5,.25,.6);                              // E: purple
  if(p.x>8.49 && p.z>3.99) return vec3(.8);                   // closet: white (shows leaks)
  return vec3(.2,.3,.75);                                     // C: blue
}
vec3 floorCol(vec3 p){
  if(p.x<4.) return vec3(.75,.45,.2);                         // orange wood
  if(p.x<7.) return vec3(.5);                                 // grey
  if(p.y<1. && !(p.x>8.49 && p.z>3.99)) return vec3(.7,.1,.1);// red carpet in C
  return vec3(.7,.6,.45);                                     // light wood (E, closet)
}
void material(vec3 p, float id, out vec3 alb, out vec3 em, out float rough, out float metal){
  alb=vec3(.75); em=vec3(0); rough=1.; metal=0.;
  if(id<.5){
    bool isFloor=p.y<.02 || abs(p.y-3.1)<.02;
    bool isCeil=abs(p.y-2.9)<.02 || p.y>5.98;
    if(isFloor){ alb=floorCol(p); rough=.6; }
    else if(isCeil) alb=vec3(.8);
    else alb=roomCol(p);
  }
  else if(id<1.5){ alb=vec3(.55,.32,.15); rough=.5; }
  else if(id<2.5){ alb=vec3(.9); rough=.3; metal=1.; }
  else if(id<3.5){ alb=vec3(.1,.55,.55); }
  else if(id<4.5){ alb=vec3(1.,.78,.34); rough=.3; metal=1.; }
  else if(id<5.5){ alb=vec3(.85); }
  else if(id<6.5){ alb=vec3(.85,.8,.3); }
  else if(id<7.5){ alb=vec3(.6,.35,.15); rough=.7; }
  else { alb=vec3(0); em=vec3(1.,.7,.35)*14.; }
}
bool isDirectLight(float id){ return id>7.5; }
vec3 sky(vec3 d){
  return d.y>0. ? mix(vec3(.6,.75,.95),vec3(.25,.45,.9),d.y)*1.2 : vec3(.35,.3,.25)*.6;
}
`;

export default {
  name: 'House (two-story)',
  bounds: { min: [0, 0, 0], size: [10, 6, 6] },
  // Bake the SDF over the whole shell (0.25 m walls; window cuts reach z = -0.5): outside the baked volume solid
  // stays solid, so with the interior-only bounds the walls' edge would extend outwards and seal the windows
  // (no sun or sky reached the inside along exact paths). Same 1/16 m voxel as the default 160 over 10 m.
  sdfBounds: { min: [-0.5, -0.5, -0.5], size: [11, 7, 7] }, sdfVoxel: 0.0625,
  probes: { s0: 0.125, levels: 5 },
  camera: { target: [2.2, 1.6, 2.2], yaw: 0.6, pitch: 0.15, dist: 3.2, maxDist: 12 },
  // Moving objects with object-space probes (movers.js). The door's local frame is the GLSL's `l` (hinge at
  // (4,0,5)); world-from-local = [[s,0,-c],[0,1,0],[-c,0,-s]] (s,c = sin,cos uDoor; a reflection, its own inverse).
  // Finer spacing than the scene's s0 so both faces of the 5 cm door get a probe layer. The lamp is a direct light.
  movers: [{ name: 'door', mat: 7, s0: 0.0625, bounds: { min: [0.02, 0.01, -0.025], size: [0.96, 2.06, 0.05] },
    sdf: (x, y, z) => sdBox(x - 0.5, y - 1.04, z, 0.48, 1.03, 0.025),
    pose: s => { const a = doorAngle(s.time, s.lightOn), si = Math.sin(a), c = Math.cos(a);
      return { pos: [4, 0, 5], rot: [si, 0, -c, 0, 1, 0, -c, 0, -si], angle: a }; } }],

  sdf: staticSdf,
  glsl: GLSL,

  bind(gl, prog, state) {
    const lp = lampPos(state.time);
    gl.uniform1f(gl.getUniformLocation(prog, 'uDoor'), this.movers[0].pose(state).angle);
    gl.uniform3fv(gl.getUniformLocation(prog, 'uLamp'), lp);
    gl.uniform1i(gl.getUniformLocation(prog, 'uLightOn'), state.lightOn ? 1 : 0);
    const sunDir = [-0.35, 0.6, -0.72], l = Math.hypot(...sunDir);
    bindLights(gl, prog, {
      sunDir: sunDir.map(v => v / l),
      sunCol: [9, 8.2, 6.8],
      spheres: state.lightOn ? [{ pos: lp, r: 0.12, col: [14, 9.8, 4.9] }] : [],
    });
  },
};
