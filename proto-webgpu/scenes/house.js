// WGSL port of proto/scenes/house.js (JS sdf() copied verbatim).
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
import { sdBox, sdSphere, WGSL_LIB } from './common.js';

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

const WGSL = WGSL_LIB + /* wgsl */`
fn uDoor() -> f32 { return F.sc[0].x; }
fn uLamp() -> vec3f { return F.sc[1].xyz; }
fn uLightOn() -> bool { return F.sc[1].w > .5; }
// ids: 0 structure (coloured by room/surface), 1 stairs, 2 railing (metal), 3 sofa, 4 gold sphere,
//      5 white furniture, 6 bed, 7 door, 8 lamp (direct light)
fn hStairs(p: vec3f) -> f32 {
  let bb = sdBox(p - vec3f(4.75, 1.5, 2.5), vec3f(.6, 1.5, 2.));
  if (bb > .3) { return bb; }
  var d = 1e9;
  for (var i = 0; i < 12; i++) {
    let h = f32(i + 1) * .125;
    d = min(d, sdBox(p - vec3f(4.75, h, .5 + (f32(i) + .5) / 3.), vec3f(.6, h, 1. / 6.)));
  }
  return d;
}
fn sceneStatic(p: vec3f) -> vec2f {
  var d = max(sdBox(p - vec3f(5., 3., 3.), vec3f(5.25, 3.25, 3.25)), -sdBox(p - vec3f(5., 3., 3.), vec3f(5., 3., 3.)));
  d = max(d, -sdBox(p - vec3f(2., 1.65, -.1), vec3f(1.2, .95, .4)));
  d = max(d, -sdBox(p - vec3f(2., 4.4, -.1), vec3f(1.2, .8, .4)));
  var s = sdBox(p - vec3f(5., 3., 3.), vec3f(5., .1, 3.));
  s = max(s, -sdBox(p - vec3f(1.95, 3., 1.75), vec3f(1.95, .5, 1.75)));
  s = max(s, -sdBox(p - vec3f(4.8, 3., 2.3), vec3f(.7, .5, 2.2)));
  d = min(d, s);
  var w = max(sdBox(p - vec3f(4., 1.5, 3.), vec3f(.1, 1.5, 3.)), -sdBox(p - vec3f(4., 1.05, 4.5), vec3f(.3, 1.05, .5)));
  w = min(w, max(sdBox(p - vec3f(4., 4.5, 3.), vec3f(.2, 1.5, 3.)), -sdBox(p - vec3f(4., 4.15, 4.7), vec3f(.4, 1.05, .5))));
  w = min(w, max(sdBox(p - vec3f(7., 1.5, 3.), vec3f(.03, 1.5, 3.)), -sdBox(p - vec3f(7., 1.05, 1.5), vec3f(.2, 1.05, .5))));
  w = min(w, max(sdBox(p - vec3f(7., 4.5, 3.), vec3f(.08, 1.5, 3.)), -sdBox(p - vec3f(7., 4.15, 4.5), vec3f(.2, 1.05, .5))));
  w = min(w, sdBox(p - vec3f(8.5, 1.5, 5.), vec3f(.02, 1.5, 1.)));
  w = min(w, sdBox(p - vec3f(9.25, 1.5, 4.), vec3f(.75, 1.5, .02)));
  var r = vec2f(min(d, w), 0.);
  r = opU(r, vec2f(hStairs(p), 1.));
  var rl = sdBox(p - vec3f(1.95, 4., 3.53), vec3f(1.95, .03, .03));
  let px = gmod(p.x, .65) - .325;
  rl = min(rl, max(sdBox(vec3f(px, p.y - 3.55, p.z - 3.53), vec3f(.02, .45, .02)), sdBox(p - vec3f(1.95, 3.55, 3.53), vec3f(1.9, .5, .1))));
  rl = min(rl, sdBox(p - vec3f(5.53, 4., 2.3), vec3f(.03, .03, 2.2)));
  r = opU(r, vec2f(rl, 2.));
  r = opU(r, vec2f(min(sdBox(p - vec3f(2.2, .25, 5.4), vec3f(.9, .25, .4)), sdBox(p - vec3f(2.2, .6, 5.75), vec3f(.9, .35, .08))), 3.));
  r = opU(r, vec2f(sdSphere(p - vec3f(1., .35, 2.5), .35), 4.));
  r = opU(r, vec2f(min(sdBox(p - vec3f(8.2, .76, 1.5), vec3f(.6, .04, .4)), sdBox(p - vec3f(8.2, .38, 1.5), vec3f(.08, .38, .08))), 5.));
  r = opU(r, vec2f(sdBox(p - vec3f(8.9, 3.35, 1.4), vec3f(.9, .25, 1.)), 6.));
  return r;
}
fn sceneDynamic(p: vec3f) -> vec2f {
  // door hinged at (4, z=5): angle 0 = closed in the doorway, pi/2 = open flat against z=5 in B
  let q = p - vec3f(4., 0., 5.);
  let dir = vec2f(sin(uDoor()), -cos(uDoor()));
  let l = vec3f(dot(q.xz, dir), q.y, q.x * dir.y - q.z * dir.x);
  var r = vec2f(sdBox(l - vec3f(.5, 1.04, 0.), vec3f(.48, 1.03, .025)), 7.);
  if (uLightOn()) { r = opU(r, vec2f(sdSphere(p - uLamp(), .12), 8.)); }
  return r;
}
fn roomCol(p: vec3f) -> vec3f {
  let up = p.y > 3.05;
  if (p.x < 4.) { return vec3f(.8, .78, .72); }                         // A / mezzanine: warm white
  if (p.x < 7.) { return select(vec3f(.2, .6, .25), vec3f(.8, .68, .2), up); } // B: green below, yellow landing
  if (up) { return vec3f(.5, .25, .6); }                                // E: purple
  if (p.x > 8.49 && p.z > 3.99) { return vec3f(.8); }                   // closet: white (shows leaks)
  return vec3f(.2, .3, .75);                                            // C: blue
}
fn floorCol(p: vec3f) -> vec3f {
  if (p.x < 4.) { return vec3f(.75, .45, .2); }                         // orange wood
  if (p.x < 7.) { return vec3f(.5); }                                   // grey
  if (p.y < 1. && !(p.x > 8.49 && p.z > 3.99)) { return vec3f(.7, .1, .1); } // red carpet in C
  return vec3f(.7, .6, .45);                                            // light wood (E, closet)
}
fn material(p: vec3f, id: f32) -> Mat {
  var m = Mat(vec3f(.75), vec3f(0.), 1., 0.);
  if (id < .5) {
    let isFloor = p.y < .02 || abs(p.y - 3.1) < .02;
    let isCeil = abs(p.y - 2.9) < .02 || p.y > 5.98;
    if (isFloor) { m.alb = floorCol(p); m.rough = .6; }
    else if (isCeil) { m.alb = vec3f(.8); }
    else { m.alb = roomCol(p); }
  }
  else if (id < 1.5) { m.alb = vec3f(.55, .32, .15); m.rough = .5; }
  else if (id < 2.5) { m.alb = vec3f(.9); m.rough = .3; m.metal = 1.; }
  else if (id < 3.5) { m.alb = vec3f(.1, .55, .55); }
  else if (id < 4.5) { m.alb = vec3f(1., .78, .34); m.rough = .3; m.metal = 1.; }
  else if (id < 5.5) { m.alb = vec3f(.85); }
  else if (id < 6.5) { m.alb = vec3f(.85, .8, .3); }
  else if (id < 7.5) { m.alb = vec3f(.6, .35, .15); m.rough = .7; }
  else { m.alb = vec3f(0.); m.em = vec3f(1., .7, .35) * 14.; }
  return m;
}
fn isDirectLight(id: f32) -> bool { return id > 7.5; }
fn sky(d: vec3f) -> vec3f {
  if (d.y > 0.) { return mix(vec3f(.6, .75, .95), vec3f(.25, .45, .9), d.y) * 1.2; }
  return vec3f(.35, .3, .25) * .6;
}
`;

export default {
  name: 'House (two-story)',
  bounds: { min: [0, 0, 0], size: [10, 6, 6] },
  // Bake the SDF over the whole shell (0.25 m walls; window cuts reach z = -0.5): outside the baked volume solid
  // stays solid, so with the interior-only bounds the walls' edge would seal the windows. Same 1/16 m voxel.
  sdfBounds: { min: [-0.5, -0.5, -0.5], size: [11, 7, 7] }, sdfVoxel: 0.0625,
  probes: { s0: 0.125, levels: 5 },
  camera: { target: [2.2, 1.6, 2.2], yaw: 0.6, pitch: 0.15, dist: 3.2, maxDist: 12 },
  // Moving objects with object-space probes (movers.js). The door's local frame is the shader's `l` (hinge at
  // (4,0,5)); world-from-local = [[s,0,-c],[0,1,0],[-c,0,-s]] (s,c = sin,cos uDoor; a reflection, its own inverse).
  // Finer spacing than the scene's s0 so both faces of the 5 cm door get a probe layer. The lamp is a direct light.
  movers: [{ name: 'door', mat: 7, s0: 0.0625, bounds: { min: [0.02, 0.01, -0.025], size: [0.96, 2.06, 0.05] },
    sdf: (x, y, z) => sdBox(x - 0.5, y - 1.04, z, 0.48, 1.03, 0.025),
    pose: s => { const a = doorAngle(s.time, s.lightOn), si = Math.sin(a), c = Math.cos(a);
      return { pos: [4, 0, 5], rot: [si, 0, -c, 0, 1, 0, -c, 0, -si], angle: a }; } }],

  sdf: staticSdf,
  wgsl: WGSL,

  uniforms(state) {
    const lp = lampPos(state.time);
    const sunDir = [-0.35, 0.6, -0.72], l = Math.hypot(...sunDir);
    return {
      sc: [this.movers[0].pose(state).angle, 0, 0, 0, ...lp, state.lightOn ? 1 : 0],
      lights: {
        sunDir: sunDir.map(v => v / l),
        sunCol: [9, 8.2, 6.8],
        spheres: state.lightOn ? [{ pos: lp, r: 0.12, col: [14, 9.8, 4.9] }] : [],
      },
    };
  },
};
