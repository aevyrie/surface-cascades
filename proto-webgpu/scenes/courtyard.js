// WGSL port of proto/scenes/courtyard.js (JS sdf() copied verbatim).
// Courtyard: mixed outdoor/indoor scene. Open paved square under sun + sky (direct light dominates), a
// two-storey north wing with a deep ground-floor arcade (columns, doors into a dark room behind) and a
// single-storey west wing with big doorways and a roof skylight. Outside, GI is a small correction; in the
// arcade, the rooms behind it, and the west wing it is most of the light (terracotta floors bleed orange).
// Moving (state.lightOn): a red ball circling the fountain (red bounce onto the paving/arcade), a yellow
// cart sliding along inside the arcade, and two small sphere lights (direct, isDirectLight) patrolling the
// dark rooms. Rough gold sphere on the fountain and the polished marble columns are the glossy tests.
//
// Layout (m): square x,z in [-5,10]; north wing z in [-10,-4] (arcade z in [-6.2,-4], room z < -6.5, upper
// floor y 3.3..6); west wing x in [-10,-5], z in [-4,10], y 0..4.
import { sdBox, sdSphere, WGSL_LIB } from './common.js';

const mod = (a, b) => a - b * Math.floor(a / b);
const SUN = (() => { const v = [0.35, 0.65, 0.67], l = Math.hypot(...v); return v.map(c => c / l); })();

function movers(time) {
  const t = time * 0.0004;
  return {
    ball: [2 + 4.5 * Math.cos(t), 0.7, 2 + 4.5 * Math.sin(t)],
    cart: [7 * Math.sin(0.7 * t), 0.5, -5.2],
    l1: [-7.5, 2.6, 4 + 4 * Math.sin(0.6 * t)],
    l2: [6 * Math.sin(0.5 * t), 2.3, -8.1],
  };
}

function north(x, y, z) {
  let d = sdBox(x, y - 3.15, z + 7, 10, 3.15, 3);
  d = Math.max(d, -sdBox(x, y - 1.45, z + 8.1, 9.7, 1.55, 1.6));                                    // ground room
  d = Math.max(d, -sdBox(x, y - 4.65, z + 7, 9.7, 1.35, 2.7));                                    // upper room
  d = Math.max(d, -sdBox(x, y - 1.45, z + 4.85, 9.7, 1.55, 1.35));                                  // arcade
  d = Math.max(d, -Math.max(sdBox(mod(x + 2.5, 5) - 2.5, y - 1.05, z + 6.35, 0.6, 1.15, 0.3), Math.abs(x) - 7.5)); // doors
  d = Math.max(d, -Math.max(sdBox(mod(x + 1, 2) - 1, y - 4.6, z + 4.15, 0.5, 0.7, 0.3), Math.abs(x) - 9)); // windows
  return d;
}
function west(x, y, z) {
  let d = sdBox(x + 7.5, y - 2, z - 3, 2.5, 2, 7);
  d = Math.max(d, -sdBox(x + 7.5, y - 1.8, z - 3, 2.2, 1.9, 6.7));
  d = Math.max(d, -Math.max(sdBox(x + 5.15, y - 1.2, mod(z + 2, 4) - 2, 0.3, 1.3, 1.0), Math.abs(z - 4) - 5)); // doorways
  d = Math.max(d, -sdBox(x + 7.5, y - 3.85, z - 6, 1, 0.3, 1));                                    // skylight
  return d;
}

export default {
  name: 'Courtyard (mixed indoor/outdoor)',
  bounds: { min: [-10, -0.125, -10], size: [20, 7, 20] },
  probes: { s0: 0.125, levels: 5 },
  camera: { target: [-1, 1.5, -2], yaw: 0.75, pitch: 0.35, dist: 17, maxDist: 30 },
  // Moving objects with object-space probes (movers.js). pose() also drives the shader uniforms in uniforms().
  // (The two patrolling sphere lights are direct-light emitters: no probes.)
  movers: [
    { name: 'red ball', mat: 5, bounds: { min: [-0.7, -0.7, -0.7], size: [1.4, 1.4, 1.4] },
      sdf: (x, y, z) => sdSphere(x, y, z, 0.7), pose: s => ({ on: !!s.lightOn, pos: movers(s.time).ball }) },
    { name: 'yellow cart', mat: 6, bounds: { min: [-0.6, -0.5, -0.6], size: [1.2, 1.0, 1.2] },
      sdf: (x, y, z) => sdBox(x, y, z, 0.6, 0.5, 0.6), pose: s => ({ on: !!s.lightOn, pos: movers(s.time).cart }) },
  ],

  sdf(x, y, z) {
    let d = y;                                                                                       // ground
    d = Math.min(d, north(x, y, z));
    d = Math.min(d, Math.max(sdBox(mod(x + 1, 2) - 1, y - 1.5, z + 4.3, 0.2, 1.5, 0.2), Math.abs(x) - 9)); // columns
    d = Math.min(d, west(x, y, z));
    d = Math.min(d, sdBox(x - 2, y - 0.35, z - 2, 1.2, 0.35, 1.2));                                 // fountain plinth
    d = Math.min(d, sdSphere(x - 2, y - 1.3, z - 2, 0.6));                                           // gold sphere
    return d;
  },

  wgsl: WGSL_LIB + /* wgsl */`
fn uBall() -> vec3f { return F.sc[0].xyz; }
fn uCart() -> vec3f { return F.sc[1].xyz; }
fn uMove() -> bool { return F.sc[0].w > .5; }
// ids: 0 ground, 1 wings, 2 plinth, 3 gold, 4 columns, 5 red ball, 6 yellow cart, 7/8 sphere lights
fn north(p: vec3f) -> f32 {
  var d = sdBox(p - vec3f(0., 3.15, -7.), vec3f(10., 3.15, 3.));
  d = max(d, -sdBox(p - vec3f(0., 1.45, -8.1), vec3f(9.7, 1.55, 1.6)));
  d = max(d, -sdBox(p - vec3f(0., 4.65, -7.), vec3f(9.7, 1.35, 2.7)));
  d = max(d, -sdBox(p - vec3f(0., 1.45, -4.85), vec3f(9.7, 1.55, 1.35)));
  d = max(d, -max(sdBox(vec3f(gmod(p.x + 2.5, 5.) - 2.5, p.y - 1.05, p.z + 6.35), vec3f(.6, 1.15, .3)), abs(p.x) - 7.5));
  d = max(d, -max(sdBox(vec3f(gmod(p.x + 1., 2.) - 1., p.y - 4.6, p.z + 4.15), vec3f(.5, .7, .3)), abs(p.x) - 9.));
  return d;
}
fn west(p: vec3f) -> f32 {
  var d = sdBox(p - vec3f(-7.5, 2., 3.), vec3f(2.5, 2., 7.));
  d = max(d, -sdBox(p - vec3f(-7.5, 1.8, 3.), vec3f(2.2, 1.9, 6.7)));
  d = max(d, -max(sdBox(vec3f(p.x + 5.15, p.y - 1.2, gmod(p.z + 2., 4.) - 2.), vec3f(.3, 1.3, 1.)), abs(p.z - 4.) - 5.));
  d = max(d, -sdBox(p - vec3f(-7.5, 3.85, 6.), vec3f(1., .3, 1.)));
  return d;
}
fn sceneStatic(p: vec3f) -> vec2f {
  var r = vec2f(p.y, 0.);
  r = opU(r, vec2f(min(north(p), west(p)), 1.));
  r = opU(r, vec2f(max(sdBox(vec3f(gmod(p.x + 1., 2.) - 1., p.y - 1.5, p.z + 4.3), vec3f(.2, 1.5, .2)), abs(p.x) - 9.), 4.));
  r = opU(r, vec2f(sdBox(p - vec3f(2., .35, 2.), vec3f(1.2, .35, 1.2)), 2.));
  r = opU(r, vec2f(sdSphere(p - vec3f(2., 1.3, 2.), .6), 3.));
  return r;
}
fn sceneDynamic(p: vec3f) -> vec2f {
  if (!uMove()) { return vec2f(1e9, -1.); }
  var r = vec2f(sdSphere(p - uBall(), .7), 5.);
  r = opU(r, vec2f(sdBox(p - uCart(), vec3f(.6, .5, .6)), 6.));
  for (var i = 0; i < MAX_LIGHTS; i++) {
    if (i >= numLights()) { break; }
    r = opU(r, vec2f(sdSphere(p - F.lightPosR[i].xyz, F.lightPosR[i].w), 7. + f32(i)));
  }
  return r;
}
fn material(p: vec3f, id: f32) -> Mat {
  var m = Mat(vec3f(.6, .58, .55), vec3f(0.), 1., 0.);
  if (id < .5) { if (p.z < -4. || p.x < -5.) { m.alb = vec3f(.65, .28, .15); } }   // terracotta indoors / in the arcade
  else if (id < 1.5) { m.alb = vec3f(.82, .74, .6); }                                // sandstone
  else if (id < 2.5) { m.alb = vec3f(.85); }
  else if (id < 3.5) { m.alb = vec3f(1., .78, .34); m.rough = .3; m.metal = 1.; }
  else if (id < 4.5) { m.alb = vec3f(.88, .87, .85); m.rough = .15; }                // polished marble (dielectric gloss)
  else if (id < 5.5) { m.alb = vec3f(.8, .06, .04); }
  else if (id < 6.5) { m.alb = vec3f(.9, .72, .08); }
  else { m.alb = vec3f(0.); let i = i32(id - 6.5); m.em = F.lightCol[i].xyz; }
  return m;
}
fn isDirectLight(id: f32) -> bool { return id > 6.5; }
fn sky(d: vec3f) -> vec3f {
  if (d.y < 0.) { return vec3f(.3, .28, .25); }
  return mix(vec3f(.8, .88, 1.) * 1.3, vec3f(.3, .5, 1.), sqrt(d.y));
}
`,

  uniforms(state) {
    const m = movers(state.time);
    return {
      sc: [...this.movers[0].pose(state).pos, state.lightOn ? 1 : 0, ...this.movers[1].pose(state).pos, 0],
      lights: {
        sunDir: SUN, sunCol: [6, 5.6, 5],
        spheres: state.lightOn ? [
          { pos: m.l1, r: 0.15, col: [40, 24, 10] },
          { pos: m.l2, r: 0.15, col: [10, 18, 40] },
        ] : [],
      },
    };
  },
};
