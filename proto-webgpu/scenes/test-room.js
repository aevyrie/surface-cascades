// WGSL port of proto/scenes/test-room.js (JS sdf() copied verbatim).
// The original v1 scene: closed room, ceiling light, moving orange light, blue light behind a thin wall.
import { sdBox, sdSphere, WGSL_LIB } from './common.js';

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

  wgsl: WGSL_LIB + /* wgsl */`
fn uLight() -> vec3f { return F.sc[0].xyz; }
fn uLightOn() -> bool { return F.sc[0].w > .5; }
// ids: 0 room, 1 white objects, 2 thin wall, 3 blue emitter, 4 moving light, 5 rough gold sphere
fn sceneStatic(p: vec3f) -> vec2f {
  var r = vec2f(-sdBox(p - vec3f(0., 1.5, 0.), vec3f(2., 1.5, 2.)), 0.);
  r = opU(r, vec2f(sdBox(p - vec3f(-.8, .9, -.6), vec3f(.4, .9, .4)), 1.));
  r = opU(r, vec2f(sdBox(p - vec3f(.8, .4, .5), vec3f(.45, .4, .45)), 1.));
  r = opU(r, vec2f(sdSphere(p - vec3f(.8, 1.15, .5), .35), 5.));
  r = opU(r, vec2f(sdBox(p - vec3f(1.1, .9, -1.2), vec3f(.03, .9, .6)), 2.));
  r = opU(r, vec2f(sdSphere(p - vec3f(1.55, .5, -1.2), .18), 3.));
  return r;
}
fn sceneDynamic(p: vec3f) -> vec2f {
  if (uLightOn()) { return vec2f(sdSphere(p - uLight(), .15), 4.); }
  return vec2f(1e9, -1.);
}
fn material(p: vec3f, id: f32) -> Mat {
  var m = Mat(vec3f(.75), vec3f(0.), 1., 0.);
  if (id < .5) {
    if (p.x < -1.97) { m.alb = vec3f(.75, .15, .12); }
    else if (p.x > 1.97) { m.alb = vec3f(.15, .6, .15); }
    if (p.y > 2.97 && abs(p.x) < .5 && abs(p.z) < .5) { m.em = vec3f(1., .95, .85) * 5.; }
  } else if (id > 2.5 && id < 3.5) { m.alb = vec3f(0.); m.em = vec3f(.2, .5, 1.) * 8.; }
  else if (id > 3.5 && id < 4.5) { m.alb = vec3f(0.); m.em = vec3f(1., .55, .2) * 12.; }
  else if (id > 4.5) { m.alb = vec3f(1., .78, .34); m.rough = .35; m.metal = 1.; }
  return m;
}
fn isDirectLight(id: f32) -> bool { return id > 3.5 && id < 4.5; }
fn sky(d: vec3f) -> vec3f { return vec3f(0.); }
`,

  uniforms(state) {
    const lp = this.movers[0].pose(state).pos;
    return { sc: [...lp, state.lightOn ? 1 : 0], lights: { spheres: state.lightOn ? [{ pos: lp, r: 0.15, col: [12, 6.6, 2.4] }] : [] } };
  },
};
