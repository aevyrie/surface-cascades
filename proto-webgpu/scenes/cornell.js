// WGSL port of proto/scenes/cornell.js (JS sdf() copied verbatim).
// Cornell box: red/green side walls, white floor/back/ceiling, ceiling area light (emissive geometry),
// a short and a tall rotated block, a rough gold sphere on the short block, and a blue sphere orbiting under the light.
import { sdBox, sdSphere, WGSL_LIB } from './common.js';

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
  // Moving objects with object-space probes (movers.js). pose() also drives the shader uniforms in uniforms().
  movers: [{ name: 'blue sphere', mat: 4, bounds: { min: [-0.18, -0.18, -0.18], size: [0.36, 0.36, 0.36] },
    sdf: (x, y, z) => sdSphere(x, y, z, 0.18), pose: s => ({ on: !!s.lightOn, pos: orbPos(s.time) }) }],

  sdf(x, y, z) {
    let d = Math.max(sdBox(x, y - 1, z, 1.2, 1.2, 1.2), -sdBox(x, y - 1, z - 0.5, 1, 1, 1.5));
    d = Math.min(d, sdBox(x, y - 2, z, 0.25, 0.01, 0.2));
    let qx = x - 0.35, qz = z - 0.35;
    d = Math.min(d, sdBox(C * qx + S * qz, y - 0.3, -S * qx + C * qz, 0.3, 0.3, 0.3));
    qx = x + 0.35; qz = z + 0.35;
    d = Math.min(d, sdBox(C * qx - S * qz, y - 0.6, S * qx + C * qz, 0.3, 0.6, 0.3));
    d = Math.min(d, sdSphere(x - 0.35, y - 0.82, z - 0.35, 0.22));
    return d;
  },

  wgsl: WGSL_LIB + /* wgsl */`
fn uOrb() -> vec3f { return F.sc[0].xyz; }
fn uOrbOn() -> bool { return F.sc[0].w > .5; }
// ids: 0 walls, 1 blocks, 2 rough gold, 3 ceiling light, 4 blue orbiting sphere
fn sceneStatic(p: vec3f) -> vec2f {
  var r = vec2f(max(sdBox(p - vec3f(0., 1., 0.), vec3f(1.2)), -sdBox(p - vec3f(0., 1., .5), vec3f(1., 1., 1.5))), 0.);
  r = opU(r, vec2f(sdBox(p - vec3f(0., 2., 0.), vec3f(.25, .01, .2)), 3.));
  var q = p - vec3f(.35, 0., .35);
  r = opU(r, vec2f(sdBox(vec3f(.955336489 * q.x + .295520207 * q.z, p.y - .3, -.295520207 * q.x + .955336489 * q.z), vec3f(.3)), 1.));
  q = p - vec3f(-.35, 0., -.35);
  r = opU(r, vec2f(sdBox(vec3f(.955336489 * q.x - .295520207 * q.z, p.y - .6, .295520207 * q.x + .955336489 * q.z), vec3f(.3, .6, .3)), 1.));
  r = opU(r, vec2f(sdSphere(p - vec3f(.35, .82, .35), .22), 2.));
  return r;
}
fn sceneDynamic(p: vec3f) -> vec2f {
  if (uOrbOn()) { return vec2f(sdSphere(p - uOrb(), .18), 4.); }
  return vec2f(1e9, -1.);
}
fn material(p: vec3f, id: f32) -> Mat {
  var m = Mat(vec3f(.725, .71, .68), vec3f(0.), 1., 0.);
  if (id < .5) {
    if (p.x < -.99) { m.alb = vec3f(.63, .065, .05); }
    else if (p.x > .99) { m.alb = vec3f(.14, .45, .091); }
  } else if (id < 2.5 && id > 1.5) { m.alb = vec3f(1., .78, .34); m.rough = .3; m.metal = 1.; }
  else if (id < 3.5 && id > 2.5) { m.alb = vec3f(.78); m.em = vec3f(1., .85, .6) * 16.; }
  else if (id > 3.5) { m.alb = vec3f(.05, .2, .85); }
  return m;
}
fn isDirectLight(id: f32) -> bool { return false; }
fn sky(d: vec3f) -> vec3f { return vec3f(0.); }
`,

  uniforms(state) {
    const orb = this.movers[0].pose(state);
    return { sc: [...orb.pos, orb.on ? 1 : 0], lights: {} };
  },
};
