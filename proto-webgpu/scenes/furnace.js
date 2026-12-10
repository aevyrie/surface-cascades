// WGSL port of proto/scenes/furnace.js (JS sdf() copied verbatim).
// White furnace: every surface has albedo 0.5 and emission 1, so the converged radiance is uniformly 2.0 and
// irrAt should return 2π everywhere. Any visible variation is error. See the original for details.
import { sdBox, sdSphere, WGSL_LIB } from './common.js';

function movers(time) {
  const t = time * 0.0007;
  return {
    sph: [0.9 * Math.cos(t), 2.4 + 0.2 * Math.sin(1.7 * t), 0.9 * Math.sin(t)],
    box: [0.05, 1.1 - 0.85 * Math.cos(0.8 * t), -0.4],
  };
}

export default {
  name: 'White furnace',
  bounds: { min: [-1.5625, -0.0625, -1.5625], size: [3.125, 3.125, 3.125] },
  probes: { s0: 0.0625, levels: 5 },
  camera: { target: [0, 1.2, 0], yaw: 0.6, pitch: 0.15, dist: 1.3, maxDist: 1.6 },

  sdf(x, y, z) {
    let d = -sdBox(x, y - 1.5, z, 1.5, 1.5, 1.5);
    d = Math.min(d, sdSphere(x - 0.6, y - 0.6, z - 0.5, 0.6));
    d = Math.min(d, sdBox(x + 0.7, y - 0.5, z + 0.6, 0.4, 0.5, 0.4));
    d = Math.min(d, sdBox(x + 0.9, y - 0.9, z - 0.6, 0.6, 0.9, 0.025));
    d = Math.min(d, sdBox(x - 1.0, y - 1.2, z + 1.25, 0.5, 1.2, 0.08));
    d = Math.min(d, sdBox(x - 1.0, y - 1.2, z + 1.05, 0.5, 1.2, 0.08));
    d = Math.min(d, sdSphere(x + 0.8, y - 1.55, z - 1.0, 0.3));
    return d;
  },

  wgsl: WGSL_LIB + /* wgsl */`
fn uSph() -> vec3f { return F.sc[0].xyz; }
fn uBox() -> vec3f { return F.sc[1].xyz; }
fn uMove() -> bool { return F.sc[0].w > .5; }
// ids: 0 diffuse furnace material, 1 rough-metal furnace material
fn sceneStatic(p: vec3f) -> vec2f {
  var r = vec2f(-sdBox(p - vec3f(0., 1.5, 0.), vec3f(1.5)), 0.);
  r = opU(r, vec2f(sdSphere(p - vec3f(.6, .6, .5), .6), 0.));
  r = opU(r, vec2f(sdBox(p - vec3f(-.7, .5, -.6), vec3f(.4, .5, .4)), 0.));
  r = opU(r, vec2f(sdBox(p - vec3f(-.9, .9, .6), vec3f(.6, .9, .025)), 0.));
  r = opU(r, vec2f(sdBox(p - vec3f(1., 1.2, -1.25), vec3f(.5, 1.2, .08)), 0.));
  r = opU(r, vec2f(sdBox(p - vec3f(1., 1.2, -1.05), vec3f(.5, 1.2, .08)), 0.));
  r = opU(r, vec2f(sdSphere(p - vec3f(-.8, 1.55, 1.), .3), 1.));
  return r;
}
fn sceneDynamic(p: vec3f) -> vec2f {
  if (!uMove()) { return vec2f(1e9, -1.); }
  return opU(vec2f(sdSphere(p - uSph(), .25), 0.), vec2f(sdBox(p - uBox(), vec3f(.25)), 0.));
}
fn material(p: vec3f, id: f32) -> Mat {
  var m = Mat(vec3f(.5), vec3f(1.), 1., 0.);
  if (id > .5) { m.rough = .35; m.metal = 1.; }
  return m;
}
fn isDirectLight(id: f32) -> bool { return false; }
fn sky(d: vec3f) -> vec3f { return vec3f(0.); }
`,

  uniforms(state) {
    const m = movers(state.time);
    return { sc: [...m.sph, state.lightOn ? 1 : 0, ...m.box, 0], lights: {} };
  },
};
