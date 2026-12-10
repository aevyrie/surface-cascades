// WGSL port of proto/scenes/foliage.js (JS sdf() copied verbatim).
// Foliage stress test: a garden clearing full of thin, small geometry.
//  - two trees: capsule trunks/branches/twigs + canopies made of thousands of thin leaf plates
//    (domain-repeated, ~1.6 cm thick, thinner than the probe offset) bounded by sphere clusters
//  - two porous hedges (leaf plates around a thin solid core)
//  - a pergola: posts, beams, 3 cm roof slats, a 2.4 cm side lattice and a vine layer on top
//  - a red bench, a stone patio + stepping stones, a brass ball on a stone pedestal (glossy metal)
//  - sun through the canopy + blue sky light
// Animated when state.lightOn: a low leafy branch sways (dynamic occluder over the grass/path) and a lantern
// (sphere light) swings on a thin rope under the pergola.
// Questions: how do probe counts scale with foliage surface area, and how bad are leaks/holes on thin geometry?
import { sdBox, sdSphere, WGSL_LIB } from './common.js';

// ---------- JS SDF (must match the WGSL below) ----------
function sdCapsule(px, py, pz, ax, ay, az, bx, by, bz, r) {
  const pax = px - ax, pay = py - ay, paz = pz - az, bax = bx - ax, bay = by - ay, baz = bz - az;
  const h = Math.min(Math.max((pax * bax + pay * bay + paz * baz) / (bax * bax + bay * bay + baz * baz), 0), 1);
  return Math.hypot(pax - bax * h, pay - bay * h, paz - baz * h) - r;
}
const CA = Math.cos(0.5), SA = Math.sin(0.5), CB = Math.cos(0.3), SB = Math.sin(0.3);
// Repeated thin leaf plates on a staggered grid of spacing c, each tilted by fixed angles.
function leafGrid(x, y, z, c, hx, hy, hz) {
  const iy = Math.floor(y / c + 0.5);
  const sx = x + 0.5 * c * (((iy % 2) + 2) % 2);
  let qx = sx - c * Math.floor(sx / c + 0.5), qy = y - c * iy, qz = z - c * Math.floor(z / c + 0.5);
  const rx = CA * qx + SA * qy, ry = -SA * qx + CA * qy; qx = rx; qy = ry;
  const ry2 = CB * qy + SB * qz, rz = -SB * qy + CB * qz; qy = ry2; qz = rz;
  return sdBox(qx, qy, qz, hx, hy, hz);
}
function treeA(x, y, z) { // [wood, leaves]
  let w = sdCapsule(x, y, z, -2.2, -0.2, -1.5, -2.2, 2.4, -1.5, 0.15);
  w = Math.min(w, sdCapsule(x, y, z, -2.2, 1.9, -1.5, -1.4, 2.9, -1.1, 0.06));
  w = Math.min(w, sdCapsule(x, y, z, -2.2, 2.1, -1.5, -2.9, 3.0, -2.1, 0.06));
  w = Math.min(w, sdCapsule(x, y, z, -2.2, 2.4, -1.5, -2.0, 3.5, -0.7, 0.05));
  w = Math.min(w, sdCapsule(x, y, z, -1.4, 2.9, -1.1, -1.0, 3.4, -1.4, 0.025));
  w = Math.min(w, sdCapsule(x, y, z, -2.9, 3.0, -2.1, -3.2, 3.6, -1.6, 0.025));
  w = Math.min(w, sdCapsule(x, y, z, -2.0, 3.5, -0.7, -2.4, 4.0, -0.5, 0.02));
  const b = Math.min(sdSphere(x + 1.4, y - 3.2, z + 1.1, 1.05), sdSphere(x + 2.8, y - 3.3, z + 2.0, 1.0),
    sdSphere(x + 2.1, y - 3.8, z + 0.7, 0.9));
  const l = b > 0.2 ? b : Math.max(leafGrid(x, y, z, 0.2, 0.08, 0.008, 0.06), b);
  return [w, l];
}
function treeB(x, y, z) {
  let w = sdCapsule(x, y, z, 2.6, -0.2, -2.4, 2.6, 1.9, -2.4, 0.13);
  w = Math.min(w, sdCapsule(x, y, z, 2.6, 1.5, -2.4, 1.8, 2.4, -1.8, 0.05));
  w = Math.min(w, sdCapsule(x, y, z, 2.6, 1.9, -2.4, 3.2, 2.8, -2.6, 0.05));
  w = Math.min(w, sdCapsule(x, y, z, 2.6, 1.9, -2.4, 2.5, 3.0, -2.0, 0.045));
  const b = Math.min(sdSphere(x - 1.8, y - 2.7, z + 1.8, 0.9), sdSphere(x - 3.1, y - 3.0, z + 2.6, 1.0),
    sdSphere(x - 2.5, y - 3.4, z + 2.1, 0.9));
  const l = b > 0.2 ? b : Math.max(leafGrid(x, y, z, 0.2, 0.08, 0.008, 0.06), b);
  return [w, l];
}
function hedge(x, y, z) {
  const b = Math.min(sdBox(x, y - 0.65, z + 4.3, 4.4, 0.65, 0.35), sdBox(x + 4.3, y - 0.45, z - 0.0, 0.3, 0.45, 3.6));
  const core = Math.min(sdBox(x, y - 0.55, z + 4.3, 4.3, 0.55, 0.12), sdBox(x + 4.3, y - 0.35, z, 0.1, 0.35, 3.5));
  const l = b > 0.2 ? b : Math.max(leafGrid(x, y, z, 0.16, 0.065, 0.007, 0.05), b);
  return Math.min(core, l);
}
function pergola(x, y, z) { // wood frame + lattice + vines -> [wood, vines]
  const ax = Math.abs(x - 1.5) - 1.2, az = Math.abs(z - 1.2) - 1.0;
  let w = sdBox(ax, y - 1.2, az, 0.06, 1.2, 0.06);                                 // posts
  w = Math.min(w, sdBox(x - 1.5, y - 2.42, az, 1.45, 0.08, 0.05));                  // beams
  const sx = x - 0.25 * Math.min(Math.max(Math.floor(x / 0.25 + 0.5), 1), 11);
  w = Math.min(w, sdBox(sx, y - 2.54, z - 1.2, 0.02, 0.04, 1.15));                  // roof slats
  const ly = y - 1.3, lz = z - 1.2;
  const ry = ly - 0.2 * Math.floor(ly / 0.2 + 0.5), rz = lz - 0.2 * Math.floor(lz / 0.2 + 0.5);
  let lat = Math.min(sdBox(x - 2.7, ry, 0, 0.012, 0.012, 1), sdBox(x - 2.7, 0, rz, 0.012, 1, 0.012));
  lat = Math.max(lat, sdBox(x - 2.7, ly, lz, 0.02, 1.0, 1.0));                       // side lattice
  w = Math.min(w, lat);
  const vb = sdBox(x - 1.0, y - 2.68, z - 1.2, 0.75, 0.1, 1.0);
  const v = vb > 0.2 ? vb : Math.max(leafGrid(x, y, z, 0.18, 0.07, 0.007, 0.055), vb);
  return [w, v];
}
function bench(x, y, z) {
  const ax = Math.abs(x - 1.5) - 0.7;
  let d = sdBox(x - 1.5, y - 0.45, z - 1.5, 0.8, 0.03, 0.22);
  d = Math.min(d, sdBox(ax, y - 0.22, z - 1.5, 0.04, 0.22, 0.2));
  d = Math.min(d, sdBox(ax, y - 0.62, z - 1.74, 0.035, 0.2, 0.02));
  d = Math.min(d, sdBox(x - 1.5, y - 0.62, z - 1.74, 0.8, 0.04, 0.015));
  d = Math.min(d, sdBox(x - 1.5, y - 0.78, z - 1.74, 0.8, 0.04, 0.015));
  return d;
}
function stones(x, y, z) {
  let d = sdBox(x - 1.5, y - 0.02, z - 1.2, 1.35, 0.02, 1.15);                       // patio
  const k = Math.min(Math.max(Math.floor((z - 2.75) / 0.5 + 0.5), 0), 3);
  const cx = 1.5 + 0.35 * Math.sin(k * 1.1 + 0.5);
  d = Math.min(d, sdBox(x - cx, y - 0.01, z - 2.75 - 0.5 * k, 0.24, 0.01, 0.15) - 0.02); // stepping stones
  d = Math.min(d, sdBox(x + 0.8, y - 0.35, z - 1.6, 0.1, 0.35, 0.1));               // pedestal
  return d;
}

// ---------- animation ----------
function anim(state) {
  const t = state.time * 0.001, on = !!state.lightOn;
  const sway = on ? 0.35 * Math.sin(t * 1.3) + 0.08 * Math.sin(t * 3.7) : 0;
  const th = 0.45 * Math.sin(t * 1.6);
  const lantern = [1.0 + Math.sin(th), 2.5 - Math.cos(th), 1.2];
  return { on, sway, lantern };
}

export default {
  name: 'Foliage garden',
  bounds: { min: [-5, 0, -5], size: [10, 5, 10] },
  probes: { s0: 0.125, levels: 5 },
  camera: { target: [0, 1.6, -0.8], yaw: 0.55, pitch: 0.3, dist: 9.5, maxDist: 25 },

  sdf(x, y, z) {
    let d = y;
    const a = treeA(x, y, z), b = treeB(x, y, z), p = pergola(x, y, z);
    d = Math.min(d, a[0], a[1], b[0], b[1], hedge(x, y, z), p[0], p[1], bench(x, y, z), stones(x, y, z));
    d = Math.min(d, sdSphere(x + 0.8, y - 0.92, z - 1.6, 0.22));
    return d;
  },

  wgsl: WGSL_LIB + /* wgsl */`
fn uLightOn() -> bool { return F.sc[0].w > .5; }
fn uLantern() -> vec3f { return F.sc[0].xyz; }
fn uSway() -> f32 { return F.sc[1].x; }
// ids: 0 grass, 1 bark, 2 canopy leaves, 3 hedge, 4 pergola wood, 5 red bench, 6 stone, 7 swaying-branch leaves,
//      8 lantern (direct light), 9 brass ball, 10 pergola vines
fn sdCapsule(p: vec3f, a: vec3f, b: vec3f, r: f32) -> f32 { let pa = p - a; let ba = b - a; let h = clamp(dot(pa, ba) / dot(ba, ba), 0., 1.); return length(pa - ba * h) - r; }
const CA = cos(.5); const SA = sin(.5); const CB = cos(.3); const SB = sin(.3);
fn leafGrid(p: vec3f, c: f32, h: vec3f) -> f32 {
  let iy = floor(p.y / c + .5);
  let sx = p.x + .5 * c * gmod(iy, 2.);
  var q = vec3f(sx - c * floor(sx / c + .5), p.y - c * iy, p.z - c * floor(p.z / c + .5));
  q = vec3f(CA * q.x + SA * q.y, -SA * q.x + CA * q.y, q.z);
  q = vec3f(q.x, CB * q.y + SB * q.z, -SB * q.y + CB * q.z);
  return sdBox(q, h);
}
fn treeA(p: vec3f) -> vec2f {
  var w = sdCapsule(p, vec3f(-2.2, -.2, -1.5), vec3f(-2.2, 2.4, -1.5), .15);
  w = min(w, sdCapsule(p, vec3f(-2.2, 1.9, -1.5), vec3f(-1.4, 2.9, -1.1), .06));
  w = min(w, sdCapsule(p, vec3f(-2.2, 2.1, -1.5), vec3f(-2.9, 3.0, -2.1), .06));
  w = min(w, sdCapsule(p, vec3f(-2.2, 2.4, -1.5), vec3f(-2.0, 3.5, -.7), .05));
  w = min(w, sdCapsule(p, vec3f(-1.4, 2.9, -1.1), vec3f(-1.0, 3.4, -1.4), .025));
  w = min(w, sdCapsule(p, vec3f(-2.9, 3.0, -2.1), vec3f(-3.2, 3.6, -1.6), .025));
  w = min(w, sdCapsule(p, vec3f(-2.0, 3.5, -.7), vec3f(-2.4, 4.0, -.5), .02));
  let b = min(min(sdSphere(p - vec3f(-1.4, 3.2, -1.1), 1.05), sdSphere(p - vec3f(-2.8, 3.3, -2.0), 1.0)), sdSphere(p - vec3f(-2.1, 3.8, -.7), .9));
  var l = b; if (b <= .2) { l = max(leafGrid(p, .2, vec3f(.08, .008, .06)), b); }
  return vec2f(w, l);
}
fn treeB(p: vec3f) -> vec2f {
  var w = sdCapsule(p, vec3f(2.6, -.2, -2.4), vec3f(2.6, 1.9, -2.4), .13);
  w = min(w, sdCapsule(p, vec3f(2.6, 1.5, -2.4), vec3f(1.8, 2.4, -1.8), .05));
  w = min(w, sdCapsule(p, vec3f(2.6, 1.9, -2.4), vec3f(3.2, 2.8, -2.6), .05));
  w = min(w, sdCapsule(p, vec3f(2.6, 1.9, -2.4), vec3f(2.5, 3.0, -2.0), .045));
  let b = min(min(sdSphere(p - vec3f(1.8, 2.7, -1.8), .9), sdSphere(p - vec3f(3.1, 3.0, -2.6), 1.0)), sdSphere(p - vec3f(2.5, 3.4, -2.1), .9));
  var l = b; if (b <= .2) { l = max(leafGrid(p, .2, vec3f(.08, .008, .06)), b); }
  return vec2f(w, l);
}
fn hedge(p: vec3f) -> f32 {
  let b = min(sdBox(p - vec3f(0., .65, -4.3), vec3f(4.4, .65, .35)), sdBox(p - vec3f(-4.3, .45, 0.), vec3f(.3, .45, 3.6)));
  let core = min(sdBox(p - vec3f(0., .55, -4.3), vec3f(4.3, .55, .12)), sdBox(p - vec3f(-4.3, .35, 0.), vec3f(.1, .35, 3.5)));
  var l = b; if (b <= .2) { l = max(leafGrid(p, .16, vec3f(.065, .007, .05)), b); }
  return min(core, l);
}
fn pergola(p: vec3f) -> vec2f {
  let ax = abs(p.x - 1.5) - 1.2; let az = abs(p.z - 1.2) - 1.0;
  var w = sdBox(vec3f(ax, p.y - 1.2, az), vec3f(.06, 1.2, .06));
  w = min(w, sdBox(vec3f(p.x - 1.5, p.y - 2.42, az), vec3f(1.45, .08, .05)));
  let sx = p.x - .25 * clamp(floor(p.x / .25 + .5), 1., 11.);
  w = min(w, sdBox(vec3f(sx, p.y - 2.54, p.z - 1.2), vec3f(.02, .04, 1.15)));
  let ly = p.y - 1.3; let lz = p.z - 1.2;
  let ry = ly - .2 * floor(ly / .2 + .5); let rz = lz - .2 * floor(lz / .2 + .5);
  var lat = min(sdBox(vec3f(p.x - 2.7, ry, 0.), vec3f(.012, .012, 1.)), sdBox(vec3f(p.x - 2.7, 0., rz), vec3f(.012, 1., .012)));
  lat = max(lat, sdBox(vec3f(p.x - 2.7, ly, lz), vec3f(.02, 1., 1.)));
  w = min(w, lat);
  let vb = sdBox(p - vec3f(1.0, 2.68, 1.2), vec3f(.75, .1, 1.0));
  var v = vb; if (vb <= .2) { v = max(leafGrid(p, .18, vec3f(.07, .007, .055)), vb); }
  return vec2f(w, v);
}
fn bench(p: vec3f) -> f32 {
  let ax = abs(p.x - 1.5) - .7;
  var d = sdBox(p - vec3f(1.5, .45, 1.5), vec3f(.8, .03, .22));
  d = min(d, sdBox(vec3f(ax, p.y - .22, p.z - 1.5), vec3f(.04, .22, .2)));
  d = min(d, sdBox(vec3f(ax, p.y - .62, p.z - 1.74), vec3f(.035, .2, .02)));
  d = min(d, sdBox(p - vec3f(1.5, .62, 1.74), vec3f(.8, .04, .015)));
  d = min(d, sdBox(p - vec3f(1.5, .78, 1.74), vec3f(.8, .04, .015)));
  return d;
}
fn stones(p: vec3f) -> f32 {
  var d = sdBox(p - vec3f(1.5, .02, 1.2), vec3f(1.35, .02, 1.15));
  let k = clamp(floor((p.z - 2.75) / .5 + .5), 0., 3.);
  let cx = 1.5 + .35 * sin(k * 1.1 + .5);
  d = min(d, sdBox(p - vec3f(cx, .01, 2.75 + .5 * k), vec3f(.24, .01, .15)) - .02);
  d = min(d, sdBox(p - vec3f(-.8, .35, 1.6), vec3f(.1, .35, .1)));
  return d;
}
fn sceneStatic(p: vec3f) -> vec2f {
  var r = vec2f(p.y, 0.);
  let a = treeA(p); let b = treeB(p); let g = pergola(p);
  r = opU(r, vec2f(a.x, 1.)); r = opU(r, vec2f(a.y, 2.));
  r = opU(r, vec2f(b.x, 1.)); r = opU(r, vec2f(b.y, 2.));
  r = opU(r, vec2f(hedge(p), 3.));
  r = opU(r, vec2f(g.x, 4.)); r = opU(r, vec2f(g.y, 10.));
  r = opU(r, vec2f(bench(p), 5.));
  r = opU(r, vec2f(stones(p), 6.));
  r = opU(r, vec2f(sdSphere(p - vec3f(-.8, .92, 1.6), .22), 9.));
  return r;
}
fn sceneDynamic(p: vec3f) -> vec2f {
  // low branch off tree A, rotating about the trunk (y axis) by uSway
  let piv = vec3f(-2.2, 1.3, -1.5);
  var q = p - piv; let c = cos(uSway()); let s = sin(uSway());
  q = vec3f(c * q.x - s * q.z, q.y, s * q.x + c * q.z); q += piv;
  var r = vec2f(sdSphere(q - vec3f(-1.3, 1.6, -.4), 1.6), 7.);   // bound of the whole branch
  if (r.x < .2) {
    let w = min(sdCapsule(q, piv, vec3f(-.9, 1.6, 0.), .035), sdCapsule(q, vec3f(-.9, 1.6, 0.), vec3f(-.6, 1.9, .3), .02));
    let lb = sdSphere(q - vec3f(-.8, 1.75, .15), .5);
    var l = lb; if (lb <= .2) { l = max(leafGrid(q, .18, vec3f(.07, .007, .055)), lb); }
    r = opU(vec2f(w, 1.), vec2f(l, 7.));
  }
  if (uLightOn()) {
    r = opU(r, vec2f(sdSphere(p - uLantern(), .08), 8.));
    r = opU(r, vec2f(sdCapsule(p, vec3f(1.0, 2.5, 1.2), uLantern() + vec3f(0., .08, 0.), .006), 4.));
  }
  return r;
}
fn fhash(c: vec3f) -> f32 { return fract(sin(dot(c, vec3f(12.9898, 78.233, 37.719))) * 43758.5453); }
fn material(p: vec3f, id: f32) -> Mat {
  var m = Mat(vec3f(.7), vec3f(0.), 1., 0.);
  let h = fhash(floor(p * 5.));
  if (id < .5) { m.alb = mix(vec3f(.14, .27, .07), vec3f(.22, .3, .1), h); }
  else if (id < 1.5) { m.alb = vec3f(.25, .17, .11); }
  else if (id < 2.5) { m.alb = mix(vec3f(.1, .28, .05), vec3f(.32, .4, .08), h); m.rough = .8; }
  else if (id < 3.5) { m.alb = mix(vec3f(.06, .2, .04), vec3f(.1, .26, .06), h); }
  else if (id < 4.5) { m.alb = vec3f(.55, .42, .3); }
  else if (id < 5.5) { m.alb = vec3f(.75, .08, .06); m.rough = .6; }
  else if (id < 6.5) { m.alb = mix(vec3f(.45, .44, .42), vec3f(.58, .56, .52), h); m.rough = .9; }
  else if (id < 7.5) { m.alb = vec3f(.35, .5, .1); m.rough = .8; }
  else if (id < 8.5) { m.alb = vec3f(0.); m.em = vec3f(1., .6, .25) * 15.; }
  else if (id < 9.5) { m.alb = vec3f(.95, .7, .35); m.rough = .3; m.metal = 1.; }
  else { m.alb = mix(vec3f(.15, .35, .08), vec3f(.4, .3, .1), h); m.rough = .8; }
  return m;
}
fn isDirectLight(id: f32) -> bool { return id > 7.5 && id < 8.5; }
fn sky(d: vec3f) -> vec3f {
  if (d.y < 0.) { return vec3f(.12, .11, .09); }
  return mix(vec3f(.8, .88, 1.) * 1.1, vec3f(.25, .45, .9), pow(d.y, .6));
}
`,

  uniforms(state) {
    const a = anim(state);
    const sd = [0.35, 0.85, 0.4], l = Math.hypot(...sd);
    return {
      sc: [...a.lantern, a.on ? 1 : 0, a.sway, 0, 0, 0],
      lights: {
        sunDir: sd.map(v => v / l),
        sunCol: [4.0, 3.6, 3.0],
        spheres: a.on ? [{ pos: a.lantern, r: 0.08, col: [15, 9, 3.75] }] : [],
      },
    };
  },
};
