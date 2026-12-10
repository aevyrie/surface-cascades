// WGSL port of proto/scenes/tunnel.js (JS sdf() copied verbatim; the generated GLSL strings became WGSL).
// Tunnel: a long winding cave lit only through its entrance (sky + low sun), with side alcoves. About 37 m in
// (three bends) it opens into a dark chamber lit only by small neon strips (emissive geometry, traced by the
// cascades) and one moving lantern (a direct sphere light). Tests how far bounce light carries down a long
// tunnel (falloff, banding at cascade interval boundaries) and how many small area emitters are handled.
//
// Plan view (x right, z down), floor y=0, tunnels 3 m high, chamber 4.5 m high:
//   entrance x=0 → S1 (+x, z≈-6) → S2 (+z, x≈10.5) → S3 (-x, z≈0) → S4 (+z, x≈3.5) → chamber (x 5..16, z 3..8.5)
//   → S6 (+x, z≈6) → S7 (-z, x≈22.5, dead end at z=-8).
import { sdSphere, WGSL_LIB } from './common.js';

// Air volumes carved out of the rock: rounded boxes [center, half extents, rounding].
const CARVES = [
  [[5.5, 1.5, -6], [6.5, 1.5, 1.5], 0.5],      // S1 entrance tunnel, x -1..12
  [[10.5, 1.5, -3], [1.5, 1.5, 4.5], 0.5],     // S2, z -7.5..1.5
  [[7, 1.5, 0], [5, 1.5, 1.5], 0.5],           // S3, x 2..12
  [[3.5, 1.5, 3.75], [1.5, 1.5, 2.25], 0.5],   // S4, z 1.5..6, opens into the chamber's west side
  [[10.5, 2.25, 5.75], [5.5, 2.25, 2.75], 0.6],// chamber, x 5..16, z 3..8.5, y 0..4.5
  [[20, 1.5, 6], [4, 1.5, 1.5], 0.5],          // S6, x 16..24
  [[22.5, 1.5, -0.25], [1.5, 1.5, 7.75], 0.5], // S7, z -8..7.5 (dead end)
  [[4, 1.1, -8.2], [1, 1.1, 0.8], 0.3],        // alcove A1 off S1 (south)
  [[6, 1.1, -3.9], [1, 1.1, 0.7], 0.3],        // alcove A2 off S1 (north)
  [[12.7, 1.1, -3.5], [0.7, 1.1, 1], 0.3],     // alcove A3 off S2 (east)
  [[20.3, 1.1, -2], [0.7, 1.1, 1], 0.3],       // alcove A4 off S7 (west)
];
const ROCK = [[20, 4, 0], [20, 5, 14]];       // rock mass x 0..40, y -1..9, z -14..14
const CH_C = [10.5, 2.25, 5.75], CH_H = [5.5, 2.25, 2.75]; // chamber box (for panel culling + materials)

// Neon panels: thin emissive boxes on the chamber walls/ceiling. [center, half extents, color index]
const PAL = [[1, .1, .5], [.1, .9, 1], [.2, 1, .2], [1, .45, .05], [.55, .15, 1], [1, .9, .2], [1, .05, .05], [.1, .25, 1]];
const PANELS = [];
for (let i = 0; i < 7; i++) {   // back wall z=8.5: alternating horizontal / vertical strips
  const vert = i % 2 === 1;
  PANELS.push([[6.2 + i * 1.45, [1.3, 2.1, 2.9][i % 3], 8.49], vert ? [.04, .35, .03] : [.35, .04, .03], i % 8]);
}
for (let i = 0; i < 6; i++)     // front wall z=3
  PANELS.push([[6.8 + i * 1.6, [1.0, 1.8, 2.6][i % 3], 3.01], i % 2 ? [.04, .3, .03] : [.3, .04, .03], (i + 3) % 8]);
PANELS.push([[15.99, 1.6, 3.7], [.03, .4, .04], 1]);   // end wall x=16, either side of the S6 opening
PANELS.push([[15.99, 1.6, 8.0], [.03, .4, .04], 0]);
for (let i = 0; i < 4; i++)     // tiny ceiling dots: very small, bright emitters
  PANELS.push([[7.5 + i * 2, 4.49, 5.75 + (i % 2 ? .8 : -.8)], [.05, .02, .05], (i * 3 + 2) % 8]);
const PANEL_ID0 = 10;
const CH_HP = CH_H.map(v => v + .1);   // chamber box grown by 0.1 (panel culling bound)

// Chamber props: white plinth (id 5) with a rough gold sphere (id 4).
const PLINTH = [[10.5, 0.5, 5.75], [0.6, 0.5, 0.6]];
const BALL = [[10.5, 1.4, 5.75], 0.4];

// Same as common.js sdBox but with sqrt instead of Math.hypot (the CPU probe build calls this millions of times).
function box(px, py, pz, bx, by, bz) {
  const qx = Math.abs(px) - bx, qy = Math.abs(py) - by, qz = Math.abs(pz) - bz;
  const mx = Math.max(qx, 0), my = Math.max(qy, 0), mz = Math.max(qz, 0);
  return Math.sqrt(mx * mx + my * my + mz * mz) + Math.min(Math.max(qx, Math.max(qy, qz)), 0);
}
const boxAt = (x, y, z, c, h) => box(x - c[0], y - c[1], z - c[2], h[0], h[1], h[2]);
// Carves with the rounding folded into the half extents.
const CARVES_JS = CARVES.map(([c, h, r]) => [c, h.map(v => v - r), r]);

function lanternPos(time) {
  const t = time * 0.0004;
  return [10.5 + 3.5 * Math.cos(t), 1.7 + 0.4 * Math.sin(t * 2.3), 5.75 + 1.8 * Math.sin(t)];
}

const f = v => v.toFixed(3);
const v3 = a => `vec3f(${a.map(f).join(',')})`;
const CARVE_WGSL = CARVES.map(([c, h, r]) =>
  `  a = min(a, sdBox(p - ${v3(c)}, ${v3(h.map(x => x - r))}) - ${f(r)});`).join('\n');
const PANEL_WGSL = PANELS.map(([c, h], i) =>
  `    r = opU(r, vec2f(sdBox(p - ${v3(c)}, ${v3(h)}), ${PANEL_ID0 + i}.));`).join('\n');
const PANEL_COL_WGSL = `const PANEL_COL = array<vec3f, ${PANELS.length}>(${PANELS.map(([, , k]) => v3(PAL[k])).join(',')});`;

export default {
  name: 'Tunnel (entrance light + neon chamber)',
  bounds: { min: [-4, -0.4, -9.6], size: [30, 5.2, 19.2] },
  probes: { s0: 0.2, levels: 5 },
  // Starts in the chamber looking back at the plinth (fly camera). The benchmark walks in from outside.
  camera: {
    target: [10.5, 1.5, 5.75], eye: [15.2, 2.4, 5.0], yaw: 1.4, pitch: 0.12, dist: 4.8,
    bench: [
      { eye: [-3, 1.8, -6], target: [4, 1.5, -6] },
      { eye: [6, 1.6, -6], target: [10.5, 1.5, -6] },
      { eye: [10.5, 1.6, -6.5], target: [10.5, 1.5, 0] },
      { eye: [10.5, 1.6, 0], target: [4, 1.5, 0] },
      { eye: [3.5, 1.6, 0], target: [3.5, 1.5, 5] },
      { eye: [3.5, 1.8, 4.5], target: [10.5, 1.6, 5.75] },
      { eye: [15.2, 2.4, 5.0], target: [10.5, 1.5, 5.75] },
    ],
  },

  sdf(x, y, z) {
    const solid = Math.min(y, boxAt(x, y, z, ROCK[0], ROCK[1]));
    let air = 1e9;
    for (let i = 0; i < CARVES_JS.length; i++) { const k = CARVES_JS[i]; air = Math.min(air, boxAt(x, y, z, k[0], k[1]) - k[2]); }
    let d = Math.max(solid, -air);
    d = Math.min(d, boxAt(x, y, z, PLINTH[0], PLINTH[1]));
    d = Math.min(d, sdSphere(x - BALL[0][0], y - BALL[0][1], z - BALL[0][2], BALL[1]));
    const cb = boxAt(x, y, z, CH_C, CH_HP);
    if (cb > 0.5) return Math.min(d, cb);
    for (let i = 0; i < PANELS.length; i++) d = Math.min(d, boxAt(x, y, z, PANELS[i][0], PANELS[i][1]));
    return d;
  },

  wgsl: WGSL_LIB + /* wgsl */`
fn uLantern() -> vec3f { return F.sc[0].xyz; }
fn uLightOn() -> bool { return F.sc[0].w > .5; }
fn uTime() -> f32 { return F.sc[1].x; }
// ids: 0 rock (carved), 1 outside ground, 3 lantern (direct light), 4 rough gold ball, 5 plinth, 10+ neon panels
${PANEL_COL_WGSL}
fn sceneStatic(p: vec3f) -> vec2f {
  var r = opU(vec2f(p.y, 1.), vec2f(sdBox(p - ${v3(ROCK[0])}, ${v3(ROCK[1])}), 0.));
  var a = 1e9;
${CARVE_WGSL}
  if (-a > r.x) { r = vec2f(-a, 0.); }
  r = opU(r, vec2f(sdBox(p - ${v3(PLINTH[0])}, ${v3(PLINTH[1])}), 5.));
  r = opU(r, vec2f(sdSphere(p - ${v3(BALL[0])}, ${f(BALL[1])}), 4.));
  let cb = sdBox(p - ${v3(CH_C)}, ${v3(CH_HP)});
  if (cb > .5) { r = opU(r, vec2f(cb, ${PANEL_ID0}.)); }   // conservative bound; never reaches the hit threshold
  else {
${PANEL_WGSL}
  }
  return r;
}
fn sceneDynamic(p: vec3f) -> vec2f {
  if (uLightOn()) { return vec2f(sdSphere(p - uLantern(), .12), 3.); }
  return vec2f(1e9, -1.);
}
fn material(p: vec3f, id: f32) -> Mat {
  var m = Mat(vec3f(.5, .46, .4), vec3f(0.), 1., 0.);
  if (id < .5) {
    let q = abs(p - ${v3(CH_C)}) - ${v3(CH_H)};
    let inCh = max(q.x, max(q.y, q.z)) < .05;
    if (p.y < .03) { m.alb = select(vec3f(.38, .34, .3), vec3f(.16, .15, .14), inCh); m.rough = select(.9, .22, inCh); }   // wet chamber floor
    else { m.alb *= .85 + .15 * sin(p.x * 2.1 + sin(p.z * 1.7) * 2.) * sin(p.y * 3.3); }                                   // mild rock variation
  } else if (id < 1.5) { m.alb = vec3f(.3, .38, .2); }
  else if (id < 3.5) { m.alb = vec3f(0.); m.em = vec3f(1., .6, .25) * 14.; }
  else if (id < 4.5) { m.alb = vec3f(1., .78, .34); m.rough = .3; m.metal = 1.; }
  else if (id < 5.5) { m.alb = vec3f(.8); m.rough = .6; }
  else if (id > ${PANEL_ID0 - .5}) {
    let k = clamp(i32(id + .5) - ${PANEL_ID0}, 0, ${PANELS.length - 1});
    m.alb = vec3f(.05); m.em = PANEL_COL[k] * select(15., 40., k >= ${PANELS.length - 4});
    if (k == 0 && uLightOn()) { m.em *= step(.25, fract(sin(floor(uTime() * .008) * 12.9898) * 43758.55)); }  // flicker
  }
  return m;
}
fn isDirectLight(id: f32) -> bool { return id > 2.5 && id < 3.5; }
fn sky(d: vec3f) -> vec3f {
  let h = max(d.y, 0.);
  return mix(vec3f(1.6, 1.5, 1.35), vec3f(.45, .65, 1.25), sqrt(h)) * 1.5;
}
`,

  uniforms(state) {
    const lp = lanternPos(state.time);
    const s = Math.hypot(-0.85, 0.42, 0.2);
    return {
      sc: [...lp, state.lightOn ? 1 : 0, state.time, 0, 0, 0],
      lights: {
        sunDir: [-0.85 / s, 0.42 / s, 0.2 / s],   // low sun from -x, shining into the entrance
        sunCol: [7, 6.3, 5.2],
        spheres: state.lightOn ? [{ pos: lp, r: 0.12, col: [14, 8.4, 3.5] }] : [],
      },
    };
  },
};
