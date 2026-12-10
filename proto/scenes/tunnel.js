// Tunnel: a long winding cave lit only through its entrance (sky + low sun), with side alcoves. About 37 m in
// (three bends) it opens into a dark chamber lit only by small neon strips (emissive geometry, traced by the
// cascades) and one moving lantern (a direct sphere light). Tests how far bounce light carries down a long
// tunnel (falloff, banding at cascade interval boundaries) and how many small area emitters are handled.
//
// Plan view (x right, z down), floor y=0, tunnels 3 m high, chamber 4.5 m high:
//   entrance x=0 → S1 (+x, z≈-6) → S2 (+z, x≈10.5) → S3 (-x, z≈0) → S4 (+z, x≈3.5) → chamber (x 5..16, z 3..8.5)
//   → S6 (+x, z≈6) → S7 (-z, x≈22.5, dead end at z=-8).
import { sdSphere, SDF_LIB, LIGHTS_GLSL, bindLights } from './common.js';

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
const v3 = a => `vec3(${a.map(f).join(',')})`;
const CARVE_GLSL = CARVES.map(([c, h, r]) =>
  `  a=min(a,sdBox(p-${v3(c)},${v3(h.map(x => x - r))})-${f(r)});`).join('\n');
const PANEL_GLSL = PANELS.map(([c, h], i) =>
  `    r=opU(r,vec2(sdBox(p-${v3(c)},${v3(h)}),${PANEL_ID0 + i}.));`).join('\n');
const PANEL_COL_GLSL = `const vec3 PANEL_COL[${PANELS.length}]=vec3[${PANELS.length}](${PANELS.map(([, , k]) => v3(PAL[k])).join(',')});`;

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

  glsl: SDF_LIB + LIGHTS_GLSL + `
uniform vec3 uLantern; uniform bool uLightOn; uniform float uTime;
// ids: 0 rock (carved), 1 outside ground, 3 lantern (direct light), 4 rough gold ball, 5 plinth, 10+ neon panels
${PANEL_COL_GLSL}
vec2 sceneStatic(vec3 p){
  vec2 r=opU(vec2(p.y,1.),vec2(sdBox(p-${v3(ROCK[0])},${v3(ROCK[1])}),0.));
  float a=1e9;
${CARVE_GLSL}
  if(-a>r.x) r=vec2(-a,0.);
  r=opU(r,vec2(sdBox(p-${v3(PLINTH[0])},${v3(PLINTH[1])}),5.));
  r=opU(r,vec2(sdSphere(p-${v3(BALL[0])},${f(BALL[1])}),4.));
  float cb=sdBox(p-${v3(CH_C)},${v3(CH_HP)});
  if(cb>.5){ r=opU(r,vec2(cb,${PANEL_ID0}.)); }   // conservative bound; never reaches the hit threshold
  else {
${PANEL_GLSL}
  }
  return r;
}
vec2 sceneDynamic(vec3 p){ return uLightOn ? vec2(sdSphere(p-uLantern,.12),3.) : vec2(1e9,-1.); }
void material(vec3 p, float id, out vec3 alb, out vec3 em, out float rough, out float metal){
  alb=vec3(.5,.46,.4); em=vec3(0); rough=1.; metal=0.;
  if(id<.5){
    vec3 q=abs(p-${v3(CH_C)})-${v3(CH_H)};
    bool inCh=max(q.x,max(q.y,q.z))<.05;
    if(p.y<.03){ alb=inCh?vec3(.16,.15,.14):vec3(.38,.34,.3); rough=inCh?.22:.9; }   // wet chamber floor
    else alb*=.85+.15*sin(p.x*2.1+sin(p.z*1.7)*2.)*sin(p.y*3.3);                     // mild rock variation
  } else if(id<1.5){ alb=vec3(.3,.38,.2); }
  else if(id<3.5){ alb=vec3(0); em=vec3(1.,.6,.25)*14.; }
  else if(id<4.5){ alb=vec3(1.,.78,.34); rough=.3; metal=1.; }
  else if(id<5.5){ alb=vec3(.8); rough=.6; }
  else if(id>${PANEL_ID0 - .5}){
    int k=clamp(int(id+.5)-${PANEL_ID0},0,${PANELS.length - 1});
    alb=vec3(.05); em=PANEL_COL[k]*(k>=${PANELS.length - 4}?40.:15.);
    if(k==0 && uLightOn) em*=step(.25,fract(sin(floor(uTime*.008)*12.9898)*43758.55));  // flicker
  }
}
bool isDirectLight(float id){ return id>2.5 && id<3.5; }
vec3 sky(vec3 d){
  float h=max(d.y,0.);
  return mix(vec3(1.6,1.5,1.35),vec3(.45,.65,1.25),sqrt(h))*1.5;
}
`,

  bind(gl, prog, state) {
    const lp = lanternPos(state.time);
    gl.uniform3fv(gl.getUniformLocation(prog, 'uLantern'), lp);
    gl.uniform1i(gl.getUniformLocation(prog, 'uLightOn'), state.lightOn ? 1 : 0);
    gl.uniform1f(gl.getUniformLocation(prog, 'uTime'), state.time);
    const s = Math.hypot(-0.85, 0.42, 0.2);
    bindLights(gl, prog, {
      sunDir: [-0.85 / s, 0.42 / s, 0.2 / s],   // low sun from -x, shining into the entrance
      sunCol: [7, 6.3, 5.2],
      spheres: state.lightOn ? [{ pos: lp, r: 0.12, col: [14, 8.4, 3.5] }] : [],
    });
  },
};
