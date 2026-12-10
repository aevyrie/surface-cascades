// WGSL port of proto/scenes/gallery.js (JS sdf() copied verbatim).
// Gallery / showroom for judging glossy + metallic materials under GI.
//  - Closed 10 x 4 x 6 m room: semi-polished checker floor (rough 0.3), coloured matte walls
//    (teal left, ochre right, deep red back, off-white front), white ceiling.
//  - Area emitters carried by the cascades: two warm ceiling skylight strips and a big white panel
//    on the front wall (the shape to look for in the reflections of the reference strip).
//  - Reference strip: 7 identical silver spheres on a dark plinth along the back, roughness
//    0.05 .. 0.9 left to right. Default camera frames it, with the front panel reflected in them.
//  - Six metal sculptures on white pedestals along the side walls (gold / copper / steel,
//    spheres, tori and boxes, roughness 0.1 .. 0.9).
//  - With lightOn: a magenta and a lime sphere light (direct lights) sweep along the side aisles past
//    the sculptures, and an orange emissive cube (NOT a direct light, so only seen through the
//    cascades) orbits over the centre of the room.
import { sdBox, sdSphere, WGSL_LIB } from './common.js';

const REF_N = 7, REF_X0 = -2.4, REF_DX = 0.8, REF_Y = 0.58, REF_Z = -1.5, REF_R = 0.28;
const REF_ROUGH = [0.05, 0.1, 0.2, 0.3, 0.45, 0.65, 0.9];

function sdTorus(px, py, pz, R, r) { return Math.hypot(Math.hypot(px, pz) - R, py) - r; }

function dyn(time) {
  const t = time * 0.0004;
  return {
    magenta: [-2.9, 1.15 + 0.15 * Math.sin(t * 2.3), 2.0 * Math.sin(t)],
    lime: [2.9, 1.15 + 0.15 * Math.cos(t * 1.9), -2.0 * Math.sin(t * 0.8 + 1.0)],
    cube: [1.6 * Math.cos(t * 0.7), 1.75 + 0.2 * Math.sin(t * 1.3), 0.6 + 1.0 * Math.sin(t * 0.7)],
  };
}

export default {
  name: 'Gallery (glossy/metal)',
  bounds: { min: [-5, 0, -3], size: [10, 4, 6] },
  probes: { s0: 0.1, levels: 5 },
  camera: { target: [0, 0.65, -1.4], yaw: 0, pitch: 0.25, dist: 3.8, maxDist: 4.2 },

  sdf(x, y, z) {
    let d = -sdBox(x, y - 2, z, 5, 2, 3);
    // reference strip: plinth + spheres (all share y,z, so the nearest-in-x sphere is the nearest)
    d = Math.min(d, sdBox(x, y - 0.15, z - REF_Z, 2.9, 0.15, 0.4));
    const i = Math.min(REF_N - 1, Math.max(0, Math.round((x - REF_X0) / REF_DX)));
    d = Math.min(d, sdSphere(x - (REF_X0 + REF_DX * i), y - REF_Y, z - REF_Z, REF_R));
    // pedestals (6), mirrored left/right
    const ax = Math.abs(x) - 3.8;
    for (const pz of [-1.6, 0, 1.6]) d = Math.min(d, sdBox(ax, y - 0.3, z - pz, 0.35, 0.3, 0.35));
    // left sculptures
    d = Math.min(d, sdSphere(x + 3.8, y - 0.95, z + 1.6, 0.35));
    d = Math.min(d, sdTorus(x + 3.8, y - 0.72, z, 0.3, 0.12));
    d = Math.min(d, sdBox(x + 3.8, y - 0.88, z - 1.6, 0.28, 0.28, 0.28));
    // right sculptures
    d = Math.min(d, sdTorus(x - 3.8, z + 1.6, y - 1.0, 0.3, 0.1));   // vertical ring (xy plane)
    d = Math.min(d, sdBox(x - 3.8, y - 0.83, z, 0.4, 0.23, 0.18));
    d = Math.min(d, sdSphere(x - 3.8, y - 0.95, z - 1.6, 0.35));
    return d;
  },

  wgsl: WGSL_LIB + /* wgsl */`
fn uLightOn() -> bool { return F.sc[0].w > .5; }
fn uMag() -> vec3f { return F.sc[0].xyz; }
fn uLime() -> vec3f { return F.sc[1].xyz; }
fn uCube() -> vec3f { return F.sc[2].xyz; }
fn sdTorus(p: vec3f, R: f32, r: f32) -> f32 { return length(vec2f(length(p.xz) - R, p.y)) - r; }
// ids: 0 room shell, 1 pedestals, 2 plinth, 10..16 reference spheres,
//      20 gold sphere r.1, 21 copper torus r.3, 22 steel box r.6,
//      23 steel ring r.15, 24 gold bar r.45, 25 copper sphere r.9,
//      30 orange emissive cube (cascade emitter), 31 magenta / 32 lime sphere lights (direct)
fn sceneStatic(p: vec3f) -> vec2f {
  var r = vec2f(-sdBox(p - vec3f(0., 2., 0.), vec3f(5., 2., 3.)), 0.);
  r = opU(r, vec2f(sdBox(p - vec3f(0., .15, ${REF_Z.toFixed(2)}), vec3f(2.9, .15, .4)), 2.));
  let i = clamp(floor((p.x - (${REF_X0.toFixed(2)})) / ${REF_DX.toFixed(2)} + .5), 0., ${(REF_N - 1).toFixed(1)});
  r = opU(r, vec2f(sdSphere(p - vec3f(${REF_X0.toFixed(2)} + ${REF_DX.toFixed(2)} * i, ${REF_Y.toFixed(2)}, ${REF_Z.toFixed(2)}), ${REF_R.toFixed(2)}), 10. + i));
  let q = vec3f(abs(p.x) - 3.8, p.y, p.z);
  r = opU(r, vec2f(sdBox(q - vec3f(0., .3, -1.6), vec3f(.35, .3, .35)), 1.));
  r = opU(r, vec2f(sdBox(q - vec3f(0., .3, 0.), vec3f(.35, .3, .35)), 1.));
  r = opU(r, vec2f(sdBox(q - vec3f(0., .3, 1.6), vec3f(.35, .3, .35)), 1.));
  r = opU(r, vec2f(sdSphere(p - vec3f(-3.8, .95, -1.6), .35), 20.));
  r = opU(r, vec2f(sdTorus(p - vec3f(-3.8, .72, 0.), .3, .12), 21.));
  r = opU(r, vec2f(sdBox(p - vec3f(-3.8, .88, 1.6), vec3f(.28)), 22.));
  r = opU(r, vec2f(sdTorus((p - vec3f(3.8, 1., -1.6)).xzy, .3, .1), 23.));
  r = opU(r, vec2f(sdBox(p - vec3f(3.8, .83, 0.), vec3f(.4, .23, .18)), 24.));
  r = opU(r, vec2f(sdSphere(p - vec3f(3.8, .95, 1.6), .35), 25.));
  return r;
}
fn sceneDynamic(p: vec3f) -> vec2f {
  if (!uLightOn()) { return vec2f(1e9, -1.); }
  var r = vec2f(sdBox(p - uCube(), vec3f(.16)), 30.);
  r = opU(r, vec2f(sdSphere(p - uMag(), .12), 31.));
  r = opU(r, vec2f(sdSphere(p - uLime(), .12), 32.));
  return r;
}
const REF_ROUGH = array<f32, 7>(${REF_ROUGH.map(v => v.toFixed(2)).join(', ')});
const GOLD = vec3f(1., .78, .34); const COPPER = vec3f(.95, .64, .54); const STEEL = vec3f(.56, .57, .58); const SILVER = vec3f(.95, .93, .88);
fn material(p: vec3f, id: f32) -> Mat {
  var m = Mat(vec3f(.8), vec3f(0.), 1., 0.);
  if (id < .5) {
    if (p.y < .03) {                       // semi-polished checker floor, 1 m tiles
      let c = gmod(floor(p.x) + floor(p.z), 2.);
      m.alb = mix(vec3f(.32, .31, .30), vec3f(.55, .54, .52), c); m.rough = .3;
    } else if (p.y > 3.97) {               // ceiling + two skylight strips
      m.alb = vec3f(.8);
      if (abs(p.z) < 1. && abs(p.x) > 1.5 && abs(p.x) < 4.) { m.em = vec3f(1., .93, .8) * 4.; }
    } else if (p.x < -4.97) { m.alb = vec3f(.10, .42, .42); }   // teal
    else if (p.x > 4.97) { m.alb = vec3f(.70, .45, .12); }      // ochre
    else if (p.z < -2.97) { m.alb = vec3f(.50, .08, .08); }     // deep red
    else {                                                     // front wall, big white panel
      m.alb = vec3f(.75, .74, .72);
      if (abs(p.x) < 2.5 && p.y > .8 && p.y < 3.2) { m.em = vec3f(2.5); }
    }
  }
  else if (id < 1.5) { m.alb = vec3f(.82); }
  else if (id < 2.5) { m.alb = vec3f(.06); m.rough = .8; }
  else if (id < 16.5) { m.alb = SILVER; m.metal = 1.; m.rough = REF_ROUGH[clamp(i32(id - 10. + .5), 0, 6)]; }
  else if (id < 20.5) { m.alb = GOLD;   m.metal = 1.; m.rough = .1; }
  else if (id < 21.5) { m.alb = COPPER; m.metal = 1.; m.rough = .3; }
  else if (id < 22.5) { m.alb = STEEL;  m.metal = 1.; m.rough = .6; }
  else if (id < 23.5) { m.alb = STEEL;  m.metal = 1.; m.rough = .15; }
  else if (id < 24.5) { m.alb = GOLD;   m.metal = 1.; m.rough = .45; }
  else if (id < 25.5) { m.alb = COPPER; m.metal = 1.; m.rough = .9; }
  else if (id < 30.5) { m.alb = vec3f(0.); m.em = vec3f(1., .45, .1) * 6.; }
  else if (id < 31.5) { m.alb = vec3f(0.); m.em = vec3f(10., 1.5, 7.); }
  else                { m.alb = vec3f(0.); m.em = vec3f(3., 10., 1.5); }
  return m;
}
fn isDirectLight(id: f32) -> bool { return id > 30.5 && id < 32.5; }
fn sky(d: vec3f) -> vec3f { return vec3f(0.); }
`,

  uniforms(state) {
    const d = dyn(state.time);
    return {
      sc: [...d.magenta, state.lightOn ? 1 : 0, ...d.lime, 0, ...d.cube, 0],
      lights: {
        spheres: state.lightOn ? [
          { pos: d.magenta, r: 0.12, col: [10, 1.5, 7] },
          { pos: d.lime, r: 0.12, col: [3, 10, 1.5] },
        ] : [],
      },
    };
  },
};
