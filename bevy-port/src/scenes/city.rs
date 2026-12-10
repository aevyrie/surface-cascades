//! Port of proto/scenes/city.js: 70 m × 70 m city grid (5×5 blocks, 14 m pitch), hollow buildings with floor
//! slabs, window bands and open storefronts. Moving (light_on): 6 cars and 4 coloured sphere lights. Sun + sky.
//! Domain repetition: each evaluation looks at the point's own block and its 3 nearest neighbours (2×2).

use super::common::{mod_f, sd_box};
use super::*;
use bevy::math::vec3;

const P: f32 = 14.0;
const N: i32 = 5;
const X0: f32 = -35.0;
const HX: [f32; 5] = [5.0, 4.0, 4.5, 3.5, 5.0];
const HZ: [f32; 5] = [4.0, 5.0, 3.5, 5.0, 4.5];
const HH: [f32; 5] = [8.0, 16.0, 12.0, 20.0, 8.0];

fn variant(ix: i32, iz: i32) -> usize {
    ((ix * 3 + iz * 5 + ix * iz) % 5) as usize
}

fn sun() -> Vec3 {
    vec3(0.45, 0.8, 0.35).normalize()
}

/// One building in block-local coordinates (qx, qz relative to the block centre; y absolute).
fn bld(qx: f32, y: f32, qz: f32, v: usize) -> f32 {
    let (hx, hz, h, t) = (HX[v], HZ[v], HH[v], 0.4f32);
    let o = sd_box(vec3(qx, y - h * 0.5, qz), vec3(hx, h * 0.5, hz));
    let inr = sd_box(vec3(qx, y - (h - t) * 0.5, qz), vec3(hx - t, (h - t) * 0.5, hz - t));
    let mut d = o.max(-inr);
    d = d.min(((mod_f(y + 2.0, 4.0) - 2.0).abs() - t * 0.5).max(inr)); // floor slabs
    d = d.max(-sd_box(vec3(qx, y - 1.6, qz), vec3(hx - 1.0, 1.6, hz + 1.0))); // storefront
    let wy = (mod_f(y, 4.0) - 2.2).abs() - 0.8;
    let wz = ((mod_f(qx + 1.25, 2.5) - 1.25).abs() - 0.7)
        .max(wy)
        .max((hz - t - 0.05 - qz.abs()).max(qx.abs() - (hx - 0.8)).max(3.9 - y));
    let wx = ((mod_f(qz + 1.25, 2.5) - 1.25).abs() - 0.7)
        .max(wy)
        .max((hx - t - 0.05 - qx.abs()).max(qz.abs() - (hz - 0.8)).max(3.9 - y));
    d.max(-wz.min(wx)) // windows
}

fn cell_bld(ix: i32, iz: i32, x: f32, y: f32, z: f32) -> f32 {
    if ix < 0 || iz < 0 || ix >= N || iz >= N {
        return 1e9;
    }
    bld(x - (X0 + (ix as f32 + 0.5) * P), y, z - (X0 + (iz as f32 + 0.5) * P), variant(ix, iz))
}

fn city(x: f32, y: f32, z: f32) -> f32 {
    let gx = (x - X0) / P;
    let gz = (z - X0) / P;
    let ix = gx.floor() as i32;
    let iz = gz.floor() as i32;
    let jx = if gx - ix as f32 > 0.5 { ix + 1 } else { ix - 1 };
    let jz = if gz - iz as f32 > 0.5 { iz + 1 } else { iz - 1 };
    let d = cell_bld(ix, iz, x, y, z)
        .min(cell_bld(jx, iz, x, y, z))
        .min(cell_bld(ix, jz, x, y, z))
        .min(cell_bld(jx, jz, x, y, z));
    let bx = P * (0.5 + (gx - ix as f32 - 0.5).abs());
    let bz = P * (0.5 + (gz - iz as f32 - 0.5).abs());
    d.min(bx.min(bz) + 2.0)
}

fn sdf(p: Vec3) -> f32 {
    p.y.min(city(p.x, p.y, p.z))
}

struct Car {
    ax: u8,
    lane: f64,
    speed: f64,
    off: f64,
    col: f32,
}
// Streets run along x = X0 + k*P and z = X0 + k*P, k = 1..4.
const CARS: [Car; 6] = [
    Car { ax: 0, lane: -21.0 + 1.0, speed: 6.0, off: 0.0, col: 0.0 },
    Car { ax: 0, lane: 7.0 - 1.0, speed: -5.0, off: 20.0, col: 1.0 },
    Car { ax: 0, lane: 21.0 + 1.0, speed: 7.0, off: 45.0, col: 2.0 },
    Car { ax: 1, lane: -7.0 + 1.0, speed: 5.5, off: 10.0, col: 3.0 },
    Car { ax: 1, lane: 7.0 - 1.0, speed: -6.5, off: 33.0, col: 4.0 },
    Car { ax: 1, lane: 21.0 + 1.0, speed: 4.5, off: 55.0, col: 5.0 },
];
const DRONES: [([f64; 2], [f32; 3]); 4] = [
    ([-7.0, 7.0], [60.0, 15.0, 50.0]),
    ([7.0, -7.0], [10.0, 45.0, 60.0]),
    ([7.0, 21.0], [70.0, 35.0, 8.0]),
    ([-21.0, -7.0], [50.0, 50.0, 45.0]),
];

const WGSL: &str = r#"
// ids: 0 ground, 1 buildings, 10+i cars, 20+i sphere lights
// frame.params[0..6] = cars: (x, z, axis 0=x/1=z, colour index) (= uCars[6]); frame.light_on = movers enabled.
// Sphere lights' geometry/emission read frame.light_pos_r / frame.light_col (= uLightPosR / uLightCol).
const CT_HX = array<f32, 5>(5., 4., 4.5, 3.5, 5.);
const CT_HZ = array<f32, 5>(4., 5., 3.5, 5., 4.5);
const CT_HH = array<f32, 5>(8., 16., 12., 20., 8.);
fn ct_variant(ix: i32, iz: i32) -> i32 { return (ix * 3 + iz * 5 + ix * iz) % 5; }
fn ct_bld(q: vec3f, v: i32) -> f32 {
  var hxa = CT_HX; var hza = CT_HZ; var hha = CT_HH;
  let hx = hxa[v]; let hz = hza[v]; let H = hha[v]; let t = .4;
  let o = sd_box(q - vec3f(0., H * .5, 0.), vec3f(hx, H * .5, hz));
  let inr = sd_box(q - vec3f(0., (H - t) * .5, 0.), vec3f(hx - t, (H - t) * .5, hz - t));
  var d = max(o, -inr);
  d = min(d, max(abs(mod_f(q.y + 2., 4.) - 2.) - t * .5, inr));
  d = max(d, -sd_box(q - vec3f(0., 1.6, 0.), vec3f(hx - 1., 1.6, hz + 1.)));
  let wy = abs(mod_f(q.y, 4.) - 2.2) - .8;
  let wz = max(max(abs(mod_f(q.x + 1.25, 2.5) - 1.25) - .7, wy), max(max(hz - t - .05 - abs(q.z), abs(q.x) - (hx - .8)), 3.9 - q.y));
  let wx = max(max(abs(mod_f(q.z + 1.25, 2.5) - 1.25) - .7, wy), max(max(hx - t - .05 - abs(q.x), abs(q.z) - (hz - .8)), 3.9 - q.y));
  return max(d, -min(wz, wx));
}
fn ct_cell_bld(ix: i32, iz: i32, p: vec3f) -> f32 {
  if (ix < 0 || iz < 0 || ix >= 5 || iz >= 5) { return 1e9; }
  return ct_bld(vec3f(p.x - (-35. + (f32(ix) + .5) * 14.), p.y, p.z - (-35. + (f32(iz) + .5) * 14.)), ct_variant(ix, iz));
}
fn ct_city(p: vec3f) -> f32 {
  let gx = (p.x + 35.) / 14.; let gz = (p.z + 35.) / 14.;
  let ix = i32(floor(gx)); let iz = i32(floor(gz));
  let jx = select(ix - 1, ix + 1, gx - f32(ix) > .5); let jz = select(iz - 1, iz + 1, gz - f32(iz) > .5);
  let d = min(min(ct_cell_bld(ix, iz, p), ct_cell_bld(jx, iz, p)), min(ct_cell_bld(ix, jz, p), ct_cell_bld(jx, jz, p)));
  let bx = 14. * (.5 + abs(gx - f32(ix) - .5)); let bz = 14. * (.5 + abs(gz - f32(iz) - .5));
  return min(d, min(bx, bz) + 2.);
}
fn scene_static(p: vec3f) -> vec2f { return op_u(vec2f(p.y, 0.), vec2f(ct_city(p), 1.)); }
fn ct_car(p: vec3f, c: vec4f) -> f32 {
  var q = p - vec3f(c.x, 0., c.y);
  if (c.z > .5) { q = q.zyx; }
  return min(sd_box(q - vec3f(0., .55, 0.), vec3f(1.9, .3, .75)) - .1, sd_box(q - vec3f(-.2, 1.05, 0.), vec3f(1., .25, .65)) - .08);
}
fn scene_dynamic(p: vec3f) -> vec2f {
  if (frame.light_on == 0u) { return vec2f(1e9, -1.); }
  var r = vec2f(1e9, -1.);
  for (var i = 0; i < 6; i++) { r = op_u(r, vec2f(ct_car(p, frame.params[i]), 10. + f32(i))); }
  for (var i = 0u; i < MAX_LIGHTS; i++) {
    if (i >= frame.num_lights) { break; }
    r = op_u(r, vec2f(sd_sphere(p - frame.light_pos_r[i].xyz, frame.light_pos_r[i].w), 20. + f32(i)));
  }
  return r;
}
const CT_CARCOL = array<vec3f, 6>(vec3f(.8, .05, .04), vec3f(.05, .2, .8), vec3f(.95, .75, .1), vec3f(.1, .6, .2), vec3f(.9, .9, .9), vec3f(.9, .4, .05));
const CT_PAL = array<vec3f, 5>(vec3f(.72, .7, .66), vec3f(.6, .61, .64), vec3f(.7, .45, .35), vec3f(.92, .62, .5), vec3f(.82, .8, .74));
fn material(p: vec3f, id: f32) -> Material {
  var m = Material(vec3f(.6), vec3f(0.), 1., 0.);
  let gx = (p.x + 35.) / 14.; let gz = (p.z + 35.) / 14.;
  let ix = clamp(i32(floor(gx)), 0, 4); let iz = clamp(i32(floor(gz)), 0, 4); let v = ct_variant(ix, iz);
  let q = vec3f(p.x - (-35. + (f32(ix) + .5) * 14.), p.y, p.z - (-35. + (f32(iz) + .5) * 14.));
  var hxa = CT_HX; var hza = CT_HZ; var hha = CT_HH;
  let hx = hxa[v]; let hz = hza[v]; let H = hha[v];
  let in_foot = abs(q.x) < hx && abs(q.z) < hz;
  if (id < .5) {
    if (in_foot) { m.alb = vec3f(.55, .42, .3); }                                   // interior floor
    else if (abs(q.x) < hx + 1.5 && abs(q.z) < hz + 1.5) { m.alb = vec3f(.55, .54, .5); }  // sidewalk
    else { m.alb = vec3f(.13, .13, .14); }                                         // asphalt
  } else if (id < 1.5) {
    let o = sd_box(q - vec3f(0., H * .5, 0.), vec3f(hx, H * .5, hz));
    var pal = CT_PAL;
    m.alb = pal[v];
    if (o > -.05 && (v == 1 || v == 3)) { m.metal = 1.; m.rough = select(.3, .4, v == 1); }   // cladding, outer skin only
    else if (o <= -.05) { m.alb = vec3f(.75, .73, .7); }                                       // interiors: light plaster
  } else if (id < 19.5) {
    let i = i32(id - 9.5); var cc = CT_CARCOL; m.alb = cc[clamp(i, 0, 5)]; m.metal = 1.; m.rough = .3;
  } else { m.alb = vec3f(0.); m.em = frame.light_col[min(u32(i32(id - 19.5)), MAX_LIGHTS - 1u)].xyz; }
  return m;
}
fn is_direct_light(id: f32) -> bool { return id > 19.5; }
fn sky(d: vec3f) -> vec3f {
  if (d.y < 0.) { return vec3f(.25, .24, .22); }
  return mix(vec3f(.8, .88, 1.) * 1.3, vec3f(.3, .5, 1.), sqrt(d.y));
}
"#;

fn modd(a: f64, b: f64) -> f64 {
    a - b * (a / b).floor()
}

fn bind(t: &SceneTime) -> SceneUniforms {
    let s = t.time_ms * 0.001;
    let mut u = SceneUniforms::default();
    for (i, c) in CARS.iter().enumerate() {
        let uu = (X0 as f64 + modd(c.speed * s + c.off, 2.0 * -(X0 as f64))) as f32;
        let lane = c.lane as f32;
        u.params[i] = if c.ax == 0 { Vec4::new(uu, lane, 0.0, c.col) } else { Vec4::new(lane, uu, 1.0, c.col) };
    }
    u.lights.sun_dir = sun();
    u.lights.sun_col = vec3(5.0, 4.7, 4.2);
    if t.light_on {
        for (i, (c, col)) in DRONES.iter().enumerate() {
            let fi = i as f64;
            let pos = vec3(
                (c[0] + 1.5 * (s * 0.5 + fi).cos()) as f32,
                (7.0 + (s * 0.9 + 2.0 * fi).sin()) as f32,
                (c[1] + 1.5 * (s * 0.5 + fi).sin()) as f32,
            );
            u.lights.spheres.push(SphereLight { pos, r: 0.3, col: Vec3::from_array(*col) });
        }
    }
    u
}

pub fn scene() -> Scene {
    Scene {
        key: "city",
        name: "City (perf)",
        bounds: Bounds { min: vec3(-35.0, -0.25, -35.0), size: vec3(70.0, 24.0, 70.0) },
        probes: ProbeConfig { s0: 0.5, levels: 5, ..Default::default() },
        camera: CameraConfig { target: vec3(0.0, 3.0, 0.0), yaw: 0.7, pitch: 0.45, dist: 32.0, max_dist: Some(70.0), eye: None, bench: &[] },
        sdf,
        mesh: None,
        wgsl: WGSL,
        bind,
        sdf_bounds: None,
        sdf_voxel: None,
        movers: vec![],
    }
}
