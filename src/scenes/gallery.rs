//! Showroom for glossy + metallic materials. Closed room with checker floor,
//! skylight strips and a front-wall panel (rectangle lights), a 7-sphere roughness strip, six metal sculptures.
//! light_on: magenta + lime sphere lights sweep the aisles; an orange emissive cube (cascade emitter) orbits.

use super::common::{sd_box, sd_sphere, sd_torus};
use super::*;
use bevy::math::vec3;

const REF_N: i32 = 7;
const REF_X0: f32 = -2.4;
const REF_DX: f32 = 0.8;
const REF_Y: f32 = 0.58;
const REF_Z: f32 = -1.5;
const REF_R: f32 = 0.28;

struct Dyn {
    magenta: Vec3,
    lime: Vec3,
    cube: Vec3,
}

fn dyn_pos(time_ms: f64) -> Dyn {
    let t = time_ms * 0.0004;
    Dyn {
        magenta: vec3(-2.9, (1.15 + 0.15 * (t * 2.3).sin()) as f32, (2.0 * t.sin()) as f32),
        lime: vec3(2.9, (1.15 + 0.15 * (t * 1.9).cos()) as f32, (-2.0 * (t * 0.8 + 1.0).sin()) as f32),
        cube: vec3((1.6 * (t * 0.7).cos()) as f32, (1.75 + 0.2 * (t * 1.3).sin()) as f32, (0.6 + 1.0 * (t * 0.7).sin()) as f32),
    }
}

fn sdf(p: Vec3) -> f32 {
    let (x, y, z) = (p.x, p.y, p.z);
    let mut d = -sd_box(vec3(x, y - 2.0, z), vec3(5.0, 2.0, 3.0));
    // reference strip: plinth + spheres (all share y,z, so the nearest-in-x sphere is the nearest)
    d = d.min(sd_box(vec3(x, y - 0.15, z - REF_Z), vec3(2.9, 0.15, 0.4)));
    // round half up (= floor(v + .5), same as the WGSL)
    let i = (((x - REF_X0) / REF_DX + 0.5).floor() as i32).clamp(0, REF_N - 1) as f32;
    d = d.min(sd_sphere(vec3(x - (REF_X0 + REF_DX * i), y - REF_Y, z - REF_Z), REF_R));
    // pedestals (6), mirrored left/right
    let ax = x.abs() - 3.8;
    for pz in [-1.6f32, 0.0, 1.6] {
        d = d.min(sd_box(vec3(ax, y - 0.3, z - pz), vec3(0.35, 0.3, 0.35)));
    }
    // left sculptures
    d = d.min(sd_sphere(vec3(x + 3.8, y - 0.95, z + 1.6), 0.35));
    d = d.min(sd_torus(vec3(x + 3.8, y - 0.72, z), 0.3, 0.12));
    d = d.min(sd_box(vec3(x + 3.8, y - 0.88, z - 1.6), Vec3::splat(0.28)));
    // right sculptures
    d = d.min(sd_torus(vec3(x - 3.8, z + 1.6, y - 1.0), 0.3, 0.1)); // vertical ring (xy plane)
    d = d.min(sd_box(vec3(x - 3.8, y - 0.83, z), vec3(0.4, 0.23, 0.18)));
    d = d.min(sd_sphere(vec3(x - 3.8, y - 0.95, z - 1.6), 0.35));
    d
}

const WGSL: &str = r#"
// ids: 0 room shell, 1 pedestals, 2 plinth, 10..16 reference spheres,
//      20 gold sphere r.1, 21 copper torus r.3, 22 steel box r.6,
//      23 steel ring r.15, 24 gold bar r.45, 25 copper sphere r.9,
//      30 orange emissive cube (cascade emitter), 31 magenta / 32 lime sphere lights (direct),
//      33 ceiling skylight strips, 34 front-wall panel (rectangle lights, regions of the shell)
// frame.params[0].xyz = magenta light, [1].xyz = lime light, [2].xyz = cube; frame.light_on = movers enabled
fn scene_static(p: vec3f) -> vec2f {
  var r = vec2f(-sd_box(p - vec3f(0., 2., 0.), vec3f(5., 2., 3.)), 0.);
  if (p.y > 3.9 && abs(p.z) < 1. && abs(p.x) > 1.5 && abs(p.x) < 4.) { r.y = 33.; }
  else if (p.z > 2.9 && abs(p.x) < 2.5 && p.y > .8 && p.y < 3.2) { r.y = 34.; }
  r = op_u(r, vec2f(sd_box(p - vec3f(0., .15, -1.50), vec3f(2.9, .15, .4)), 2.));
  let i = clamp(floor((p.x - (-2.40)) / 0.80 + .5), 0., 6.0);
  r = op_u(r, vec2f(sd_sphere(p - vec3f(-2.40 + 0.80 * i, 0.58, -1.50), 0.28), 10. + i));
  let q = vec3f(abs(p.x) - 3.8, p.y, p.z);
  r = op_u(r, vec2f(sd_box(q - vec3f(0., .3, -1.6), vec3f(.35, .3, .35)), 1.));
  r = op_u(r, vec2f(sd_box(q - vec3f(0., .3, 0.), vec3f(.35, .3, .35)), 1.));
  r = op_u(r, vec2f(sd_box(q - vec3f(0., .3, 1.6), vec3f(.35, .3, .35)), 1.));
  r = op_u(r, vec2f(sd_sphere(p - vec3f(-3.8, .95, -1.6), .35), 20.));
  r = op_u(r, vec2f(sd_torus(p - vec3f(-3.8, .72, 0.), .3, .12), 21.));
  r = op_u(r, vec2f(sd_box(p - vec3f(-3.8, .88, 1.6), vec3f(.28)), 22.));
  r = op_u(r, vec2f(sd_torus((p - vec3f(3.8, 1., -1.6)).xzy, .3, .1), 23.));
  r = op_u(r, vec2f(sd_box(p - vec3f(3.8, .83, 0.), vec3f(.4, .23, .18)), 24.));
  r = op_u(r, vec2f(sd_sphere(p - vec3f(3.8, .95, 1.6), .35), 25.));
  return r;
}
fn scene_dynamic(p: vec3f) -> vec2f {
  if (frame.light_on == 0u) { return vec2f(1e9, -1.); }
  var r = vec2f(sd_box(p - frame.params[2].xyz, vec3f(.16)), 30.);
  r = op_u(r, vec2f(sd_sphere(p - frame.params[0].xyz, .12), 31.));
  r = op_u(r, vec2f(sd_sphere(p - frame.params[1].xyz, .12), 32.));
  return r;
}
const GL_REF_ROUGH = array<f32, 7>(0.05, 0.10, 0.20, 0.30, 0.45, 0.65, 0.90);
const GL_GOLD = vec3f(1., .78, .34);
const GL_SKY = vec3f(1., .93, .8) * 4.;
const GL_PANEL = 2.5;
const GL_COPPER = vec3f(.95, .64, .54);
const GL_STEEL = vec3f(.56, .57, .58);
const GL_SILVER = vec3f(.95, .93, .88);
fn material(p: vec3f, id: f32) -> Material {
  var m = Material(vec3f(.8), vec3f(0.), 1., 0.);
  if (id < .5) {
    if (p.y < .03) {                     // semi-polished checker floor, 1 m tiles
      let c = mod_f(floor(p.x) + floor(p.z), 2.);
      m.alb = mix(vec3f(.32, .31, .30), vec3f(.55, .54, .52), c); m.rough = .3;
    } else if (p.y > 3.97) {             // ceiling + two skylight strips
      m.alb = vec3f(.8);
    } else if (p.x < -4.97) { m.alb = vec3f(.10, .42, .42); }   // teal
    else if (p.x > 4.97) { m.alb = vec3f(.70, .45, .12); }      // ochre
    else if (p.z < -2.97) { m.alb = vec3f(.50, .08, .08); }     // deep red
    else {                                                      // front wall, big white panel
      m.alb = vec3f(.75, .74, .72);
    }
  }
  else if (id < 1.5) { m.alb = vec3f(.82); }
  else if (id < 2.5) { m.alb = vec3f(.06); m.rough = .8; }
  else if (id < 16.5) { var rr = GL_REF_ROUGH; m.alb = GL_SILVER; m.metal = 1.; m.rough = rr[clamp(i32(id - 10. + .5), 0, 6)]; }
  else if (id < 20.5) { m.alb = GL_GOLD;   m.metal = 1.; m.rough = .1; }
  else if (id < 21.5) { m.alb = GL_COPPER; m.metal = 1.; m.rough = .3; }
  else if (id < 22.5) { m.alb = GL_STEEL;  m.metal = 1.; m.rough = .6; }
  else if (id < 23.5) { m.alb = GL_STEEL;  m.metal = 1.; m.rough = .15; }
  else if (id < 24.5) { m.alb = GL_GOLD;   m.metal = 1.; m.rough = .45; }
  else if (id < 25.5) { m.alb = GL_COPPER; m.metal = 1.; m.rough = .9; }
  else if (id < 30.5) { m.alb = vec3f(0.); m.em = vec3f(1., .45, .1) * 6.; }
  else if (id < 31.5) { m.alb = vec3f(0.); m.em = vec3f(10., 1.5, 7.); }
  else if (id < 32.5) { m.alb = vec3f(0.); m.em = vec3f(3., 10., 1.5); }
  else if (id < 33.5) { m.alb = vec3f(.8); m.em = GL_SKY; }
  else                { m.alb = vec3f(.75, .74, .72); m.em = vec3f(GL_PANEL); }
  return m;
}
fn is_direct_light(id: f32) -> bool { return id > 30.5 && id < 34.5; }
fn sky(d: vec3f) -> vec3f { return vec3f(0.); }
"#;

fn bind(t: &SceneTime) -> SceneUniforms {
    let d = dyn_pos(t.time_ms);
    let mut u = SceneUniforms::default();
    u.params[0] = d.magenta.extend(0.0);
    u.params[1] = d.lime.extend(0.0);
    u.params[2] = d.cube.extend(0.0);
    // ceiling skylight strips (GL_SKY) and the front-wall panel (GL_PANEL)
    let sky = vec3(1.0, 0.93, 0.8) * 4.0;
    u.lights.rects.push(RectLight { corner: vec3(1.5, 4.0, -1.0), e1: vec3(2.5, 0.0, 0.0), e2: vec3(0.0, 0.0, 2.0), col: sky });
    u.lights.rects.push(RectLight { corner: vec3(-4.0, 4.0, -1.0), e1: vec3(2.5, 0.0, 0.0), e2: vec3(0.0, 0.0, 2.0), col: sky });
    u.lights.rects.push(RectLight { corner: vec3(-2.5, 0.8, 3.0), e1: vec3(0.0, 2.4, 0.0), e2: vec3(5.0, 0.0, 0.0), col: Vec3::splat(2.5) });
    if t.light_on {
        u.lights.spheres.push(SphereLight { pos: d.magenta, r: 0.12, col: vec3(10.0, 1.5, 7.0) });
        u.lights.spheres.push(SphereLight { pos: d.lime, r: 0.12, col: vec3(3.0, 10.0, 1.5) });
    }
    u
}

pub fn scene() -> Scene {
    Scene {
        key: "gallery",
        name: "Gallery (glossy/metal)",
        bounds: Bounds { min: vec3(-5.0, 0.0, -3.0), size: vec3(10.0, 4.0, 6.0) },
        probes: ProbeConfig { s0: 0.1, levels: 5, ..Default::default() },
        camera: CameraConfig { target: vec3(0.0, 0.65, -1.4), yaw: 0.0, pitch: 0.25, dist: 3.8, max_dist: Some(4.2), eye: None, bench: &[] },
        sdf,
        mesh: None,
        wgsl: WGSL,
        bind,
        sdf_voxel: None,
        movers: vec![],
    }
}
