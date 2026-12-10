//! Port of proto/scenes/courtyard.js: mixed outdoor/indoor. Sunlit square, two-storey north wing with an
//! arcade and dark rooms, west wing with doorways and a skylight. Moving (light_on): red ball, yellow cart,
//! two sphere lights patrolling the dark rooms.

use super::common::{mod_f, sd_box, sd_sphere};
use super::*;
use bevy::math::vec3;

fn sun() -> Vec3 {
    vec3(0.35, 0.65, 0.67).normalize()
}

struct Movers {
    ball: Vec3,
    cart: Vec3,
    l1: Vec3,
    l2: Vec3,
}

fn movers(time_ms: f64) -> Movers {
    let t = time_ms * 0.0004;
    Movers {
        ball: vec3((2.0 + 4.5 * t.cos()) as f32, 0.7, (2.0 + 4.5 * t.sin()) as f32),
        cart: vec3((7.0 * (0.7 * t).sin()) as f32, 0.5, -5.2),
        l1: vec3(-7.5, 2.6, (4.0 + 4.0 * (0.6 * t).sin()) as f32),
        l2: vec3((6.0 * (0.5 * t).sin()) as f32, 2.3, -8.1),
    }
}

fn north(x: f32, y: f32, z: f32) -> f32 {
    let mut d = sd_box(vec3(x, y - 3.15, z + 7.0), vec3(10.0, 3.15, 3.0));
    d = d.max(-sd_box(vec3(x, y - 1.45, z + 8.1), vec3(9.7, 1.55, 1.6))); // ground room
    d = d.max(-sd_box(vec3(x, y - 4.65, z + 7.0), vec3(9.7, 1.35, 2.7))); // upper room
    d = d.max(-sd_box(vec3(x, y - 1.45, z + 4.85), vec3(9.7, 1.55, 1.35))); // arcade
    d = d.max(-(sd_box(vec3(mod_f(x + 2.5, 5.0) - 2.5, y - 1.05, z + 6.35), vec3(0.6, 1.15, 0.3)).max(x.abs() - 7.5))); // doors
    d = d.max(-(sd_box(vec3(mod_f(x + 1.0, 2.0) - 1.0, y - 4.6, z + 4.15), vec3(0.5, 0.7, 0.3)).max(x.abs() - 9.0))); // windows
    d
}

fn west(x: f32, y: f32, z: f32) -> f32 {
    let mut d = sd_box(vec3(x + 7.5, y - 2.0, z - 3.0), vec3(2.5, 2.0, 7.0));
    d = d.max(-sd_box(vec3(x + 7.5, y - 1.8, z - 3.0), vec3(2.2, 1.9, 6.7)));
    d = d.max(-(sd_box(vec3(x + 5.15, y - 1.2, mod_f(z + 2.0, 4.0) - 2.0), vec3(0.3, 1.3, 1.0)).max((z - 4.0).abs() - 5.0))); // doorways
    d = d.max(-sd_box(vec3(x + 7.5, y - 3.85, z - 6.0), vec3(1.0, 0.3, 1.0))); // skylight
    d
}

fn sdf(p: Vec3) -> f32 {
    let (x, y, z) = (p.x, p.y, p.z);
    let mut d = y; // ground
    d = d.min(north(x, y, z));
    d = d.min(sd_box(vec3(mod_f(x + 1.0, 2.0) - 1.0, y - 1.5, z + 4.3), vec3(0.2, 1.5, 0.2)).max(x.abs() - 9.0)); // columns
    d = d.min(west(x, y, z));
    d = d.min(sd_box(vec3(x - 2.0, y - 0.35, z - 2.0), vec3(1.2, 0.35, 1.2))); // fountain plinth
    d = d.min(sd_sphere(vec3(x - 2.0, y - 1.3, z - 2.0), 0.6)); // gold sphere
    d
}

const WGSL: &str = r#"
// ids: 0 ground, 1 wings, 2 plinth, 3 gold, 4 columns, 5 red ball, 6 yellow cart, 7/8 sphere lights
// frame.params[0].xyz = ball, frame.params[1].xyz = cart; frame.light_on = movers enabled.
// The sphere lights' geometry/emission read frame.light_pos_r / frame.light_col (= uLightPosR / uLightCol).
fn cy_north(p: vec3f) -> f32 {
  var d = sd_box(p - vec3f(0., 3.15, -7.), vec3f(10., 3.15, 3.));
  d = max(d, -sd_box(p - vec3f(0., 1.45, -8.1), vec3f(9.7, 1.55, 1.6)));
  d = max(d, -sd_box(p - vec3f(0., 4.65, -7.), vec3f(9.7, 1.35, 2.7)));
  d = max(d, -sd_box(p - vec3f(0., 1.45, -4.85), vec3f(9.7, 1.55, 1.35)));
  d = max(d, -max(sd_box(vec3f(mod_f(p.x + 2.5, 5.) - 2.5, p.y - 1.05, p.z + 6.35), vec3f(.6, 1.15, .3)), abs(p.x) - 7.5));
  d = max(d, -max(sd_box(vec3f(mod_f(p.x + 1., 2.) - 1., p.y - 4.6, p.z + 4.15), vec3f(.5, .7, .3)), abs(p.x) - 9.));
  return d;
}
fn cy_west(p: vec3f) -> f32 {
  var d = sd_box(p - vec3f(-7.5, 2., 3.), vec3f(2.5, 2., 7.));
  d = max(d, -sd_box(p - vec3f(-7.5, 1.8, 3.), vec3f(2.2, 1.9, 6.7)));
  d = max(d, -max(sd_box(vec3f(p.x + 5.15, p.y - 1.2, mod_f(p.z + 2., 4.) - 2.), vec3f(.3, 1.3, 1.)), abs(p.z - 4.) - 5.));
  d = max(d, -sd_box(p - vec3f(-7.5, 3.85, 6.), vec3f(1., .3, 1.)));
  return d;
}
fn scene_static(p: vec3f) -> vec2f {
  var r = vec2f(p.y, 0.);
  r = op_u(r, vec2f(min(cy_north(p), cy_west(p)), 1.));
  r = op_u(r, vec2f(max(sd_box(vec3f(mod_f(p.x + 1., 2.) - 1., p.y - 1.5, p.z + 4.3), vec3f(.2, 1.5, .2)), abs(p.x) - 9.), 4.));
  r = op_u(r, vec2f(sd_box(p - vec3f(2., .35, 2.), vec3f(1.2, .35, 1.2)), 2.));
  r = op_u(r, vec2f(sd_sphere(p - vec3f(2., 1.3, 2.), .6), 3.));
  return r;
}
fn scene_dynamic(p: vec3f) -> vec2f {
  if (frame.light_on == 0u) { return vec2f(1e9, -1.); }
  var r = vec2f(sd_sphere(p - frame.params[0].xyz, .7), 5.);
  r = op_u(r, vec2f(sd_box(p - frame.params[1].xyz, vec3f(.6, .5, .6)), 6.));
  for (var i = 0u; i < MAX_LIGHTS; i++) {
    if (i >= frame.num_lights) { break; }
    r = op_u(r, vec2f(sd_sphere(p - frame.light_pos_r[i].xyz, frame.light_pos_r[i].w), 7. + f32(i)));
  }
  return r;
}
fn material(p: vec3f, id: f32) -> Material {
  var m = Material(vec3f(.6, .58, .55), vec3f(0.), 1., 0.);
  if (id < .5) { if (p.z < -4. || p.x < -5.) { m.alb = vec3f(.65, .28, .15); } }   // terracotta indoors / arcade
  else if (id < 1.5) { m.alb = vec3f(.82, .74, .6); }                               // sandstone
  else if (id < 2.5) { m.alb = vec3f(.85); }
  else if (id < 3.5) { m.alb = vec3f(1., .78, .34); m.rough = .3; m.metal = 1.; }
  else if (id < 4.5) { m.alb = vec3f(.88, .87, .85); m.rough = .15; }               // polished marble
  else if (id < 5.5) { m.alb = vec3f(.8, .06, .04); }
  else if (id < 6.5) { m.alb = vec3f(.9, .72, .08); }
  else { m.alb = vec3f(0.); let i = u32(i32(id - 6.5)); m.em = frame.light_col[min(i, MAX_LIGHTS - 1u)].xyz; }
  return m;
}
fn is_direct_light(id: f32) -> bool { return id > 6.5; }
fn sky(d: vec3f) -> vec3f {
  if (d.y < 0.) { return vec3f(.3, .28, .25); }
  return mix(vec3f(.8, .88, 1.) * 1.3, vec3f(.3, .5, 1.), sqrt(d.y));
}
"#;

fn bind(t: &SceneTime) -> SceneUniforms {
    let m = movers(t.time_ms);
    let mut u = SceneUniforms::default();
    u.params[0] = m.ball.extend(0.0);
    u.params[1] = m.cart.extend(0.0);
    u.lights.sun_dir = sun();
    u.lights.sun_col = vec3(6.0, 5.6, 5.0);
    if t.light_on {
        u.lights.spheres.push(SphereLight { pos: m.l1, r: 0.15, col: vec3(40.0, 24.0, 10.0) });
        u.lights.spheres.push(SphereLight { pos: m.l2, r: 0.15, col: vec3(10.0, 18.0, 40.0) });
    }
    u
}

pub fn scene() -> Scene {
    Scene {
        key: "courtyard",
        name: "Courtyard (mixed indoor/outdoor)",
        bounds: Bounds { min: vec3(-10.0, -0.125, -10.0), size: vec3(20.0, 7.0, 20.0) },
        probes: ProbeConfig { s0: 0.125, levels: 5, ..Default::default() },
        camera: CameraConfig { target: vec3(-1.0, 1.5, -2.0), yaw: 0.75, pitch: 0.35, dist: 17.0, max_dist: Some(30.0), eye: None, bench: &[] },
        sdf,
        mesh: None,
        wgsl: WGSL,
        bind,
        sdf_bounds: None,
        sdf_voxel: None,
        movers: vec![
            MoverDef {
                name: "red ball",
                mat: 5.0,
                bounds: Some(Bounds { min: Vec3::splat(-0.7), size: Vec3::splat(1.4) }),
                sdf: Some(|p| sd_sphere(p, 0.7)),
                pose: |t| Pose::at(movers(t.time_ms).ball, t.light_on),
                s0: None,
                offset: None,
                mesh: None,
            },
            MoverDef {
                name: "yellow cart",
                mat: 6.0,
                bounds: Some(Bounds { min: vec3(-0.6, -0.5, -0.6), size: vec3(1.2, 1.0, 1.2) }),
                sdf: Some(|p| sd_box(p, vec3(0.6, 0.5, 0.6))),
                pose: |t| Pose::at(movers(t.time_ms).cart, t.light_on),
                s0: None,
                offset: None,
                mesh: None,
            },
        ],
    }
}
