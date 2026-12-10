//! Port of proto/scenes/window-room.js: dark room lit only by sun + sky through a window; red rug, yellow wall,
//! a white ball sliding through the sunbeam (light_on), rough copper sphere and steel cabinet.

use super::common::{sd_box, sd_sphere};
use super::*;
use bevy::math::vec3;

fn sun() -> Vec3 {
    vec3(1.0, 0.75, 0.25).normalize()
}

fn ball_pos(time_ms: f64) -> Vec3 {
    let t = time_ms * 0.0005;
    vec3(1.2, 0.62, (-0.4 + 1.7 * t.sin()) as f32)
}

fn sdf(p: Vec3) -> f32 {
    let (x, y, z) = (p.x, p.y, p.z);
    let mut d = sd_box(vec3(x, y - 1.5, z), vec3(3.3, 1.8, 2.8)).max(-sd_box(vec3(x, y - 1.5, z), vec3(3.0, 1.5, 2.5))); // shell
    d = d.max(-sd_box(vec3(x - 3.15, y - 1.6, z), vec3(0.3, 0.6, 1.0))); // window hole
    d = d.min(sd_box(vec3(x - 3.15, y - 1.6, z), vec3(0.15, 0.6, 0.04))); // mullion
    d = d.min(sd_box(vec3(x - 3.15, y - 1.6, z), vec3(0.15, 0.03, 1.0))); // transom
    d = d.min(sd_box(vec3(x - 1.0, y - 0.01, z + 0.4), vec3(1.1, 0.01, 1.2))); // red rug
    d = d.min(sd_box(vec3(x + 1.6, y - 0.375, z - 1.4), vec3(0.5, 0.375, 0.5))); // white table
    d = d.min(sd_sphere(vec3(x + 1.6, y - 1.05, z - 1.4), 0.3)); // copper sphere
    d = d.min(sd_box(vec3(x + 2.5, y - 0.9, z + 1.6), vec3(0.3, 0.9, 0.5))); // steel cabinet
    d = d.min(sd_box(vec3(x + 2.55, y - 0.45, z - 0.2), vec3(0.4, 0.45, 1.1))); // sofa block
    d
}

const WGSL: &str = r#"
// ids: 0 room, 1 white furniture, 2 rug, 3 copper, 4 steel, 5 moving white ball, 6 window frame
// frame.params[0].xyz = ball position; frame.light_on = ball enabled
fn scene_static(p: vec3f) -> vec2f {
  var s = max(sd_box(p - vec3f(0., 1.5, 0.), vec3f(3.3, 1.8, 2.8)), -sd_box(p - vec3f(0., 1.5, 0.), vec3f(3., 1.5, 2.5)));
  s = max(s, -sd_box(p - vec3f(3.15, 1.6, 0.), vec3f(.3, .6, 1.)));
  var r = vec2f(s, 0.);
  r = op_u(r, vec2f(min(sd_box(p - vec3f(3.15, 1.6, 0.), vec3f(.15, .6, .04)), sd_box(p - vec3f(3.15, 1.6, 0.), vec3f(.15, .03, 1.))), 6.));
  r = op_u(r, vec2f(sd_box(p - vec3f(1., .01, -.4), vec3f(1.1, .01, 1.2)), 2.));
  r = op_u(r, vec2f(sd_box(p - vec3f(-1.6, .375, 1.4), vec3f(.5, .375, .5)), 1.));
  r = op_u(r, vec2f(sd_sphere(p - vec3f(-1.6, 1.05, 1.4), .3), 3.));
  r = op_u(r, vec2f(sd_box(p - vec3f(-2.5, .9, -1.6), vec3f(.3, .9, .5)), 4.));
  r = op_u(r, vec2f(sd_box(p - vec3f(-2.55, .45, .2), vec3f(.4, .45, 1.1)), 1.));
  return r;
}
fn scene_dynamic(p: vec3f) -> vec2f {
  if (frame.light_on != 0u) { return vec2f(sd_sphere(p - frame.params[0].xyz, .35), 5.); }
  return vec2f(1e9, -1.);
}
fn material(p: vec3f, id: f32) -> Material {
  var m = Material(vec3f(.75), vec3f(0.), 1., 0.);
  if (id < .5) {
    if (p.z < -2.49) { m.alb = vec3f(.85, .68, .08); }        // yellow wall
    else if (p.y < .01) { m.alb = vec3f(.45, .32, .2); }      // wooden floor
    else if (p.y > 2.99) { m.alb = vec3f(.85); }              // white ceiling
  }
  else if (id < 1.5) { m.alb = vec3f(.8); }
  else if (id < 2.5) { m.alb = vec3f(.8, .04, .03); }         // red rug
  else if (id < 3.5) { m.alb = vec3f(.95, .64, .54); m.rough = .25; m.metal = 1.; }
  else if (id < 4.5) { m.alb = vec3f(.62, .62, .64); m.rough = .45; m.metal = 1.; }
  else if (id < 5.5) { m.alb = vec3f(.9); }
  else { m.alb = vec3f(.3, .25, .2); }
  return m;
}
fn is_direct_light(id: f32) -> bool { return false; }
fn sky(d: vec3f) -> vec3f {
  if (d.y < 0.) { return vec3f(.32, .3, .25); }               // sunlit ground outside (stand-in)
  return mix(vec3f(.75, .85, 1.) * 1.2, vec3f(.25, .45, .95), sqrt(d.y));
}
"#;

fn bind(t: &SceneTime) -> SceneUniforms {
    let mut u = SceneUniforms::default();
    u.params[0] = ball_pos(t.time_ms).extend(0.0);
    u.lights.sun_dir = sun();
    u.lights.sun_col = vec3(8.0, 7.2, 6.0);
    u
}

pub fn scene() -> Scene {
    Scene {
        key: "window-room",
        name: "Window room (sun + sky only)",
        bounds: Bounds { min: vec3(-3.0625, -0.0625, -2.5625), size: vec3(6.125, 3.125, 5.125) },
        probes: ProbeConfig { s0: 0.0625, levels: 5, ..Default::default() },
        camera: CameraConfig { target: vec3(0.8, 0.9, -0.6), yaw: -1.13, pitch: 0.28, dist: 3.9, max_dist: Some(4.2), eye: None, bench: &[] },
        sdf,
        mesh: None,
        wgsl: WGSL,
        bind,
        // proto a730f5a: walls reach |x| 3.3; bounds grown by 12 voxels a side (same voxel and grid alignment)
        sdf_bounds: Some(Bounds { min: vec3(-3.521875, -0.521875, -3.021875), size: vec3(7.04375, 4.04375, 6.04375) }),
        sdf_voxel: Some(6.125 / 160.0),
        movers: vec![MoverDef {
            name: "white ball",
            mat: 5.0,
            bounds: Some(Bounds { min: Vec3::splat(-0.35), size: Vec3::splat(0.7) }),
            sdf: Some(|p| sd_sphere(p, 0.35)),
            pose: |t| Pose::at(ball_pos(t.time_ms), t.light_on),
            s0: None,
            offset: None,
            mesh: None,
        }],
    }
}
