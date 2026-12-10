//! GI showcase: closed room lit only by bounce. Three sphere lights sit on a shelf behind a lip along the top of
//! the back wall (a cove); they light only the ceiling and the strip of wall above the shelf, and every other
//! surface is lit by the ceiling's bounce. The light colour cycles white → red → white → blue (see gi_common), so
//! the whole room's tint follows it. Neutral room, so the tint is the light's.

use super::common::{sd_box, sd_sphere};
use super::gi_common::light_tint;
use super::*;
use bevy::math::vec3;

const LIGHT_Y: f32 = 2.4;
const LIGHT_Z: f32 = -2.25;
const LIGHT_R: f32 = 0.07;
const LIGHT_L: f32 = 260.0;

fn sdf(p: Vec3) -> f32 {
    let (x, y, z) = (p.x, p.y, p.z);
    let mut d = -sd_box(vec3(x, y - 1.5, z), vec3(3.0, 1.5, 2.5)); // closed room
    d = d.min(sd_box(vec3(x, y - 2.2, z + 2.2), vec3(3.0, 0.05, 0.3))); // shelf
    d = d.min(sd_box(vec3(x, y - 2.42, z + 1.94), vec3(3.0, 0.17, 0.04))); // lip
    d = d.min(sd_sphere(vec3(x + 1.6, y - 0.5, z + 0.6), 0.5)); // white sphere
    d = d.min(sd_box(vec3(x - 1.3, y - 0.6, z + 0.3), vec3(0.35, 0.6, 0.35))); // pedestal
    d = d.min(sd_sphere(vec3(x - 1.3, y - 1.45, z + 0.3), 0.25)); // silver sphere
    d = d.min(sd_box(vec3(x - 0.2, y - 0.2, z - 1.4), vec3(0.9, 0.2, 0.45))); // low bench
    d
}

const WGSL: &str = r#"
// ids: 0 room (neutral), 1 cove shelf + lip, 2 white objects, 3 silver sphere, 4.. sphere lights (direct)
// light colour/position from frame.light_pos_r / frame.light_col
fn scene_static(p: vec3f) -> vec2f {
  var r = vec2f(-sd_box(p - vec3f(0., 1.5, 0.), vec3f(3., 1.5, 2.5)), 0.);
  r = op_u(r, vec2f(min(sd_box(p - vec3f(0., 2.2, -2.2), vec3f(3., .05, .3)), sd_box(p - vec3f(0., 2.42, -1.94), vec3f(3., .17, .04))), 1.));
  r = op_u(r, vec2f(sd_sphere(p - vec3f(-1.6, .5, -.6), .5), 2.));
  r = op_u(r, vec2f(sd_box(p - vec3f(1.3, .6, -.3), vec3f(.35, .6, .35)), 2.));
  r = op_u(r, vec2f(sd_sphere(p - vec3f(1.3, 1.45, -.3), .25), 3.));
  r = op_u(r, vec2f(sd_box(p - vec3f(.2, .2, 1.4), vec3f(.9, .2, .45)), 2.));
  return r;
}
fn scene_dynamic(p: vec3f) -> vec2f {
  var r = vec2f(1e9, -1.);
  for (var i = 0u; i < MAX_LIGHTS; i++) {
    if (i >= frame.num_lights) { break; }
    r = op_u(r, vec2f(sd_sphere(p - frame.light_pos_r[i].xyz, frame.light_pos_r[i].w), 4. + f32(i)));
  }
  return r;
}
fn material(p: vec3f, id: f32) -> Material {
  var m = Material(vec3f(.8, .8, .78), vec3f(0.), 1., 0.);
  if (id < .5) {
    if (p.y < .01) { m.alb = vec3f(.5, .49, .47); m.rough = .7; }   // grey floor
  }
  else if (id < 1.5) { m.alb = vec3f(.8); }
  else if (id < 2.5) { m.alb = vec3f(.85); }
  else if (id < 3.5) { m.alb = vec3f(.92, .92, .94); m.rough = .2; m.metal = 1.; }
  else { m.alb = vec3f(0.); let i = u32(i32(id - 3.5)); m.em = frame.light_col[min(i, MAX_LIGHTS - 1u)].xyz; }
  return m;
}
fn is_direct_light(id: f32) -> bool { return id > 3.5; }
fn sky(d: vec3f) -> vec3f { return vec3f(0.); }
"#;

fn bind(t: &SceneTime) -> SceneUniforms {
    let col = light_tint(t, true) * LIGHT_L;
    let mut u = SceneUniforms::default();
    for x in [-2.0, 0.0, 2.0] {
        u.lights.spheres.push(SphereLight { pos: vec3(x, LIGHT_Y, LIGHT_Z), r: LIGHT_R, col });
    }
    u
}

pub fn scene() -> Scene {
    Scene {
        key: "gi-cove",
        name: "GI: cove (bounce only, colour cycling)",
        bounds: Bounds { min: vec3(-3.0625, -0.0625, -2.5625), size: vec3(6.125, 3.125, 5.125) },
        probes: ProbeConfig { s0: 0.0625, levels: 5, ..Default::default() },
        camera: CameraConfig { target: vec3(0.0, 1.3, -0.6), yaw: -0.35, pitch: 0.12, dist: 2.9, max_dist: Some(3.0), eye: None, bench: &[] },
        sdf,
        mesh: None,
        wgsl: WGSL,
        bind,
        sdf_bounds: None,
        sdf_voxel: None,
        movers: vec![],
    }
}
