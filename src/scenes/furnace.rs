//! White furnace test (a hidden scene: `--scene furnace`, for tools/qgate.py and tools/invariants.py). Every surface has albedo a and emission 2 (1 - a), so the radiance field must be uniform
//! (L = 2 with bounces, 2 - a without); any variation is error. a = 0.5 by default; `--furnace-albedo a` (live
//! setting `furnaceAlbedo`) raises it toward 1, where every bounce must lose energy for L to stay at 2 (energy.sh).

use super::common::{sd_box, sd_sphere};
use super::*;
use bevy::math::vec3;
use std::sync::atomic::{AtomicU32, Ordering};

/// surface albedo (f32 bits), see the header
static ALBEDO: AtomicU32 = AtomicU32::new(0x3f00_0000);
pub fn set_albedo(a: f32) {
    ALBEDO.store(a.clamp(0.0, 0.99).to_bits(), Ordering::Relaxed);
}

fn movers(time_ms: f64) -> (Vec3, Vec3) {
    let t = time_ms * 0.0007;
    let sph = vec3((0.9 * t.cos()) as f32, (2.4 + 0.2 * (1.7 * t).sin()) as f32, (0.9 * t.sin()) as f32);
    let bx = vec3(0.05, (1.1 - 0.85 * (0.8 * t).cos()) as f32, -0.4); // rises from the floor to y=2 and back
    (sph, bx)
}

fn sdf(p: Vec3) -> f32 {
    let (x, y, z) = (p.x, p.y, p.z);
    let mut d = -sd_box(vec3(x, y - 1.5, z), Vec3::splat(1.5)); // closed room
    d = d.min(sd_sphere(vec3(x - 0.6, y - 0.6, z - 0.5), 0.6)); // big sphere touching floor
    d = d.min(sd_box(vec3(x + 0.7, y - 0.5, z + 0.6), vec3(0.4, 0.5, 0.4))); // box
    d = d.min(sd_box(vec3(x + 0.9, y - 0.9, z - 0.6), vec3(0.6, 0.9, 0.025))); // thin wall (5 cm < s0)
    d = d.min(sd_box(vec3(x - 1.0, y - 1.2, z + 1.25), vec3(0.5, 1.2, 0.08))); // two slabs with a 4 cm slot
    d = d.min(sd_box(vec3(x - 1.0, y - 1.2, z + 1.05), vec3(0.5, 1.2, 0.08)));
    d = d.min(sd_sphere(vec3(x + 0.8, y - 1.55, z - 1.0), 0.3)); // rough metal sphere (floating)
    d
}

const WGSL: &str = r#"
// ids: 0 diffuse furnace material, 1 rough-metal furnace material
// frame.params[0].xyz = moving sphere, frame.params[1].xyz = moving box, frame.params[2].x = albedo;
// frame.light_on = movers enabled
fn scene_static(p: vec3f) -> vec2f {
  var r = vec2f(-sd_box(p - vec3f(0., 1.5, 0.), vec3f(1.5)), 0.);
  r = op_u(r, vec2f(sd_sphere(p - vec3f(.6, .6, .5), .6), 0.));
  r = op_u(r, vec2f(sd_box(p - vec3f(-.7, .5, -.6), vec3f(.4, .5, .4)), 0.));
  r = op_u(r, vec2f(sd_box(p - vec3f(-.9, .9, .6), vec3f(.6, .9, .025)), 0.));
  r = op_u(r, vec2f(sd_box(p - vec3f(1., 1.2, -1.25), vec3f(.5, 1.2, .08)), 0.));
  r = op_u(r, vec2f(sd_box(p - vec3f(1., 1.2, -1.05), vec3f(.5, 1.2, .08)), 0.));
  r = op_u(r, vec2f(sd_sphere(p - vec3f(-.8, 1.55, 1.), .3), 1.));
  return r;
}
fn scene_dynamic(p: vec3f) -> vec2f {
  if (frame.light_on == 0u) { return vec2f(1e9, -1.); }
  return op_u(vec2f(sd_sphere(p - frame.params[0].xyz, .25), 0.), vec2f(sd_box(p - frame.params[1].xyz, vec3f(.25)), 0.));
}
fn material(p: vec3f, id: f32) -> Material {
  let a = frame.params[2].x;
  var m = Material(vec3f(a), vec3f(2. * (1. - a)), 1., 0., 0., 0., 0.);
  if (id > .5) { m.rough = .35; m.metal = 1.; }
  return m;
}
fn is_direct_light(id: f32) -> bool { return false; }
fn sky(d: vec3f, w: f32) -> vec3f { return vec3f(0.); }
"#;

fn bind(t: &SceneTime) -> SceneUniforms {
    let (sph, bx) = movers(t.time_ms);
    let mut u = SceneUniforms::default();
    u.params[0] = sph.extend(0.0);
    u.params[1] = bx.extend(0.0);
    u.params[2].x = f32::from_bits(ALBEDO.load(Ordering::Relaxed));
    u
}

pub fn scene() -> Scene {
    Scene {
        key: "furnace",
        name: "White furnace",
        bounds: Bounds { min: vec3(-1.5625, -0.0625, -1.5625), size: vec3(3.125, 3.125, 3.125) },
        probes: ProbeConfig::default(),
        camera: CameraConfig { target: vec3(0.0, 1.2, 0.0), yaw: 0.6, pitch: 0.15, dist: 1.3, max_dist: Some(1.6), eye: None, bench: &[], yfov: 70f32.to_radians(), room: None },
        sdf,
        mesh: None,
        wgsl: WGSL,
        bind,
        movers: vec![],
        exposure: 1.2,
        direct_ids: vec![],
        emitters: vec![],
        file: None,
        lights: 0,
        sky: None,
    }
}
