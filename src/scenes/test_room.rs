//! Closed room, ceiling light, moving orange light,
//! blue light behind a thin wall (leak test).

use super::common::{sd_box, sd_sphere};
use super::*;
use bevy::math::vec3;

fn light_pos(time_ms: f64) -> Vec3 {
    let t = (time_ms * 0.0005) as f32;
    vec3(1.3 * t.cos(), 2.0 + 0.3 * (t * 1.7).sin(), 1.3 * t.sin())
}

fn sdf(p: Vec3) -> f32 {
    let (x, y, z) = (p.x, p.y, p.z);
    let mut d = -sd_box(vec3(x, y - 1.5, z), vec3(2.0, 1.5, 2.0));
    d = d.min(sd_box(vec3(x + 0.8, y - 0.9, z + 0.6), vec3(0.4, 0.9, 0.4)));
    d = d.min(sd_box(vec3(x - 0.8, y - 0.4, z - 0.5), vec3(0.45, 0.4, 0.45)));
    d = d.min(sd_sphere(vec3(x - 0.8, y - 1.15, z - 0.5), 0.35));
    d = d.min(sd_box(vec3(x - 1.1, y - 0.9, z + 1.2), vec3(0.03, 0.9, 0.6)));
    d = d.min(sd_sphere(vec3(x - 1.55, y - 0.5, z + 1.2), 0.18));
    d
}

const WGSL: &str = r#"
const TR_CEIL: vec3f = vec3f(1., .95, .85) * 5.;
// ids: 0 room, 1 white objects, 2 thin wall, 3 blue emitter, 4 moving light, 5 rough gold sphere,
//      6 ceiling light (a rectangle light, region of the room shell)
// frame.params[0].xyz = moving light position
fn scene_static(p: vec3f) -> vec2f {
  var r = vec2f(-sd_box(p - vec3f(0., 1.5, 0.), vec3f(2., 1.5, 2.)), select(0., 6., p.y > 2.9 && abs(p.x) < .5 && abs(p.z) < .5));
  r = op_u(r, vec2f(sd_box(p - vec3f(-.8, .9, -.6), vec3f(.4, .9, .4)), 1.));
  r = op_u(r, vec2f(sd_box(p - vec3f(.8, .4, .5), vec3f(.45, .4, .45)), 1.));
  r = op_u(r, vec2f(sd_sphere(p - vec3f(.8, 1.15, .5), .35), 5.));
  r = op_u(r, vec2f(sd_box(p - vec3f(1.1, .9, -1.2), vec3f(.03, .9, .6)), 2.));
  r = op_u(r, vec2f(sd_sphere(p - vec3f(1.55, .5, -1.2), .18), 3.));
  return r;
}
fn scene_dynamic(p: vec3f) -> vec2f {
  if (frame.light_on != 0u) { return vec2f(sd_sphere(p - frame.params[0].xyz, .15), 4.); }
  return vec2f(1e9, -1.);
}
fn material(p: vec3f, id: f32) -> Material {
  var m = Material(vec3f(.75), vec3f(0.), 1., 0.);
  if (id < .5) {
    if (p.x < -1.97) { m.alb = vec3f(.75, .15, .12); }
    else if (p.x > 1.97) { m.alb = vec3f(.15, .6, .15); }
  } else if (id > 2.5 && id < 3.5) { m.alb = vec3f(0.); m.em = vec3f(.2, .5, 1.) * 8.; }
  else if (id > 3.5 && id < 4.5) { m.alb = vec3f(0.); m.em = vec3f(1., .55, .2) * 12.; }
  else if (id > 5.5) { m.em = TR_CEIL; }
  else if (id > 4.5) { m.alb = vec3f(1., .78, .34); m.rough = .35; m.metal = 1.; }
  return m;
}
fn is_direct_light(id: f32) -> bool { return (id > 3.5 && id < 4.5) || id > 5.5; }
fn sky(d: vec3f) -> vec3f { return vec3f(0.); }
"#;

fn bind(t: &SceneTime) -> SceneUniforms {
    let lp = light_pos(t.time_ms);
    let mut u = SceneUniforms::default();
    u.params[0] = lp.extend(0.0);
    // the ceiling light (TR_CEIL)
    u.lights.rects.push(RectLight { corner: vec3(-0.5, 3.0, -0.5), e1: vec3(1.0, 0.0, 0.0), e2: vec3(0.0, 0.0, 1.0), col: vec3(1.0, 0.95, 0.85) * 5.0 });
    if t.light_on {
        u.lights.spheres.push(SphereLight { pos: lp, r: 0.15, col: vec3(12.0, 6.6, 2.4) });
    }
    u
}

pub fn scene() -> Scene {
    Scene {
        key: "test-room",
        name: "Test room",
        bounds: Bounds { min: vec3(-2.0, 0.0, -2.0), size: vec3(4.0, 3.0, 4.0) },
        probes: ProbeConfig { s0: 0.0625, levels: 5, ..Default::default() },
        camera: CameraConfig { target: vec3(0.0, 1.2, 0.0), yaw: 0.35, pitch: 0.12, dist: 1.8, max_dist: None, eye: None, bench: &[] },
        sdf,
        mesh: None,
        wgsl: WGSL,
        bind,
        sdf_voxel: None,
        movers: vec![MoverDef {
            name: "orange light",
            mat: 4.0,
            bounds: None,
            sdf: None,
            pose: |t| Pose::at(light_pos(t.time_ms), t.light_on),
            s0: None,
            offset: None,
            mesh: None,
        }],
    }
}
