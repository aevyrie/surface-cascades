//! Cornell box, ceiling area light (a rectangle light), short/tall rotated
//! blocks, rough gold sphere, and a blue sphere orbiting under the light (light_on).

use super::common::{sd_box, sd_sphere};
use super::*;
use bevy::math::vec3;

// Block rotation (0.3 rad about y). Literals shared verbatim with the WGSL.
const C: f32 = 0.955336489;
const S: f32 = 0.295520207;

fn orb_pos(time_ms: f64) -> Vec3 {
    let t = time_ms * 0.0006;
    vec3((0.6 * t.cos()) as f32, (1.45 + 0.08 * (t * 2.3).sin()) as f32, (0.6 * t.sin()) as f32)
}

fn sdf(p: Vec3) -> f32 {
    let (x, y, z) = (p.x, p.y, p.z);
    // open-front shell, 0.2 m thick
    let mut d = sd_box(vec3(x, y - 1.0, z), Vec3::splat(1.2)).max(-sd_box(vec3(x, y - 1.0, z - 0.5), vec3(1.0, 1.0, 1.5)));
    d = d.min(sd_box(vec3(x, y - 2.0, z), vec3(0.25, 0.01, 0.2))); // ceiling light
    let (qx, qz) = (x - 0.35, z - 0.35); // short block
    d = d.min(sd_box(vec3(C * qx + S * qz, y - 0.3, -S * qx + C * qz), Vec3::splat(0.3)));
    let (qx, qz) = (x + 0.35, z + 0.35); // tall block
    d = d.min(sd_box(vec3(C * qx - S * qz, y - 0.6, S * qx + C * qz), vec3(0.3, 0.6, 0.3)));
    d = d.min(sd_sphere(vec3(x - 0.35, y - 0.82, z - 0.35), 0.22)); // gold sphere
    d
}

const WGSL: &str = r#"
const CB_LIGHT: vec3f = vec3f(1., .85, .6) * 16.;
// ids: 0 walls, 1 blocks, 2 rough gold, 3 ceiling light, 4 blue orbiting sphere
// frame.params[0].xyz = orbiting sphere position; frame.light_on = orbiting sphere enabled
fn scene_static(p: vec3f) -> vec2f {
  var r = vec2f(max(sd_box(p - vec3f(0., 1., 0.), vec3f(1.2)), -sd_box(p - vec3f(0., 1., .5), vec3f(1., 1., 1.5))), 0.);
  r = op_u(r, vec2f(sd_box(p - vec3f(0., 2., 0.), vec3f(.25, .01, .2)), 3.));
  var q = p - vec3f(.35, 0., .35);
  r = op_u(r, vec2f(sd_box(vec3f(.955336489 * q.x + .295520207 * q.z, p.y - .3, -.295520207 * q.x + .955336489 * q.z), vec3f(.3)), 1.));
  q = p - vec3f(-.35, 0., -.35);
  r = op_u(r, vec2f(sd_box(vec3f(.955336489 * q.x - .295520207 * q.z, p.y - .6, .295520207 * q.x + .955336489 * q.z), vec3f(.3, .6, .3)), 1.));
  r = op_u(r, vec2f(sd_sphere(p - vec3f(.35, .82, .35), .22), 2.));
  return r;
}
fn scene_dynamic(p: vec3f) -> vec2f {
  if (frame.light_on != 0u) { return vec2f(sd_sphere(p - frame.params[0].xyz, .18), 4.); }
  return vec2f(1e9, -1.);
}
fn material(p: vec3f, id: f32) -> Material {
  var m = Material(vec3f(.725, .71, .68), vec3f(0.), 1., 0.);
  if (id < .5) {
    if (p.x < -.99) { m.alb = vec3f(.63, .065, .05); }
    else if (p.x > .99) { m.alb = vec3f(.14, .45, .091); }
  } else if (id < 2.5 && id > 1.5) { m.alb = vec3f(1., .78, .34); m.rough = .3; m.metal = 1.; }
  else if (id < 3.5 && id > 2.5) { m.alb = vec3f(.78); if (p.y < 1.995) { m.em = CB_LIGHT; } }   // emits from its underside
  else if (id > 3.5) { m.alb = vec3f(.05, .2, .85); }
  return m;
}
fn is_direct_light(id: f32) -> bool { return id > 2.5 && id < 3.5; }
fn sky(d: vec3f) -> vec3f { return vec3f(0.); }
"#;

fn bind(t: &SceneTime) -> SceneUniforms {
    let mut u = SceneUniforms::default();
    u.params[0] = orb_pos(t.time_ms).extend(0.0);
    // the ceiling light's underside (CB_LIGHT)
    u.lights.rects.push(RectLight { corner: vec3(-0.25, 1.99, -0.2), e1: vec3(0.5, 0.0, 0.0), e2: vec3(0.0, 0.0, 0.4), col: vec3(1.0, 0.85, 0.6) * 16.0 });
    u
}

pub fn scene() -> Scene {
    Scene {
        key: "cornell",
        name: "Cornell box",
        // the shell's extent (±1.2, y -0.2..2.2) and at least half a cell beyond it
        bounds: Bounds { min: vec3(-1.25, -0.25, -1.25), size: vec3(2.5, 2.5, 2.5) },
        probes: ProbeConfig { s0: 0.0625, levels: 5, ..Default::default() },
        camera: CameraConfig { target: vec3(0.0, 1.0, 0.0), yaw: 0.0, pitch: 0.0, dist: 3.4, max_dist: Some(5.0), eye: None, bench: &[] },
        sdf,
        mesh: None,
        wgsl: WGSL,
        bind,
        sdf_voxel: None,
        movers: vec![MoverDef {
            name: "blue sphere",
            mat: 4.0,
            bounds: Some(Bounds { min: Vec3::splat(-0.18), size: Vec3::splat(0.36) }),
            sdf: Some(|p| sd_sphere(p, 0.18)),
            pose: |t| Pose::at(orb_pos(t.time_ms), t.light_on),
            s0: None,
            offset: None,
            mesh: None,
        }],
    }
}
