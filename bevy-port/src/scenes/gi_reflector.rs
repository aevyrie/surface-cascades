//! GI showcase: a moving bounce surface. Closed white room with one small slot in the roof; a vertical sunbeam
//! comes through it (no sky: the sun is the only light) and lands entirely on a tilted orange card on a stand.
//! The card turns about the vertical, so its bounce lobe sweeps round the room: each wall in turn glows orange
//! while the rest stays dim. The card is a mover (object-space probes). Speed / colour / pause: see gi_common.

use super::common::{sd_box, sd_capsule, sd_sphere};
use super::gi_common::{light_tint, phase_s};
use super::*;
use bevy::math::{vec3, Mat3};

const CARD_C: Vec3 = vec3(0.0, 0.95, 0.0);
const CARD_H: Vec3 = vec3(0.6, 0.02, 0.6);
const TILT: f32 = 0.785; // 45°
const SUN: f32 = 60.0;

/// World-from-local rotation of the card: tilted about x, then turned about y.
fn card_rot(t: &SceneTime) -> Mat3 {
    let a = (phase_s(t) * 0.5) as f32;
    Mat3::from_rotation_y(a) * Mat3::from_rotation_x(TILT)
}

fn sdf(p: Vec3) -> f32 {
    let (x, y, z) = (p.x, p.y, p.z);
    let mut d = sd_box(vec3(x, y - 1.5, z), vec3(2.7, 1.7, 2.7)).max(-sd_box(vec3(x, y - 1.5, z), vec3(2.5, 1.5, 2.5))); // shell
    d = d.max(-sd_box(vec3(x, y - 3.1, z), vec3(0.28, 0.3, 0.28))); // roof slot
    d = d.min(sd_capsule(p, vec3(0.0, 0.0, 0.0), vec3(0.0, 0.9, 0.0), 0.03)); // stand
    d = d.min(sd_box(vec3(x, y - 0.02, z), vec3(0.25, 0.02, 0.25))); // stand base
    d = d.min(sd_sphere(vec3(x - 1.4, y - 0.4, z - 1.3), 0.4)); // white sphere
    d = d.min(sd_box(vec3(x + 1.5, y - 0.5, z + 1.3), vec3(0.4, 0.5, 0.4))); // white box
    d
}

const WGSL: &str = r#"
// ids: 0 room, 2 white objects, 3 stand, 4 orange card (mover)
// frame.params[0].xyz = card centre, frame.params[1..3].xyz = card world-from-local columns
fn scene_static(p: vec3f) -> vec2f {
  var s = max(sd_box(p - vec3f(0., 1.5, 0.), vec3f(2.7, 1.7, 2.7)), -sd_box(p - vec3f(0., 1.5, 0.), vec3f(2.5, 1.5, 2.5)));
  s = max(s, -sd_box(p - vec3f(0., 3.1, 0.), vec3f(.28, .3, .28)));
  var r = vec2f(s, 0.);
  r = op_u(r, vec2f(min(sd_capsule(p, vec3f(0.), vec3f(0., .9, 0.), .03), sd_box(p - vec3f(0., .02, 0.), vec3f(.25, .02, .25))), 3.));
  r = op_u(r, vec2f(sd_sphere(p - vec3f(1.4, .4, 1.3), .4), 2.));
  r = op_u(r, vec2f(sd_box(p - vec3f(-1.5, .5, -1.3), vec3f(.4, .5, .4)), 2.));
  return r;
}
fn scene_dynamic(p: vec3f) -> vec2f {
  let q = p - frame.params[0].xyz;
  let l = vec3f(dot(q, frame.params[1].xyz), dot(q, frame.params[2].xyz), dot(q, frame.params[3].xyz));
  return vec2f(sd_box(l, vec3f(.6, .02, .6)), 4.);
}
fn material(p: vec3f, id: f32) -> Material {
  var m = Material(vec3f(.82, .82, .8), vec3f(0.), 1., 0.);
  if (id < .5) { if (p.y < .01) { m.alb = vec3f(.3, .29, .28); } }   // dark grey floor
  else if (id < 2.5) { m.alb = vec3f(.85); }
  else if (id < 3.5) { m.alb = vec3f(.3); m.rough = .4; m.metal = 1.; }
  else { m.alb = vec3f(.95, .38, .04); }
  return m;
}
fn is_direct_light(id: f32) -> bool { return false; }
fn sky(d: vec3f) -> vec3f { return vec3f(0.); }
"#;

fn bind(t: &SceneTime) -> SceneUniforms {
    let r = card_rot(t);
    let mut u = SceneUniforms::default();
    u.params[0] = CARD_C.extend(0.0);
    u.params[1] = r.x_axis.extend(0.0);
    u.params[2] = r.y_axis.extend(0.0);
    u.params[3] = r.z_axis.extend(0.0);
    u.lights.sun_dir = vec3(0.0, 1.0, 0.0);
    u.lights.sun_col = light_tint(t, false) * SUN;
    u
}

const VOX: f32 = 5.125 / 160.0;

pub fn scene() -> Scene {
    Scene {
        key: "gi-reflector",
        name: "GI: reflector (moving bounce card)",
        bounds: Bounds { min: vec3(-2.5625, -0.0625, -2.5625), size: vec3(5.125, 3.125, 5.125) },
        probes: ProbeConfig { s0: 0.0625, levels: 5, ..Default::default() },
        camera: CameraConfig { target: vec3(0.0, 1.1, 0.0), yaw: 0.6, pitch: 0.22, dist: 2.85, max_dist: Some(3.0), eye: None, bench: &[] },
        sdf,
        mesh: None,
        wgsl: WGSL,
        bind,
        // bake past the shell (12 voxels a side) so the roof slot isn't sealed
        sdf_bounds: Some(Bounds { min: vec3(-2.5625, -0.0625, -2.5625) - Vec3::splat(12.0 * VOX), size: vec3(5.125, 3.125, 5.125) + Vec3::splat(24.0 * VOX) }),
        sdf_voxel: Some(VOX),
        movers: vec![MoverDef {
            name: "orange card",
            mat: 4.0,
            bounds: Some(Bounds { min: -CARD_H, size: CARD_H * 2.0 }),
            sdf: Some(|p| sd_box(p, CARD_H)),
            pose: |t| Pose { pos: CARD_C, rot: card_rot(t), on: true },
            s0: Some(0.0625),
            offset: None,
            mesh: None,
        }],
    }
}
