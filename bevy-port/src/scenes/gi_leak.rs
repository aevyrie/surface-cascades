//! GI showcase: light leaking into a dark room. Two closed rooms share a wall. The west room has a skylight; the
//! sun lands on its red floor and orange west wall, well away from the openings. The east room (white, where
//! the camera is) has no direct light at all: it is lit only by what leaks through a doorway and a narrow slit,
//! so it glows red-orange. A sliding door closes and opens the doorway; with it closed only the slit (and the
//! cracks round the door) feed the room. Speed / colour / pause: see gi_common (`gi-color` tints the sun).

use super::common::{sd_box, sd_sphere};
use super::gi_common::{hold_ramp, light_tint, phase_s};
use super::*;
use bevy::math::vec3;

const DOOR_H: Vec3 = vec3(0.04, 1.1, 0.5);

/// Door centre: open (z 1.45) at rest; closes after 3 s, 2 s ramps, 3 s holds.
fn door_pos(t: &SceneTime) -> Vec3 {
    vec3(0.16, 1.1, 1.45 - hold_ramp(phase_s(t), 3.0, 2.0))
}

fn sdf(p: Vec3) -> f32 {
    let (x, y, z) = (p.x, p.y, p.z);
    let mut d = sd_box(vec3(x, y - 1.5, z), vec3(4.2, 1.7, 2.2)).max(-sd_box(vec3(x, y - 1.5, z), vec3(4.0, 1.5, 2.0))); // shell
    d = d.max(-sd_box(vec3(x + 2.4, y - 3.1, z + 0.2), vec3(0.8, 0.3, 0.8))); // skylight
    let mut w = sd_box(vec3(x, y - 1.5, z), vec3(0.1, 1.5, 2.0)); // shared wall
    w = w.max(-sd_box(vec3(x, y - 1.05, z - 0.45), vec3(0.3, 1.05, 0.45))); // doorway
    w = w.max(-sd_box(vec3(x, y - 1.4, z + 1.3), vec3(0.3, 0.9, 0.1))); // slit
    d = d.min(w);
    d = d.min(sd_sphere(vec3(x - 1.4, y - 0.45, z - 0.9), 0.45)); // white sphere
    d = d.min(sd_box(vec3(x - 3.0, y - 0.5, z - 1.4), vec3(0.4, 0.5, 0.4))); // white box
    d
}

const WGSL: &str = r#"
// ids: 0 rooms (coloured by side), 1 white objects, 2 sliding door (mover)
// frame.params[0].xyz = door centre
fn scene_static(p: vec3f) -> vec2f {
  var d = max(sd_box(p - vec3f(0., 1.5, 0.), vec3f(4.2, 1.7, 2.2)), -sd_box(p - vec3f(0., 1.5, 0.), vec3f(4., 1.5, 2.)));
  d = max(d, -sd_box(p - vec3f(-2.4, 3.1, -.2), vec3f(.8, .3, .8)));
  var w = sd_box(p - vec3f(0., 1.5, 0.), vec3f(.1, 1.5, 2.));
  w = max(w, -sd_box(p - vec3f(0., 1.05, .45), vec3f(.3, 1.05, .45)));
  w = max(w, -sd_box(p - vec3f(0., 1.4, -1.3), vec3f(.3, .9, .1)));
  var r = vec2f(min(d, w), 0.);
  r = op_u(r, vec2f(min(sd_sphere(p - vec3f(1.4, .45, .9), .45), sd_box(p - vec3f(3., .5, 1.4), vec3f(.4, .5, .4))), 1.));
  return r;
}
fn scene_dynamic(p: vec3f) -> vec2f {
  return vec2f(sd_box(p - frame.params[0].xyz, vec3f(.04, 1.1, .5)), 2.);
}
fn material(p: vec3f, id: f32) -> Material {
  var m = Material(vec3f(.82, .82, .8), vec3f(0.), 1., 0.);
  if (id < .5) {
    if (p.x < -.05) {                                                   // sunlit west room
      if (p.y < .01) { m.alb = vec3f(.75, .07, .04); }                  // red floor
      else if (p.y > 2.99) { m.alb = vec3f(.85); }
      else { m.alb = vec3f(.9, .55, .15); }                             // orange walls
    } else if (p.y < .01) { m.alb = vec3f(.55, .54, .52); }             // east room: grey floor, white walls
  }
  else if (id < 1.5) { m.alb = vec3f(.85); }
  else { m.alb = vec3f(.7, .68, .65); }
  return m;
}
fn is_direct_light(id: f32) -> bool { return false; }
fn sky(d: vec3f) -> vec3f {
  if (d.y < 0.) { return vec3f(.3, .28, .25); }
  return mix(vec3f(.75, .85, 1.) * 1.2, vec3f(.25, .45, .95), sqrt(d.y));
}
"#;

fn bind(t: &SceneTime) -> SceneUniforms {
    let mut u = SceneUniforms::default();
    u.params[0] = door_pos(t).extend(0.0);
    u.lights.sun_dir = vec3(0.35, 0.9, 0.15).normalize();
    u.lights.sun_col = light_tint(t, false) * 14.0;
    u
}

const VOX: f32 = 8.125 / 160.0;

pub fn scene() -> Scene {
    Scene {
        key: "gi-leak",
        name: "GI: leak (dark room fed through a door)",
        bounds: Bounds { min: vec3(-4.0625, -0.0625, -2.0625), size: vec3(8.125, 3.125, 4.125) },
        probes: ProbeConfig { s0: 0.0625, levels: 5, ..Default::default() },
        camera: CameraConfig { target: vec3(-0.2, 1.0, 0.2), yaw: 1.947, pitch: 0.146, dist: 4.13, max_dist: Some(4.3), eye: None, bench: &[] },
        sdf,
        mesh: None,
        wgsl: WGSL,
        bind,
        // bake past the shell (12 voxels a side) so the skylight isn't sealed; same voxel and grid alignment
        sdf_bounds: Some(Bounds {
            min: vec3(-4.0625, -0.0625, -2.0625) - Vec3::splat(12.0 * VOX),
            size: vec3(8.125, 3.125, 4.125) + Vec3::splat(24.0 * VOX),
        }),
        sdf_voxel: Some(VOX),
        movers: vec![MoverDef {
            name: "sliding door",
            mat: 2.0,
            bounds: Some(Bounds { min: -DOOR_H, size: DOOR_H * 2.0 }),
            sdf: Some(|p| sd_box(p, DOOR_H)),
            pose: |t| Pose::at(door_pos(t), true),
            s0: Some(0.0625),
            offset: None,
            mesh: None,
        }],
    }
}
