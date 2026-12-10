//! GI showcase: three rooms in one solid block, where indirect light is the point. Each has a camera preset
//! (`room=cove|reflector|leak`, I key, "Room" in the web panel; see `camera_presets` in mod.rs).
//!
//! - **cove** (-x, +z): fully closed. Three sphere lights on a shelf behind a lip at the top of the back
//!   wall light only the ceiling; everything else is lit by the ceiling's bounce. The light colour cycles
//!   white → red → white → blue, so the whole room's tint follows it.
//! - **reflector** (+x, +z): closed apart from a small roof slot. The sunbeam through it lands on a tilted
//!   orange card that turns about the vertical (a mover), so its bounce sweeps round the white walls.
//! - **leak** (-z): two rooms sharing a wall. Sun through the west room's skylight lands on its red floor and
//!   orange walls; the east room has no direct light and is fed only through a doorway and a slit. A sliding door
//!   (a mover) closes and reopens the doorway.
//!
//! The rooms are cavities in one solid block, 4 m apart. Thinner walls leak light between rooms: an interval
//! that starts inside solid counts as a hit there, and the hit is shaded at the nearest surface (hit.wgsl
//! shade_hit), which in a wall thinner than twice the interval start can be the neighbouring room's. Cascade 3
//! starts 1.92 m out, so the walls are over 3.84 m thick. (Cascade 4, from 7.7 m, can reach the other rooms; no
//! leak from it is visible, and with 4 levels the card shows a dark band.)
//! For the same reason the roof top is black: interval starts inside the roof slab or high in the walls are
//! nearer the sunlit roof top than any ceiling, and would bring sunlight into every room.
//! Only the slot and the skylight open to the sky above the 0.2 m roof. One sun serves both openings: the slot is
//! offset so the slanted beam lands on the card.
//! Animation: see gi_common (`light`, `freeze`, `--gi-speed`, `--gi-color`).

use super::common::{sd_box, sd_capsule, sd_sphere};
use super::gi_common::{hold_ramp, light_tint, phase_s};
use super::*;
use bevy::math::{vec3, Mat3};

/// Room origins (each room keeps the local layout of its standalone version).
const OC: Vec3 = vec3(-5.0, 0.0, 4.5); // cove: interior ±3 × ±2.5
const OR: Vec3 = vec3(4.5, 0.0, 4.5); // reflector: interior ±2.5 × ±2.5
const OL: Vec3 = vec3(-0.5, 0.0, -4.0); // leak: interior ±4 × ±2, shared wall at local x = 0

const SUN_DIR: Vec3 = vec3(0.35, 0.9, 0.15); // normalized in bind
const SUN: f32 = 36.0;

// cove lights (local)
const LIGHT_Y: f32 = 2.4;
const LIGHT_Z: f32 = -2.25;
const LIGHT_R: f32 = 0.07;
const LIGHT_L: f32 = 260.0;

// reflector card (local centre); the roof slot is offset along the sun so the beam lands on it
const CARD_C: Vec3 = vec3(0.0, 0.95, 0.0);
const CARD_H: Vec3 = vec3(0.6, 0.02, 0.6);
const TILT: f32 = 0.785;
const SLOT_C: Vec3 = vec3(0.836, 3.1, 0.36);
const SLOT_H: Vec3 = vec3(0.32, 0.3, 0.3);

const DOOR_H: Vec3 = vec3(0.04, 1.1, 0.5);

pub const PRESETS: &[(&str, CameraConfig)] = &[
    ("cove", CameraConfig { target: vec3(-5.0, 1.3, 3.9), yaw: -0.35, pitch: 0.12, dist: 2.9, max_dist: Some(3.0), eye: None, bench: &[] }),
    ("reflector", CameraConfig { target: vec3(4.5, 1.1, 4.5), yaw: 0.6, pitch: 0.22, dist: 2.85, max_dist: Some(3.0), eye: None, bench: &[] }),
    ("leak", CameraConfig { target: vec3(-0.7, 1.0, -3.8), yaw: 1.947, pitch: 0.146, dist: 4.13, max_dist: Some(4.3), eye: None, bench: &[] }),
];

/// World-from-local rotation of the card: tilted about x, then turned about y.
fn card_rot(t: &SceneTime) -> Mat3 {
    Mat3::from_rotation_y((phase_s(t) * 0.5) as f32) * Mat3::from_rotation_x(TILT)
}

/// Door centre (world): open at rest; closes after 3 s, 2 s slides, 3 s holds.
fn door_pos(t: &SceneTime) -> Vec3 {
    OL + vec3(0.16, 1.1, 1.45 - hold_ramp(phase_s(t), 3.0, 2.0))
}

fn sdf(p: Vec3) -> f32 {
    let c = p - OC;
    let r = p - OR;
    let l = p - OL;
    let y15 = vec3(0.0, 1.5, 0.0);
    // solid block with three room cavities; open sky above the roof (y > 3.2)
    let air = sd_box(c - y15, vec3(3.0, 1.5, 2.5)).min(sd_box(r - y15, vec3(2.5, 1.5, 2.5))).min(sd_box(l - y15, vec3(4.0, 1.5, 2.0)));
    let mut d = (-air).max(p.y - 3.2);
    d = d.max(-sd_box(r - SLOT_C, SLOT_H)); // reflector roof slot
    d = d.max(-sd_box(l - vec3(-2.4, 3.1, -0.2), vec3(0.6, 0.3, 0.6))); // leak skylight
    // cove: shelf + lip, objects
    d = d.min(sd_box(c - vec3(0.0, 2.2, -2.2), vec3(3.0, 0.05, 0.3)));
    d = d.min(sd_box(c - vec3(0.0, 2.42, -1.94), vec3(3.0, 0.17, 0.04)));
    d = d.min(sd_sphere(c - vec3(-1.6, 0.5, -0.6), 0.5));
    d = d.min(sd_box(c - vec3(1.3, 0.6, -0.3), vec3(0.35, 0.6, 0.35)));
    d = d.min(sd_sphere(c - vec3(1.3, 1.45, -0.3), 0.25));
    d = d.min(sd_box(c - vec3(0.2, 0.2, 1.4), vec3(0.9, 0.2, 0.45)));
    // reflector: stand, objects
    d = d.min(sd_capsule(r, Vec3::ZERO, vec3(0.0, 0.9, 0.0), 0.03));
    d = d.min(sd_box(r - vec3(0.0, 0.02, 0.0), vec3(0.25, 0.02, 0.25)));
    d = d.min(sd_sphere(r - vec3(1.4, 0.4, 1.3), 0.4));
    d = d.min(sd_box(r - vec3(-1.5, 0.5, -1.3), vec3(0.4, 0.5, 0.4)));
    // leak: shared wall with doorway and slit, objects
    let mut w = sd_box(l - y15, vec3(0.1, 1.5, 2.0));
    w = w.max(-sd_box(l - vec3(0.0, 1.05, 0.45), vec3(0.3, 1.05, 0.45)));
    w = w.max(-sd_box(l - vec3(0.0, 1.4, -1.3), vec3(0.3, 0.9, 0.1)));
    d = d.min(w);
    d = d.min(sd_sphere(l - vec3(1.4, 0.45, 0.9), 0.45));
    d = d.min(sd_box(l - vec3(3.0, 0.5, 1.4), vec3(0.4, 0.5, 0.4)));
    d
}

const WGSL: &str = r#"
// ids: 0 shell (coloured by room), 1 cove shelf/lip, 2 white objects, 3 silver sphere, 4 stand, 5 orange card (mover),
//      6 sliding door (mover), 7.. cove sphere lights (direct)
// frame.params[0].xyz = card centre, [1..3].xyz = card world-from-local columns, [4].xyz = door centre
const GS_OC = vec3f(-5., 0., 4.5);
const GS_OR = vec3f(4.5, 0., 4.5);
const GS_OL = vec3f(-.5, 0., -4.);
fn scene_static(p: vec3f) -> vec2f {
  let c = p - GS_OC; let r = p - GS_OR; let l = p - GS_OL; let y15 = vec3f(0., 1.5, 0.);
  let air = min(min(sd_box(c - y15, vec3f(3., 1.5, 2.5)), sd_box(r - y15, vec3f(2.5, 1.5, 2.5))), sd_box(l - y15, vec3f(4., 1.5, 2.)));
  var d = max(-air, p.y - 3.2);
  d = max(d, -sd_box(r - vec3f(.836, 3.1, .36), vec3f(.32, .3, .3)));
  d = max(d, -sd_box(l - vec3f(-2.4, 3.1, -.2), vec3f(.6, .3, .6)));
  var w = sd_box(l - y15, vec3f(.1, 1.5, 2.));
  w = max(w, -sd_box(l - vec3f(0., 1.05, .45), vec3f(.3, 1.05, .45)));
  w = max(w, -sd_box(l - vec3f(0., 1.4, -1.3), vec3f(.3, .9, .1)));
  var res = vec2f(min(d, w), 0.);
  res = op_u(res, vec2f(min(sd_box(c - vec3f(0., 2.2, -2.2), vec3f(3., .05, .3)), sd_box(c - vec3f(0., 2.42, -1.94), vec3f(3., .17, .04))), 1.));
  var wo = min(sd_sphere(c - vec3f(-1.6, .5, -.6), .5), sd_box(c - vec3f(1.3, .6, -.3), vec3f(.35, .6, .35)));
  wo = min(wo, sd_box(c - vec3f(.2, .2, 1.4), vec3f(.9, .2, .45)));
  wo = min(wo, min(sd_sphere(r - vec3f(1.4, .4, 1.3), .4), sd_box(r - vec3f(-1.5, .5, -1.3), vec3f(.4, .5, .4))));
  wo = min(wo, min(sd_sphere(l - vec3f(1.4, .45, .9), .45), sd_box(l - vec3f(3., .5, 1.4), vec3f(.4, .5, .4))));
  res = op_u(res, vec2f(wo, 2.));
  res = op_u(res, vec2f(sd_sphere(c - vec3f(1.3, 1.45, -.3), .25), 3.));
  res = op_u(res, vec2f(min(sd_capsule(r, vec3f(0.), vec3f(0., .9, 0.), .03), sd_box(r - vec3f(0., .02, 0.), vec3f(.25, .02, .25))), 4.));
  return res;
}
fn scene_dynamic(p: vec3f) -> vec2f {
  let q = p - frame.params[0].xyz;
  let cl = vec3f(dot(q, frame.params[1].xyz), dot(q, frame.params[2].xyz), dot(q, frame.params[3].xyz));
  var r = vec2f(sd_box(cl, vec3f(.6, .02, .6)), 5.);
  r = op_u(r, vec2f(sd_box(p - frame.params[4].xyz, vec3f(.04, 1.1, .5)), 6.));
  for (var i = 0u; i < MAX_LIGHTS; i++) {
    if (i >= frame.num_lights) { break; }
    r = op_u(r, vec2f(sd_sphere(p - frame.light_pos_r[i].xyz, frame.light_pos_r[i].w), 7. + f32(i)));
  }
  return r;
}
fn material(p: vec3f, id: f32) -> Material {
  var m = Material(vec3f(.82, .82, .8), vec3f(0.), 1., 0.);
  if (id < .5) {
    if (p.y > 3.15) { m.alb = vec3f(0.); }                             // roof top: black (see header)
    else if (p.z < 0.) {                                                     // leak
      let l = p - GS_OL;
      if (l.x < -.05) {                                                 // sunlit west room
        if (l.y < .01) { m.alb = vec3f(.75, .07, .04); }                // red floor
        else if (l.y > 2.99) { m.alb = vec3f(.85); }
        else { m.alb = vec3f(.9, .55, .15); }                           // orange walls
      } else if (l.y < .01) { m.alb = vec3f(.55, .54, .52); }           // dark room: grey floor, white walls
    }
    else if (p.x < 0.) { if (p.y < .01) { m.alb = vec3f(.5, .49, .47); m.rough = .7; } }   // cove: grey floor
    else if (p.y < .01) { m.alb = vec3f(.3, .29, .28); }                // reflector: dark grey floor
  }
  else if (id < 1.5) { m.alb = vec3f(.8); }
  else if (id < 2.5) { m.alb = vec3f(.85); }
  else if (id < 3.5) { m.alb = vec3f(.92, .92, .94); m.rough = .2; m.metal = 1.; }
  else if (id < 4.5) { m.alb = vec3f(.3); m.rough = .4; m.metal = 1.; }
  else if (id < 5.5) { m.alb = vec3f(.95, .38, .04); }
  else if (id < 6.5) { m.alb = vec3f(.7, .68, .65); }
  else { m.alb = vec3f(0.); let i = u32(i32(id - 6.5)); m.em = frame.light_col[min(i, MAX_LIGHTS - 1u)].xyz; }
  return m;
}
fn is_direct_light(id: f32) -> bool { return id > 6.5; }
// dim sky, so the reflector's slot adds little besides the sunbeam
fn sky(d: vec3f) -> vec3f { return select(vec3f(.04, .05, .08), vec3f(.02), d.y < 0.); }
"#;

fn bind(t: &SceneTime) -> SceneUniforms {
    let mut u = SceneUniforms::default();
    let r = card_rot(t);
    u.params[0] = (OR + CARD_C).extend(0.0);
    u.params[1] = r.x_axis.extend(0.0);
    u.params[2] = r.y_axis.extend(0.0);
    u.params[3] = r.z_axis.extend(0.0);
    u.params[4] = door_pos(t).extend(0.0);
    u.lights.sun_dir = SUN_DIR.normalize();
    u.lights.sun_col = light_tint(t, false) * SUN;
    let col = light_tint(t, true) * LIGHT_L;
    for x in [-2.0, 0.0, 2.0] {
        u.lights.spheres.push(SphereLight { pos: OC + vec3(x, LIGHT_Y, LIGHT_Z), r: LIGHT_R, col });
    }
    u
}

const BMIN: Vec3 = vec3(-8.0625, -0.0625, -6.0625);
const BSIZE: Vec3 = vec3(15.125, 3.125, 13.125);
/// SDF voxel: the standalone gi-leak's (8.125 m / 160). With 0.04 or 0.045 m the leak room's bounce diverges to
/// white within ~150 frames (renderer issue, reported; reproduced in the standalone gi-leak by changing only VOX).
const VOX: f32 = 8.125 / 160.0;

pub fn scene() -> Scene {
    Scene {
        key: "gi-showcase",
        name: "GI showcase (cove / reflector / leak rooms)",
        bounds: Bounds { min: BMIN, size: BSIZE },
        probes: ProbeConfig { s0: 0.0625, levels: 5, ..Default::default() },
        camera: PRESETS[0].1,
        sdf,
        mesh: None,
        wgsl: WGSL,
        bind,
        // bake past the block (12 voxels a side) so the slot and skylight open to the sky
        sdf_bounds: Some(Bounds { min: BMIN - Vec3::splat(12.0 * VOX), size: BSIZE + Vec3::splat(24.0 * VOX) }),
        sdf_voxel: Some(VOX),
        movers: vec![
            MoverDef {
                name: "orange card",
                mat: 5.0,
                bounds: Some(Bounds { min: -CARD_H, size: CARD_H * 2.0 }),
                sdf: Some(|p| sd_box(p, CARD_H)),
                pose: |t| Pose { pos: OR + CARD_C, rot: card_rot(t), on: true },
                s0: Some(0.0625),
                offset: None,
                mesh: None,
            },
            MoverDef {
                name: "sliding door",
                mat: 6.0,
                bounds: Some(Bounds { min: -DOOR_H, size: DOOR_H * 2.0 }),
                sdf: Some(|p| sd_box(p, DOOR_H)),
                pose: |t| Pose::at(door_pos(t), true),
                s0: Some(0.0625),
                offset: None,
                mesh: None,
            },
        ],
    }
}
