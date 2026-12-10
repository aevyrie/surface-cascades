//! Port of proto/scenes/house.js: two-storey house interior. Multi-bounce through doorways, thin-wall leaks
//! (sealed closet should stay black), overhang/stairwell, a swinging door and a moving lamp (light_on).
//! Only room A sees the sun/sky.

use super::common::{mod_f, sd_box, sd_sphere};
use super::*;
use bevy::math::vec3;
use std::f64::consts::PI;

const RUN: f32 = 1.0 / 3.0;
const RISE: f32 = 0.25;
const NSTEP: i32 = 12;

fn door_angle(time_ms: f64, on: bool) -> f32 {
    if !on {
        return (PI / 2.0) as f32; // static: fully open
    }
    let c = 0.5 - 0.5 * (time_ms * 0.0006).cos();
    ((PI / 2.0) * c * c * (3.0 - 2.0 * c)) as f32
}

fn lamp_pos(time_ms: f64) -> Vec3 {
    let t = time_ms * 0.0005;
    vec3((8.5 + 0.9 * t.cos()) as f32, (4.6 + 0.3 * (t * 1.3).sin()) as f32, (3.2 + 1.5 * t.sin()) as f32)
}

fn stairs(x: f32, y: f32, z: f32) -> f32 {
    let bb = sd_box(vec3(x - 4.75, y - 1.5, z - 2.5), vec3(0.6, 1.5, 2.0));
    if bb > 0.3 {
        return bb;
    }
    let mut d = 1e9f32;
    for i in 0..NSTEP {
        let h = (i + 1) as f32 * RISE * 0.5;
        d = d.min(sd_box(vec3(x - 4.75, y - h, z - (0.5 + (i as f32 + 0.5) * RUN)), vec3(0.6, h, RUN * 0.5)));
    }
    d
}

fn sdf(p: Vec3) -> f32 {
    let (x, y, z) = (p.x, p.y, p.z);
    // outer shell with two south windows
    let mut d = sd_box(vec3(x - 5.0, y - 3.0, z - 3.0), vec3(5.25, 3.25, 3.25)).max(-sd_box(vec3(x - 5.0, y - 3.0, z - 3.0), vec3(5.0, 3.0, 3.0)));
    d = d.max(-sd_box(vec3(x - 2.0, y - 1.65, z + 0.1), vec3(1.2, 0.95, 0.4)));
    d = d.max(-sd_box(vec3(x - 2.0, y - 4.4, z + 0.1), vec3(1.2, 0.8, 0.4)));
    // floor slab with the double-height void over A and the stairwell
    let mut s = sd_box(vec3(x - 5.0, y - 3.0, z - 3.0), vec3(5.0, 0.1, 3.0));
    s = s.max(-sd_box(vec3(x - 1.95, y - 3.0, z - 1.75), vec3(1.95, 0.5, 1.75)));
    s = s.max(-sd_box(vec3(x - 4.8, y - 3.0, z - 2.3), vec3(0.7, 0.5, 2.2)));
    d = d.min(s);
    // interior walls (ground: y 0..3, upper: y 3..6), doorways cut out
    let mut w = sd_box(vec3(x - 4.0, y - 1.5, z - 3.0), vec3(0.1, 1.5, 3.0)).max(-sd_box(vec3(x - 4.0, y - 1.05, z - 4.5), vec3(0.3, 1.05, 0.5)));
    w = w.min(sd_box(vec3(x - 4.0, y - 4.5, z - 3.0), vec3(0.2, 1.5, 3.0)).max(-sd_box(vec3(x - 4.0, y - 4.15, z - 4.7), vec3(0.4, 1.05, 0.5))));
    w = w.min(sd_box(vec3(x - 7.0, y - 1.5, z - 3.0), vec3(0.03, 1.5, 3.0)).max(-sd_box(vec3(x - 7.0, y - 1.05, z - 1.5), vec3(0.2, 1.05, 0.5))));
    w = w.min(sd_box(vec3(x - 7.0, y - 4.5, z - 3.0), vec3(0.08, 1.5, 3.0)).max(-sd_box(vec3(x - 7.0, y - 4.15, z - 4.5), vec3(0.2, 1.05, 0.5))));
    // sealed closet in C (0.04 walls)
    w = w.min(sd_box(vec3(x - 8.5, y - 1.5, z - 5.0), vec3(0.02, 1.5, 1.0)));
    w = w.min(sd_box(vec3(x - 9.25, y - 1.5, z - 4.0), vec3(0.75, 1.5, 0.02)));
    d = d.min(w);
    d = d.min(stairs(x, y, z));
    // railings: mezzanine edge (top rail + posts) and stairwell edge
    let mut r = sd_box(vec3(x - 1.95, y - 4.0, z - 3.53), vec3(1.95, 0.03, 0.03));
    let px = mod_f(x, 0.65) - 0.325;
    r = r.min(sd_box(vec3(px, y - 3.55, z - 3.53), vec3(0.02, 0.45, 0.02)).max(sd_box(vec3(x - 1.95, y - 3.55, z - 3.53), vec3(1.9, 0.5, 0.1))));
    r = r.min(sd_box(vec3(x - 5.53, y - 4.0, z - 2.3), vec3(0.03, 0.03, 2.2)));
    d = d.min(r);
    // furniture: sofa under the overhang, gold sphere in the sun, table in C, bed in E
    d = d.min(sd_box(vec3(x - 2.2, y - 0.25, z - 5.4), vec3(0.9, 0.25, 0.4)));
    d = d.min(sd_box(vec3(x - 2.2, y - 0.6, z - 5.75), vec3(0.9, 0.35, 0.08)));
    d = d.min(sd_sphere(vec3(x - 1.0, y - 0.35, z - 2.5), 0.35));
    d = d.min(sd_box(vec3(x - 8.2, y - 0.76, z - 1.5), vec3(0.6, 0.04, 0.4)));
    d = d.min(sd_box(vec3(x - 8.2, y - 0.38, z - 1.5), vec3(0.08, 0.38, 0.08)));
    d = d.min(sd_box(vec3(x - 8.9, y - 3.35, z - 1.4), vec3(0.9, 0.25, 1.0)));
    d
}

const WGSL: &str = r#"
// ids: 0 structure (coloured by room/surface), 1 stairs, 2 railing (metal), 3 sofa, 4 gold sphere,
//      5 white furniture, 6 bed, 7 door, 8 lamp (direct light)
// frame.params[0].xyz = lamp position, frame.params[0].w = door angle (uDoor); frame.light_on = lamp on
fn hs_stairs(p: vec3f) -> f32 {
  let bb = sd_box(p - vec3f(4.75, 1.5, 2.5), vec3f(.6, 1.5, 2.));
  if (bb > .3) { return bb; }
  var d = 1e9;
  for (var i = 0; i < 12; i++) {
    let h = f32(i + 1) * .125;
    d = min(d, sd_box(p - vec3f(4.75, h, .5 + (f32(i) + .5) / 3.), vec3f(.6, h, 1. / 6.)));
  }
  return d;
}
fn scene_static(p: vec3f) -> vec2f {
  var d = max(sd_box(p - vec3f(5., 3., 3.), vec3f(5.25, 3.25, 3.25)), -sd_box(p - vec3f(5., 3., 3.), vec3f(5., 3., 3.)));
  d = max(d, -sd_box(p - vec3f(2., 1.65, -.1), vec3f(1.2, .95, .4)));
  d = max(d, -sd_box(p - vec3f(2., 4.4, -.1), vec3f(1.2, .8, .4)));
  var s = sd_box(p - vec3f(5., 3., 3.), vec3f(5., .1, 3.));
  s = max(s, -sd_box(p - vec3f(1.95, 3., 1.75), vec3f(1.95, .5, 1.75)));
  s = max(s, -sd_box(p - vec3f(4.8, 3., 2.3), vec3f(.7, .5, 2.2)));
  d = min(d, s);
  var w = max(sd_box(p - vec3f(4., 1.5, 3.), vec3f(.1, 1.5, 3.)), -sd_box(p - vec3f(4., 1.05, 4.5), vec3f(.3, 1.05, .5)));
  w = min(w, max(sd_box(p - vec3f(4., 4.5, 3.), vec3f(.2, 1.5, 3.)), -sd_box(p - vec3f(4., 4.15, 4.7), vec3f(.4, 1.05, .5))));
  w = min(w, max(sd_box(p - vec3f(7., 1.5, 3.), vec3f(.03, 1.5, 3.)), -sd_box(p - vec3f(7., 1.05, 1.5), vec3f(.2, 1.05, .5))));
  w = min(w, max(sd_box(p - vec3f(7., 4.5, 3.), vec3f(.08, 1.5, 3.)), -sd_box(p - vec3f(7., 4.15, 4.5), vec3f(.2, 1.05, .5))));
  w = min(w, sd_box(p - vec3f(8.5, 1.5, 5.), vec3f(.02, 1.5, 1.)));
  w = min(w, sd_box(p - vec3f(9.25, 1.5, 4.), vec3f(.75, 1.5, .02)));
  var r = vec2f(min(d, w), 0.);
  r = op_u(r, vec2f(hs_stairs(p), 1.));
  var rl = sd_box(p - vec3f(1.95, 4., 3.53), vec3f(1.95, .03, .03));
  let px = mod_f(p.x, .65) - .325;
  rl = min(rl, max(sd_box(vec3f(px, p.y - 3.55, p.z - 3.53), vec3f(.02, .45, .02)), sd_box(p - vec3f(1.95, 3.55, 3.53), vec3f(1.9, .5, .1))));
  rl = min(rl, sd_box(p - vec3f(5.53, 4., 2.3), vec3f(.03, .03, 2.2)));
  r = op_u(r, vec2f(rl, 2.));
  r = op_u(r, vec2f(min(sd_box(p - vec3f(2.2, .25, 5.4), vec3f(.9, .25, .4)), sd_box(p - vec3f(2.2, .6, 5.75), vec3f(.9, .35, .08))), 3.));
  r = op_u(r, vec2f(sd_sphere(p - vec3f(1., .35, 2.5), .35), 4.));
  r = op_u(r, vec2f(min(sd_box(p - vec3f(8.2, .76, 1.5), vec3f(.6, .04, .4)), sd_box(p - vec3f(8.2, .38, 1.5), vec3f(.08, .38, .08))), 5.));
  r = op_u(r, vec2f(sd_box(p - vec3f(8.9, 3.35, 1.4), vec3f(.9, .25, 1.)), 6.));
  return r;
}
fn scene_dynamic(p: vec3f) -> vec2f {
  // door hinged at (4, z=5): angle 0 = closed in the doorway, pi/2 = open flat against z=5 in B
  let door = frame.params[0].w;
  let q = p - vec3f(4., 0., 5.);
  let dir = vec2f(sin(door), -cos(door));
  let l = vec3f(dot(q.xz, dir), q.y, q.x * dir.y - q.z * dir.x);
  var r = vec2f(sd_box(l - vec3f(.5, 1.04, 0.), vec3f(.48, 1.03, .025)), 7.);
  if (frame.light_on != 0u) { r = op_u(r, vec2f(sd_sphere(p - frame.params[0].xyz, .12), 8.)); }
  return r;
}
fn hs_room_col(p: vec3f) -> vec3f {
  let up = p.y > 3.05;
  if (p.x < 4.) { return vec3f(.8, .78, .72); }                            // A / mezzanine: warm white
  if (p.x < 7.) { return select(vec3f(.2, .6, .25), vec3f(.8, .68, .2), up); } // B: green below, yellow landing
  if (up) { return vec3f(.5, .25, .6); }                                   // E: purple
  if (p.x > 8.49 && p.z > 3.99) { return vec3f(.8); }                      // closet: white (shows leaks)
  return vec3f(.2, .3, .75);                                               // C: blue
}
fn hs_floor_col(p: vec3f) -> vec3f {
  if (p.x < 4.) { return vec3f(.75, .45, .2); }                            // orange wood
  if (p.x < 7.) { return vec3f(.5); }                                      // grey
  if (p.y < 1. && !(p.x > 8.49 && p.z > 3.99)) { return vec3f(.7, .1, .1); } // red carpet in C
  return vec3f(.7, .6, .45);                                               // light wood (E, closet)
}
fn material(p: vec3f, id: f32) -> Material {
  var m = Material(vec3f(.75), vec3f(0.), 1., 0.);
  if (id < .5) {
    let is_floor = p.y < .02 || abs(p.y - 3.1) < .02;
    let is_ceil = abs(p.y - 2.9) < .02 || p.y > 5.98;
    if (is_floor) { m.alb = hs_floor_col(p); m.rough = .6; }
    else if (is_ceil) { m.alb = vec3f(.8); }
    else { m.alb = hs_room_col(p); }
  }
  else if (id < 1.5) { m.alb = vec3f(.55, .32, .15); m.rough = .5; }
  else if (id < 2.5) { m.alb = vec3f(.9); m.rough = .3; m.metal = 1.; }
  else if (id < 3.5) { m.alb = vec3f(.1, .55, .55); }
  else if (id < 4.5) { m.alb = vec3f(1., .78, .34); m.rough = .3; m.metal = 1.; }
  else if (id < 5.5) { m.alb = vec3f(.85); }
  else if (id < 6.5) { m.alb = vec3f(.85, .8, .3); }
  else if (id < 7.5) { m.alb = vec3f(.6, .35, .15); m.rough = .7; }
  else { m.alb = vec3f(0.); m.em = vec3f(1., .7, .35) * 14.; }
  return m;
}
fn is_direct_light(id: f32) -> bool { return id > 7.5; }
fn sky(d: vec3f) -> vec3f {
  if (d.y > 0.) { return mix(vec3f(.6, .75, .95), vec3f(.25, .45, .9), d.y) * 1.2; }
  return vec3f(.35, .3, .25) * .6;
}
"#;

fn bind(t: &SceneTime) -> SceneUniforms {
    let lp = lamp_pos(t.time_ms);
    let mut u = SceneUniforms::default();
    u.params[0] = lp.extend(door_angle(t.time_ms, t.light_on));
    u.lights.sun_dir = vec3(-0.35, 0.6, -0.72).normalize();
    u.lights.sun_col = vec3(9.0, 8.2, 6.8);
    if t.light_on {
        u.lights.spheres.push(SphereLight { pos: lp, r: 0.12, col: vec3(14.0, 9.8, 4.9) });
    }
    u
}

pub fn scene() -> Scene {
    Scene {
        key: "house",
        name: "House (two-story)",
        bounds: Bounds { min: vec3(0.0, 0.0, 0.0), size: vec3(10.0, 6.0, 6.0) },
        probes: ProbeConfig { s0: 0.125, levels: 5, ..Default::default() },
        camera: CameraConfig { target: vec3(2.2, 1.6, 2.2), yaw: 0.6, pitch: 0.15, dist: 3.2, max_dist: Some(12.0), eye: None, bench: &[] },
        sdf,
        mesh: None,
        wgsl: WGSL,
        bind,
        // proto a730f5a: bake over the whole shell so the windows aren't sealed (solid stays solid outside the volume)
        sdf_bounds: Some(Bounds { min: vec3(-0.5, -0.5, -0.5), size: vec3(11.0, 7.0, 7.0) }),
        sdf_voxel: Some(0.0625),
        movers: vec![MoverDef {
            name: "door",
            mat: 7.0,
            bounds: Some(Bounds { min: vec3(0.02, 0.01, -0.025), size: vec3(0.96, 2.06, 0.05) }),
            sdf: Some(|p| sd_box(p - vec3(0.5, 1.04, 0.0), vec3(0.48, 1.03, 0.025))),
            pose: door_pose,
            s0: Some(0.0625),
            offset: None,
            mesh: None,
        }],
    }
}

/// The door's local frame is the WGSL's `l` (hinge at (4,0,5)); world-from-local = [[s,0,-c],[0,1,0],[-c,0,-s]]
/// (s,c = sin,cos of the door angle; a reflection, its own inverse). Finer spacing than the scene's s0 so both
/// faces of the 5 cm door get a probe layer (proto house.js movers).
fn door_pose(t: &SceneTime) -> Pose {
    let a = door_angle(t.time_ms, t.light_on);
    let (si, c) = a.sin_cos();
    let rot = bevy::math::Mat3::from_cols(vec3(si, 0.0, -c), vec3(0.0, 1.0, 0.0), vec3(-c, 0.0, -si));
    Pose { pos: vec3(4.0, 0.0, 5.0), rot, on: true }
}
