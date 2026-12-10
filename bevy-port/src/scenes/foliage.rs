//! Port of proto/scenes/foliage.js: garden clearing full of thin geometry (leaf-plate canopies, porous hedges,
//! pergola lattice/slats/vines, bench, stones, brass ball). light_on: a low leafy branch sways and a lantern
//! (sphere light) swings under the pergola. Sun through the canopy + blue sky.

use super::common::{mod_f, sd_box, sd_capsule, sd_sphere};
use super::*;
use bevy::math::vec3;

fn ca() -> (f32, f32, f32, f32) {
    (0.5f32.cos(), 0.5f32.sin(), 0.3f32.cos(), 0.3f32.sin())
}

/// Repeated thin leaf plates on a staggered grid of spacing c, each tilted by fixed angles.
fn leaf_grid(x: f32, y: f32, z: f32, c: f32, h: Vec3) -> f32 {
    let (ca, sa, cb, sb) = ca();
    let iy = (y / c + 0.5).floor();
    let sx = x + 0.5 * c * mod_f(iy, 2.0);
    let mut qx = sx - c * (sx / c + 0.5).floor();
    let mut qy = y - c * iy;
    let mut qz = z - c * (z / c + 0.5).floor();
    let rx = ca * qx + sa * qy;
    let ry = -sa * qx + ca * qy;
    qx = rx;
    qy = ry;
    let ry2 = cb * qy + sb * qz;
    let rz = -sb * qy + cb * qz;
    qy = ry2;
    qz = rz;
    sd_box(vec3(qx, qy, qz), h)
}

fn cap(p: Vec3, a: [f32; 3], b: [f32; 3], r: f32) -> f32 {
    sd_capsule(p, Vec3::from_array(a), Vec3::from_array(b), r)
}

fn tree_a(p: Vec3) -> (f32, f32) {
    let mut w = cap(p, [-2.2, -0.2, -1.5], [-2.2, 2.4, -1.5], 0.15);
    w = w.min(cap(p, [-2.2, 1.9, -1.5], [-1.4, 2.9, -1.1], 0.06));
    w = w.min(cap(p, [-2.2, 2.1, -1.5], [-2.9, 3.0, -2.1], 0.06));
    w = w.min(cap(p, [-2.2, 2.4, -1.5], [-2.0, 3.5, -0.7], 0.05));
    w = w.min(cap(p, [-1.4, 2.9, -1.1], [-1.0, 3.4, -1.4], 0.025));
    w = w.min(cap(p, [-2.9, 3.0, -2.1], [-3.2, 3.6, -1.6], 0.025));
    w = w.min(cap(p, [-2.0, 3.5, -0.7], [-2.4, 4.0, -0.5], 0.02));
    let b = sd_sphere(p - vec3(-1.4, 3.2, -1.1), 1.05)
        .min(sd_sphere(p - vec3(-2.8, 3.3, -2.0), 1.0))
        .min(sd_sphere(p - vec3(-2.1, 3.8, -0.7), 0.9));
    let l = if b > 0.2 { b } else { leaf_grid(p.x, p.y, p.z, 0.2, vec3(0.08, 0.008, 0.06)).max(b) };
    (w, l)
}

fn tree_b(p: Vec3) -> (f32, f32) {
    let mut w = cap(p, [2.6, -0.2, -2.4], [2.6, 1.9, -2.4], 0.13);
    w = w.min(cap(p, [2.6, 1.5, -2.4], [1.8, 2.4, -1.8], 0.05));
    w = w.min(cap(p, [2.6, 1.9, -2.4], [3.2, 2.8, -2.6], 0.05));
    w = w.min(cap(p, [2.6, 1.9, -2.4], [2.5, 3.0, -2.0], 0.045));
    let b = sd_sphere(p - vec3(1.8, 2.7, -1.8), 0.9)
        .min(sd_sphere(p - vec3(3.1, 3.0, -2.6), 1.0))
        .min(sd_sphere(p - vec3(2.5, 3.4, -2.1), 0.9));
    let l = if b > 0.2 { b } else { leaf_grid(p.x, p.y, p.z, 0.2, vec3(0.08, 0.008, 0.06)).max(b) };
    (w, l)
}

fn hedge(p: Vec3) -> f32 {
    let (x, y, z) = (p.x, p.y, p.z);
    let b = sd_box(vec3(x, y - 0.65, z + 4.3), vec3(4.4, 0.65, 0.35)).min(sd_box(vec3(x + 4.3, y - 0.45, z), vec3(0.3, 0.45, 3.6)));
    let core = sd_box(vec3(x, y - 0.55, z + 4.3), vec3(4.3, 0.55, 0.12)).min(sd_box(vec3(x + 4.3, y - 0.35, z), vec3(0.1, 0.35, 3.5)));
    let l = if b > 0.2 { b } else { leaf_grid(x, y, z, 0.16, vec3(0.065, 0.007, 0.05)).max(b) };
    core.min(l)
}

fn pergola(p: Vec3) -> (f32, f32) {
    let (x, y, z) = (p.x, p.y, p.z);
    let ax = (x - 1.5).abs() - 1.2;
    let az = (z - 1.2).abs() - 1.0;
    let mut w = sd_box(vec3(ax, y - 1.2, az), vec3(0.06, 1.2, 0.06)); // posts
    w = w.min(sd_box(vec3(x - 1.5, y - 2.42, az), vec3(1.45, 0.08, 0.05))); // beams
    let sx = x - 0.25 * (x / 0.25 + 0.5).floor().clamp(1.0, 11.0);
    w = w.min(sd_box(vec3(sx, y - 2.54, z - 1.2), vec3(0.02, 0.04, 1.15))); // roof slats
    let ly = y - 1.3;
    let lz = z - 1.2;
    let ry = ly - 0.2 * (ly / 0.2 + 0.5).floor();
    let rz = lz - 0.2 * (lz / 0.2 + 0.5).floor();
    let mut lat = sd_box(vec3(x - 2.7, ry, 0.0), vec3(0.012, 0.012, 1.0)).min(sd_box(vec3(x - 2.7, 0.0, rz), vec3(0.012, 1.0, 0.012)));
    lat = lat.max(sd_box(vec3(x - 2.7, ly, lz), vec3(0.02, 1.0, 1.0))); // side lattice
    w = w.min(lat);
    let vb = sd_box(vec3(x - 1.0, y - 2.68, z - 1.2), vec3(0.75, 0.1, 1.0));
    let v = if vb > 0.2 { vb } else { leaf_grid(x, y, z, 0.18, vec3(0.07, 0.007, 0.055)).max(vb) };
    (w, v)
}

fn bench(p: Vec3) -> f32 {
    let (x, y, z) = (p.x, p.y, p.z);
    let ax = (x - 1.5).abs() - 0.7;
    let mut d = sd_box(vec3(x - 1.5, y - 0.45, z - 1.5), vec3(0.8, 0.03, 0.22));
    d = d.min(sd_box(vec3(ax, y - 0.22, z - 1.5), vec3(0.04, 0.22, 0.2)));
    d = d.min(sd_box(vec3(ax, y - 0.62, z - 1.74), vec3(0.035, 0.2, 0.02)));
    d = d.min(sd_box(vec3(x - 1.5, y - 0.62, z - 1.74), vec3(0.8, 0.04, 0.015)));
    d = d.min(sd_box(vec3(x - 1.5, y - 0.78, z - 1.74), vec3(0.8, 0.04, 0.015)));
    d
}

fn stones(p: Vec3) -> f32 {
    let (x, y, z) = (p.x, p.y, p.z);
    let mut d = sd_box(vec3(x - 1.5, y - 0.02, z - 1.2), vec3(1.35, 0.02, 1.15)); // patio
    let k = ((z - 2.75) / 0.5 + 0.5).floor().clamp(0.0, 3.0);
    let cx = 1.5 + 0.35 * (k * 1.1 + 0.5).sin();
    d = d.min(sd_box(vec3(x - cx, y - 0.01, z - 2.75 - 0.5 * k), vec3(0.24, 0.01, 0.15)) - 0.02); // stepping stones
    d = d.min(sd_box(vec3(x + 0.8, y - 0.35, z - 1.6), vec3(0.1, 0.35, 0.1))); // pedestal
    d
}

fn sdf(p: Vec3) -> f32 {
    let a = tree_a(p);
    let b = tree_b(p);
    let g = pergola(p);
    let mut d = p.y;
    for v in [a.0, a.1, b.0, b.1, hedge(p), g.0, g.1, bench(p), stones(p)] {
        d = d.min(v);
    }
    d.min(sd_sphere(p - vec3(-0.8, 0.92, 1.6), 0.22))
}

const WGSL: &str = r#"
// ids: 0 grass, 1 bark, 2 canopy leaves, 3 hedge, 4 pergola wood, 5 red bench, 6 stone, 7 swaying-branch leaves,
//      8 lantern (direct light), 9 brass ball, 10 pergola vines
// frame.params[0].xyz = lantern position, frame.params[0].w = branch sway angle (uSway); frame.light_on = lantern on
fn fo_leaf_grid(p: vec3f, c: f32, h: vec3f) -> f32 {
  let iy = floor(p.y / c + .5);
  let sx = p.x + .5 * c * mod_f(iy, 2.);
  var q = vec3f(sx - c * floor(sx / c + .5), p.y - c * iy, p.z - c * floor(p.z / c + .5));
  let CA = cos(.5); let SA = sin(.5); let CB = cos(.3); let SB = sin(.3);
  q = vec3f(CA * q.x + SA * q.y, -SA * q.x + CA * q.y, q.z);
  q = vec3f(q.x, CB * q.y + SB * q.z, -SB * q.y + CB * q.z);
  return sd_box(q, h);
}
fn fo_tree_a(p: vec3f) -> vec2f {
  var w = sd_capsule(p, vec3f(-2.2, -.2, -1.5), vec3f(-2.2, 2.4, -1.5), .15);
  w = min(w, sd_capsule(p, vec3f(-2.2, 1.9, -1.5), vec3f(-1.4, 2.9, -1.1), .06));
  w = min(w, sd_capsule(p, vec3f(-2.2, 2.1, -1.5), vec3f(-2.9, 3.0, -2.1), .06));
  w = min(w, sd_capsule(p, vec3f(-2.2, 2.4, -1.5), vec3f(-2.0, 3.5, -.7), .05));
  w = min(w, sd_capsule(p, vec3f(-1.4, 2.9, -1.1), vec3f(-1.0, 3.4, -1.4), .025));
  w = min(w, sd_capsule(p, vec3f(-2.9, 3.0, -2.1), vec3f(-3.2, 3.6, -1.6), .025));
  w = min(w, sd_capsule(p, vec3f(-2.0, 3.5, -.7), vec3f(-2.4, 4.0, -.5), .02));
  let b = min(min(sd_sphere(p - vec3f(-1.4, 3.2, -1.1), 1.05), sd_sphere(p - vec3f(-2.8, 3.3, -2.0), 1.0)), sd_sphere(p - vec3f(-2.1, 3.8, -.7), .9));
  var l = b;
  if (b <= .2) { l = max(fo_leaf_grid(p, .2, vec3f(.08, .008, .06)), b); }
  return vec2f(w, l);
}
fn fo_tree_b(p: vec3f) -> vec2f {
  var w = sd_capsule(p, vec3f(2.6, -.2, -2.4), vec3f(2.6, 1.9, -2.4), .13);
  w = min(w, sd_capsule(p, vec3f(2.6, 1.5, -2.4), vec3f(1.8, 2.4, -1.8), .05));
  w = min(w, sd_capsule(p, vec3f(2.6, 1.9, -2.4), vec3f(3.2, 2.8, -2.6), .05));
  w = min(w, sd_capsule(p, vec3f(2.6, 1.9, -2.4), vec3f(2.5, 3.0, -2.0), .045));
  let b = min(min(sd_sphere(p - vec3f(1.8, 2.7, -1.8), .9), sd_sphere(p - vec3f(3.1, 3.0, -2.6), 1.0)), sd_sphere(p - vec3f(2.5, 3.4, -2.1), .9));
  var l = b;
  if (b <= .2) { l = max(fo_leaf_grid(p, .2, vec3f(.08, .008, .06)), b); }
  return vec2f(w, l);
}
fn fo_hedge(p: vec3f) -> f32 {
  let b = min(sd_box(p - vec3f(0., .65, -4.3), vec3f(4.4, .65, .35)), sd_box(p - vec3f(-4.3, .45, 0.), vec3f(.3, .45, 3.6)));
  let core = min(sd_box(p - vec3f(0., .55, -4.3), vec3f(4.3, .55, .12)), sd_box(p - vec3f(-4.3, .35, 0.), vec3f(.1, .35, 3.5)));
  var l = b;
  if (b <= .2) { l = max(fo_leaf_grid(p, .16, vec3f(.065, .007, .05)), b); }
  return min(core, l);
}
fn fo_pergola(p: vec3f) -> vec2f {
  let ax = abs(p.x - 1.5) - 1.2; let az = abs(p.z - 1.2) - 1.0;
  var w = sd_box(vec3f(ax, p.y - 1.2, az), vec3f(.06, 1.2, .06));
  w = min(w, sd_box(vec3f(p.x - 1.5, p.y - 2.42, az), vec3f(1.45, .08, .05)));
  let sx = p.x - .25 * clamp(floor(p.x / .25 + .5), 1., 11.);
  w = min(w, sd_box(vec3f(sx, p.y - 2.54, p.z - 1.2), vec3f(.02, .04, 1.15)));
  let ly = p.y - 1.3; let lz = p.z - 1.2;
  let ry = ly - .2 * floor(ly / .2 + .5); let rz = lz - .2 * floor(lz / .2 + .5);
  var lat = min(sd_box(vec3f(p.x - 2.7, ry, 0.), vec3f(.012, .012, 1.)), sd_box(vec3f(p.x - 2.7, 0., rz), vec3f(.012, 1., .012)));
  lat = max(lat, sd_box(vec3f(p.x - 2.7, ly, lz), vec3f(.02, 1., 1.)));
  w = min(w, lat);
  let vb = sd_box(p - vec3f(1.0, 2.68, 1.2), vec3f(.75, .1, 1.0));
  var v = vb;
  if (vb <= .2) { v = max(fo_leaf_grid(p, .18, vec3f(.07, .007, .055)), vb); }
  return vec2f(w, v);
}
fn fo_bench(p: vec3f) -> f32 {
  let ax = abs(p.x - 1.5) - .7;
  var d = sd_box(p - vec3f(1.5, .45, 1.5), vec3f(.8, .03, .22));
  d = min(d, sd_box(vec3f(ax, p.y - .22, p.z - 1.5), vec3f(.04, .22, .2)));
  d = min(d, sd_box(vec3f(ax, p.y - .62, p.z - 1.74), vec3f(.035, .2, .02)));
  d = min(d, sd_box(p - vec3f(1.5, .62, 1.74), vec3f(.8, .04, .015)));
  d = min(d, sd_box(p - vec3f(1.5, .78, 1.74), vec3f(.8, .04, .015)));
  return d;
}
fn fo_stones(p: vec3f) -> f32 {
  var d = sd_box(p - vec3f(1.5, .02, 1.2), vec3f(1.35, .02, 1.15));
  let k = clamp(floor((p.z - 2.75) / .5 + .5), 0., 3.);
  let cx = 1.5 + .35 * sin(k * 1.1 + .5);
  d = min(d, sd_box(p - vec3f(cx, .01, 2.75 + .5 * k), vec3f(.24, .01, .15)) - .02);
  d = min(d, sd_box(p - vec3f(-.8, .35, 1.6), vec3f(.1, .35, .1)));
  return d;
}
fn scene_static(p: vec3f) -> vec2f {
  var r = vec2f(p.y, 0.);
  let a = fo_tree_a(p); let b = fo_tree_b(p); let g = fo_pergola(p);
  r = op_u(r, vec2f(a.x, 1.)); r = op_u(r, vec2f(a.y, 2.));
  r = op_u(r, vec2f(b.x, 1.)); r = op_u(r, vec2f(b.y, 2.));
  r = op_u(r, vec2f(fo_hedge(p), 3.));
  r = op_u(r, vec2f(g.x, 4.)); r = op_u(r, vec2f(g.y, 10.));
  r = op_u(r, vec2f(fo_bench(p), 5.));
  r = op_u(r, vec2f(fo_stones(p), 6.));
  r = op_u(r, vec2f(sd_sphere(p - vec3f(-.8, .92, 1.6), .22), 9.));
  return r;
}
fn scene_dynamic(p: vec3f) -> vec2f {
  // low branch off tree A, rotating about the trunk (y axis) by the sway angle
  let sway = frame.params[0].w;
  let lantern = frame.params[0].xyz;
  let piv = vec3f(-2.2, 1.3, -1.5);
  var q = p - piv; let c = cos(sway); let s = sin(sway);
  q = vec3f(c * q.x - s * q.z, q.y, s * q.x + c * q.z); q += piv;
  var r = vec2f(sd_sphere(q - vec3f(-1.3, 1.6, -.4), 1.6), 7.);   // bound of the whole branch
  if (r.x < .2) {
    let w = min(sd_capsule(q, piv, vec3f(-.9, 1.6, 0.), .035), sd_capsule(q, vec3f(-.9, 1.6, 0.), vec3f(-.6, 1.9, .3), .02));
    let lb = sd_sphere(q - vec3f(-.8, 1.75, .15), .5);
    var l = lb;
    if (lb <= .2) { l = max(fo_leaf_grid(q, .18, vec3f(.07, .007, .055)), lb); }
    r = op_u(vec2f(w, 1.), vec2f(l, 7.));
  }
  if (frame.light_on != 0u) {
    r = op_u(r, vec2f(sd_sphere(p - lantern, .08), 8.));
    r = op_u(r, vec2f(sd_capsule(p, vec3f(1.0, 2.5, 1.2), lantern + vec3f(0., .08, 0.), .006), 4.));
  }
  return r;
}
fn fo_hash(c: vec3f) -> f32 { return fract(sin(dot(c, vec3f(12.9898, 78.233, 37.719))) * 43758.5453); }
fn material(p: vec3f, id: f32) -> Material {
  var m = Material(vec3f(.7), vec3f(0.), 1., 0.);
  let h = fo_hash(floor(p * 5.));
  if (id < .5) { m.alb = mix(vec3f(.14, .27, .07), vec3f(.22, .3, .1), h); }
  else if (id < 1.5) { m.alb = vec3f(.25, .17, .11); }
  else if (id < 2.5) { m.alb = mix(vec3f(.1, .28, .05), vec3f(.32, .4, .08), h); m.rough = .8; }
  else if (id < 3.5) { m.alb = mix(vec3f(.06, .2, .04), vec3f(.1, .26, .06), h); }
  else if (id < 4.5) { m.alb = vec3f(.55, .42, .3); }
  else if (id < 5.5) { m.alb = vec3f(.75, .08, .06); m.rough = .6; }
  else if (id < 6.5) { m.alb = mix(vec3f(.45, .44, .42), vec3f(.58, .56, .52), h); m.rough = .9; }
  else if (id < 7.5) { m.alb = vec3f(.35, .5, .1); m.rough = .8; }
  else if (id < 8.5) { m.alb = vec3f(0.); m.em = vec3f(1., .6, .25) * 15.; }
  else if (id < 9.5) { m.alb = vec3f(.95, .7, .35); m.rough = .3; m.metal = 1.; }
  else { m.alb = mix(vec3f(.15, .35, .08), vec3f(.4, .3, .1), h); m.rough = .8; }
  return m;
}
fn is_direct_light(id: f32) -> bool { return id > 7.5 && id < 8.5; }
fn sky(d: vec3f) -> vec3f {
  if (d.y < 0.) { return vec3f(.12, .11, .09); }
  return mix(vec3f(.8, .88, 1.) * 1.1, vec3f(.25, .45, .9), pow(d.y, .6));
}
"#;

fn bind(t: &SceneTime) -> SceneUniforms {
    let tt = t.time_ms * 0.001;
    let on = t.light_on;
    let sway = if on { 0.35 * (tt * 1.3).sin() + 0.08 * (tt * 3.7).sin() } else { 0.0 };
    let th = 0.45 * (tt * 1.6).sin();
    let lantern = vec3((1.0 + th.sin()) as f32, (2.5 - th.cos()) as f32, 1.2);
    let mut u = SceneUniforms::default();
    u.params[0] = lantern.extend(sway as f32);
    u.lights.sun_dir = vec3(0.35, 0.85, 0.4).normalize();
    u.lights.sun_col = vec3(4.0, 3.6, 3.0);
    if on {
        u.lights.spheres.push(SphereLight { pos: lantern, r: 0.08, col: vec3(15.0, 9.0, 3.75) });
    }
    u
}

pub fn scene() -> Scene {
    Scene {
        key: "foliage",
        name: "Foliage garden",
        bounds: Bounds { min: vec3(-5.0, 0.0, -5.0), size: vec3(10.0, 5.0, 10.0) },
        probes: ProbeConfig { s0: 0.125, levels: 5, ..Default::default() },
        camera: CameraConfig { target: vec3(0.0, 1.6, -0.8), yaw: 0.55, pitch: 0.3, dist: 9.5, max_dist: Some(25.0), eye: None, bench: &[] },
        sdf,
        mesh: None,
        wgsl: WGSL,
        bind,
        sdf_bounds: None,
        sdf_voxel: None,
        movers: vec![],
    }
}
