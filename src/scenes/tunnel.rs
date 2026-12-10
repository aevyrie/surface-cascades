//! Port of proto/scenes/tunnel.js: long winding cave lit through its entrance (sky + low sun), opening into a
//! dark chamber lit by small neon strips (emissive geometry) and a moving lantern (direct sphere light).
//!
//! Like the JS, the WGSL is generated from the tables below (once, then leaked as `&'static str`), with numbers
//! printed to 3 decimals as `toFixed(3)` does. `camera.bench` keyframes: the benchmark walks in from outside.

use super::common::{sd_box, sd_sphere};
use super::*;
use bevy::math::vec3;
use std::fmt::Write;
use std::sync::OnceLock;

type V3 = [f32; 3];

/// Air volumes carved out of the rock: rounded boxes [center, half extents, rounding].
const CARVES: [(V3, V3, f32); 11] = [
    ([5.5, 1.5, -6.0], [6.5, 1.5, 1.5], 0.5),     // S1 entrance tunnel
    ([10.5, 1.5, -3.0], [1.5, 1.5, 4.5], 0.5),    // S2
    ([7.0, 1.5, 0.0], [5.0, 1.5, 1.5], 0.5),      // S3
    ([3.5, 1.5, 3.75], [1.5, 1.5, 2.25], 0.5),    // S4
    ([10.5, 2.25, 5.75], [5.5, 2.25, 2.75], 0.6), // chamber
    ([20.0, 1.5, 6.0], [4.0, 1.5, 1.5], 0.5),     // S6
    ([22.5, 1.5, -0.25], [1.5, 1.5, 7.75], 0.5),  // S7 (dead end)
    ([4.0, 1.1, -8.2], [1.0, 1.1, 0.8], 0.3),     // alcove A1
    ([6.0, 1.1, -3.9], [1.0, 1.1, 0.7], 0.3),     // alcove A2
    ([12.7, 1.1, -3.5], [0.7, 1.1, 1.0], 0.3),    // alcove A3
    ([20.3, 1.1, -2.0], [0.7, 1.1, 1.0], 0.3),    // alcove A4
];
const ROCK: (V3, V3) = ([20.0, 4.0, 0.0], [20.0, 5.0, 14.0]);
const CH_C: V3 = [10.5, 2.25, 5.75];
const CH_H: V3 = [5.5, 2.25, 2.75];
const PAL: [V3; 8] = [
    [1.0, 0.1, 0.5], [0.1, 0.9, 1.0], [0.2, 1.0, 0.2], [1.0, 0.45, 0.05],
    [0.55, 0.15, 1.0], [1.0, 0.9, 0.2], [1.0, 0.05, 0.05], [0.1, 0.25, 1.0],
];
const PANEL_ID0: usize = 10;
const PLINTH: (V3, V3) = ([10.5, 0.5, 5.75], [0.6, 0.5, 0.6]);
const BALL: (V3, f32) = ([10.5, 1.4, 5.75], 0.4);

fn v(a: V3) -> Vec3 {
    Vec3::from_array(a)
}

/// Neon panels [center, half extents, palette index] (same construction as the JS).
fn panels() -> &'static [(V3, V3, usize)] {
    static P: OnceLock<Vec<(V3, V3, usize)>> = OnceLock::new();
    P.get_or_init(|| {
        let mut p = Vec::new();
        for i in 0..7 {
            // back wall z=8.5: alternating horizontal / vertical strips
            let vert = i % 2 == 1;
            let y = [1.3, 2.1, 2.9][i % 3];
            p.push(([6.2 + i as f32 * 1.45, y, 8.49], if vert { [0.04, 0.35, 0.03] } else { [0.35, 0.04, 0.03] }, i % 8));
        }
        for i in 0..6 {
            // front wall z=3
            let y = [1.0, 1.8, 2.6][i % 3];
            p.push(([6.8 + i as f32 * 1.6, y, 3.01], if i % 2 == 1 { [0.04, 0.3, 0.03] } else { [0.3, 0.04, 0.03] }, (i + 3) % 8));
        }
        p.push(([15.99, 1.6, 3.7], [0.03, 0.4, 0.04], 1)); // end wall x=16
        p.push(([15.99, 1.6, 8.0], [0.03, 0.4, 0.04], 0));
        for i in 0..4 {
            // tiny ceiling dots
            p.push(([7.5 + i as f32 * 2.0, 4.49, 5.75 + if i % 2 == 1 { 0.8 } else { -0.8 }], [0.05, 0.02, 0.05], (i * 3 + 2) % 8));
        }
        p
    })
}

fn ch_hp() -> Vec3 {
    v(CH_H) + Vec3::splat(0.1)
}

fn box_at(p: Vec3, c: V3, h: Vec3) -> f32 {
    sd_box(p - v(c), h)
}

fn lantern_pos(time_ms: f64) -> Vec3 {
    let t = time_ms * 0.0004;
    vec3((10.5 + 3.5 * t.cos()) as f32, (1.7 + 0.4 * (t * 2.3).sin()) as f32, (5.75 + 1.8 * t.sin()) as f32)
}

fn sdf(p: Vec3) -> f32 {
    let solid = p.y.min(box_at(p, ROCK.0, v(ROCK.1)));
    let mut air = 1e9f32;
    for (c, h, r) in CARVES.iter() {
        air = air.min(box_at(p, *c, v(*h) - Vec3::splat(*r)) - r);
    }
    let mut d = solid.max(-air);
    d = d.min(box_at(p, PLINTH.0, v(PLINTH.1)));
    d = d.min(sd_sphere(p - v(BALL.0), BALL.1));
    let cb = box_at(p, CH_C, ch_hp());
    if cb > 0.5 {
        return d.min(cb);
    }
    for (c, h, _) in panels() {
        d = d.min(box_at(p, *c, v(*h)));
    }
    d
}

fn f(x: f32) -> String {
    format!("{:.3}", x)
}
fn v3(a: V3) -> String {
    format!("vec3f({},{},{})", f(a[0]), f(a[1]), f(a[2]))
}

fn build_wgsl() -> String {
    let panels = panels();
    let n = panels.len();
    let mut carve = String::new();
    for (c, h, r) in CARVES.iter() {
        let hr = [h[0] - r, h[1] - r, h[2] - r];
        writeln!(carve, "  a = min(a, sd_box(p - {}, {}) - {});", v3(*c), v3(hr), f(*r)).unwrap();
    }
    let mut panel = String::new();
    for (i, (c, h, _)) in panels.iter().enumerate() {
        writeln!(panel, "    r = op_u(r, vec2f(sd_box(p - {}, {}), {}.));", v3(*c), v3(*h), PANEL_ID0 + i).unwrap();
    }
    let cols: Vec<String> = panels.iter().map(|(_, _, k)| v3(PAL[*k])).collect();
    let hp = ch_hp().to_array();
    format!(
        r#"
// ids: 0 rock (carved), 1 outside ground, 3 lantern (direct light), 4 rough gold ball, 5 plinth, 10+ neon panels
// frame.params[0].xyz = lantern position; frame.light_on = lantern + flicker; frame.time = ms (uTime)
const TN_PANEL_COL = array<vec3f, {n}>({cols});
fn scene_static(p: vec3f) -> vec2f {{
  var r = op_u(vec2f(p.y, 1.), vec2f(sd_box(p - {rock_c}, {rock_h}), 0.));
  var a = 1e9;
{carve}  if (-a > r.x) {{ r = vec2f(-a, 0.); }}
  r = op_u(r, vec2f(sd_box(p - {pl_c}, {pl_h}), 5.));
  r = op_u(r, vec2f(sd_sphere(p - {ball_c}, {ball_r}), 4.));
  let cb = sd_box(p - {ch_c}, {ch_hp});
  if (cb > .5) {{ r = op_u(r, vec2f(cb, {id0}.)); }}   // conservative bound; never reaches the hit threshold
  else {{
{panel}  }}
  return r;
}}
fn scene_dynamic(p: vec3f) -> vec2f {{
  if (frame.light_on != 0u) {{ return vec2f(sd_sphere(p - frame.params[0].xyz, .12), 3.); }}
  return vec2f(1e9, -1.);
}}
fn material(p: vec3f, id: f32) -> Material {{
  var m = Material(vec3f(.5, .46, .4), vec3f(0.), 1., 0.);
  if (id < .5) {{
    let q = abs(p - {ch_c}) - {ch_h};
    let in_ch = max(q.x, max(q.y, q.z)) < .05;
    if (p.y < .03) {{ m.alb = select(vec3f(.38, .34, .3), vec3f(.16, .15, .14), in_ch); m.rough = select(.9, .22, in_ch); }}   // wet chamber floor
    else {{ m.alb *= .85 + .15 * sin(p.x * 2.1 + sin(p.z * 1.7) * 2.) * sin(p.y * 3.3); }}                                   // mild rock variation
  }} else if (id < 1.5) {{ m.alb = vec3f(.3, .38, .2); }}
  else if (id < 3.5) {{ m.alb = vec3f(0.); m.em = vec3f(1., .6, .25) * 14.; }}
  else if (id < 4.5) {{ m.alb = vec3f(1., .78, .34); m.rough = .3; m.metal = 1.; }}
  else if (id < 5.5) {{ m.alb = vec3f(.8); m.rough = .6; }}
  else if (id > {id0m}) {{
    let k = clamp(i32(id + .5) - {id0}, 0, {nm1});
    var cols = TN_PANEL_COL;
    m.alb = vec3f(.05); m.em = cols[k] * select(15., 40., k >= {nm4});
    if (k == 0 && frame.light_on != 0u) {{ m.em *= step(.25, fract(sin(floor(frame.time * .008) * 12.9898) * 43758.55)); }}  // flicker
  }}
  return m;
}}
fn is_direct_light(id: f32) -> bool {{ return id > 2.5 && id < 3.5; }}
fn sky(d: vec3f) -> vec3f {{
  let h = max(d.y, 0.);
  return mix(vec3f(1.6, 1.5, 1.35), vec3f(.45, .65, 1.25), sqrt(h)) * 1.5;
}}
"#,
        n = n,
        cols = cols.join(","),
        rock_c = v3(ROCK.0),
        rock_h = v3(ROCK.1),
        carve = carve,
        pl_c = v3(PLINTH.0),
        pl_h = v3(PLINTH.1),
        ball_c = v3(BALL.0),
        ball_r = f(BALL.1),
        ch_c = v3(CH_C),
        ch_h = v3(CH_H),
        ch_hp = v3(hp),
        id0 = PANEL_ID0,
        id0m = format!("{:.1}", PANEL_ID0 as f32 - 0.5),
        panel = panel,
        nm1 = n - 1,
        nm4 = n - 4,
    )
}

fn wgsl() -> &'static str {
    static W: OnceLock<String> = OnceLock::new();
    W.get_or_init(build_wgsl).as_str()
}

fn bind(t: &SceneTime) -> SceneUniforms {
    let lp = lantern_pos(t.time_ms);
    let mut u = SceneUniforms::default();
    u.params[0] = lp.extend(0.0);
    u.lights.sun_dir = vec3(-0.85, 0.42, 0.2).normalize(); // low sun from -x, shining into the entrance
    u.lights.sun_col = vec3(7.0, 6.3, 5.2);
    if t.light_on {
        u.lights.spheres.push(SphereLight { pos: lp, r: 0.12, col: vec3(14.0, 8.4, 3.5) });
    }
    u
}

pub fn scene() -> Scene {
    Scene {
        key: "tunnel",
        name: "Tunnel (entrance light + neon chamber)",
        bounds: Bounds { min: vec3(-4.0, -0.4, -9.6), size: vec3(30.0, 5.2, 19.2) },
        probes: ProbeConfig { s0: 0.2, levels: 5, ..Default::default() },
        // Starts in the chamber looking back at the plinth (fly camera).
        camera: CameraConfig {
            target: vec3(10.5, 1.5, 5.75),
            yaw: 1.4,
            pitch: 0.12,
            dist: 4.8,
            max_dist: None,
            eye: Some(vec3(15.2, 2.4, 5.0)), bench: &[
            ([-3.0, 1.8, -6.0], [4.0, 1.5, -6.0]),
            ([6.0, 1.6, -6.0], [10.5, 1.5, -6.0]),
            ([10.5, 1.6, -6.5], [10.5, 1.5, 0.0]),
            ([10.5, 1.6, 0.0], [4.0, 1.5, 0.0]),
            ([3.5, 1.6, 0.0], [3.5, 1.5, 5.0]),
            ([3.5, 1.8, 4.5], [10.5, 1.6, 5.75]),
            ([15.2, 2.4, 5.0], [10.5, 1.5, 5.75]),
        ],
        },
        sdf,
        mesh: None,
        wgsl: wgsl(),
        bind,
        sdf_bounds: None,
        sdf_voxel: None,
        movers: vec![],
    }
}
