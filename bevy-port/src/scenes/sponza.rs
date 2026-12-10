//! Port of proto/scenes/sponza.js: Crytek Sponza (Khronos glTF sample, ~262k triangles, ~30 × 12.5 × 18 m).
//! Static geometry = the glTF baked into an SDF; sun through the open roof (arcades lit by bounce light).
//! Moving (light_on): a red and a blue ball, a swinging yellow banner, and a small orange sphere light (direct)
//! patrolling the ground-floor arcade. Two wooden tables (one triangle mesh) slide and turn across the courtyard:
//! mesh movers (`MoverDef.mesh`, see sdf.rs).
//! frame.params: [0].xyz red ball, [1].xyz blue ball, [2].xyz sphere light, [2].w banner swing angle.

use super::*;
use bevy::math::vec3;

fn sun() -> Vec3 {
    vec3(0.12, 0.84, -0.53).normalize()
}

struct Movers {
    red: Vec3,
    blue: Vec3,
    swing: f32,
    light: Vec3,
}

fn movers(time_ms: f64) -> Movers {
    let t = (time_ms * 0.0004) as f32;
    Movers {
        red: vec3(7.0 * t.cos(), 0.55, 1.6 * (2.0 * t).sin()),
        blue: vec3(-9.0 + 3.0 * (1.3 * t).sin(), 0.45 + (3.0 * t).sin().abs() * 1.2, -4.2),
        swing: 0.6 * (1.7 * t).sin(),
        light: vec3(10.0 * (0.5 * t).sin(), 1.6, 4.3),
    }
}

/// Mesh mover: a small table with a ball on it (local origin at the floor, centre of the table).
fn table() -> crate::fields::MeshSrc {
    let mut b = crate::fields::MeshBuilder::default();
    b.cube(vec3(0.0, 0.78, 0.0), vec3(0.7, 0.04, 0.4), 0);
    for sx in [-1.0, 1.0] {
        for sz in [-1.0, 1.0] {
            b.cube(vec3(0.6 * sx, 0.37, 0.32 * sz), vec3(0.04, 0.37, 0.04), 0);
        }
    }
    b.sphere(vec3(0.25, 1.0, 0.0), 0.18, 0, 32);
    b.build("table")
}

/// proto rotY (row-major [c,0,s, 0,1,0, -s,0,c])
fn rot_y(a: f32) -> Mat3 {
    let (s, c) = a.sin_cos();
    Mat3::from_cols(vec3(c, 0.0, -s), Vec3::Y, vec3(s, 0.0, c))
}
fn table_pose(t: &SceneTime, k: usize) -> Pose {
    let tt = (t.time_ms * 0.0003) as f32;
    let (pos, rot) = if k == 0 {
        (vec3(5.0 * tt.sin(), 0.0, -0.9), rot_y(0.8 * tt))
    } else {
        (vec3(-5.0 * (0.7 * tt + 1.0).sin(), 0.0, 0.3), rot_y(-0.5 * tt))
    };
    Pose { pos, rot, on: t.light_on }
}

const WGSL: &str = r#"
fn scene_static(p: vec3f) -> vec2f { return sdf_baked(p); }
fn scene_dynamic(p: vec3f) -> vec2f {
  if (frame.light_on == 0u) { return vec2f(1e9, -1.); }
  var r = vec2f(sd_sphere(p - frame.params[0].xyz, .55), 1000.);
  r = op_u(r, vec2f(sd_sphere(p - frame.params[1].xyz, .45), 1001.));
  // banner hanging from (0,9.5,0), swinging about the z axis
  var q = p - vec3f(0., 9.5, 0.);
  let a = frame.params[2].w; let c = cos(a); let s = sin(a);
  q = vec3f(mat2x2f(c, s, -s, c) * q.xy, q.z);
  r = op_u(r, vec2f(sd_box(q - vec3f(0., -2.2, 0.), vec3f(1.1, 1.6, .04)), 1002.));
  r = op_u(r, vec2f(sd_sphere(p - frame.params[2].xyz, .12), 1003.));
  r = op_u(r, sdf_mesh_movers(p));   // tables (ids 1004, 1005)
  return r;
}
fn material(p: vec3f, id: f32) -> Material {
  if (id < 999.5) { return mesh_material(id); }
  var m = Material(vec3f(0.), vec3f(0.), .6, 0.);
  if (id < 1000.5) { m.alb = vec3f(.8, .1, .08); }
  else if (id < 1001.5) { m.alb = vec3f(.1, .25, .85); m.rough = .25; m.metal = 1.; }
  else if (id < 1002.5) { m.alb = vec3f(.9, .75, .15); }
  else if (id < 1003.5) { m.alb = vec3f(0.); m.em = vec3f(1., .55, .2) * 40.; }
  else { m.alb = vec3f(.55, .35, .2); m.rough = .7; }
  return m;
}
fn is_direct_light(id: f32) -> bool { return id > 1002.5 && id < 1003.5; }
// dim: GI from the sun dominates
fn sky(d: vec3f) -> vec3f { return mix(vec3f(.9, .95, 1.) * .2, vec3f(.35, .55, 1.) * .25, clamp(d.y, 0., 1.)); }
"#;

fn bind(t: &SceneTime) -> SceneUniforms {
    let m = movers(t.time_ms);
    let mut u = SceneUniforms::default();
    u.params[0] = m.red.extend(0.0);
    u.params[1] = m.blue.extend(0.0);
    u.params[2] = m.light.extend(m.swing);
    u.lights.sun_dir = sun();
    u.lights.sun_col = vec3(16.0, 14.2, 11.5);
    if t.light_on {
        u.lights.spheres.push(SphereLight { pos: m.light, r: 0.12, col: vec3(40.0, 22.0, 8.0) });
    }
    u
}

pub fn scene() -> Scene {
    Scene {
        key: "sponza",
        name: "Sponza (glTF, 262k tris)",
        bounds: Bounds { min: vec3(-15.45, -1.1, -9.55), size: vec3(29.95, 12.65, 18.5) },
        // proto allows ?s0= / ?levels= for perf tests; here: --s0 / --levels
        probes: ProbeConfig { s0: 1.0, levels: 4, max_ray: Some(20.0), ..Default::default() },
        // +z upper gallery, looking -x
        camera: CameraConfig { target: vec3(-4.0, 3.9, 2.9), yaw: 1.571, pitch: 0.12, dist: 6.0, max_dist: Some(14.0), eye: None, bench: &[] },
        sdf: |_| 1e9,
        mesh: Some(MeshSpec {
            path: "proto/assets/sponza/Sponza.gltf",
            scale: 1.0,
            offset: Vec3::ZERO,
            sdf_res: 320,
            outside: &[[0.0, 3.0, 0.0], [0.0, 11.0, 0.0]],
            emissive_scale: 1.0,
            clip_voxel: Some(0.05),
        }),
        wgsl: WGSL,
        bind,
        sdf_bounds: None,
        sdf_voxel: None,
        movers: (0..2)
            .map(|k| MoverDef {
                name: if k == 0 { "table 1" } else { "table 2" },
                mat: 1004.0 + k as f32,
                bounds: None,
                sdf: None,
                pose: if k == 0 { |t| table_pose(t, 0) } else { |t| table_pose(t, 1) },
                s0: None,
                offset: None,
                mesh: Some(table),
            })
            .collect(),
    }
}
