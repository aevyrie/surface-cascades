//! Port of proto/scenes/bistro-exterior.js: Amazon Lumberyard Bistro exterior (~2.8M triangles, ~175 × 50 × 185 m),
//! the large-scale perf test for the baked mesh SDF. Street at dusk with a low sun, the glTF's emissive street
//! lights / shop signs (×6), and a car-sized box driving down the street with a headlight sphere light.
//! frame.params: [0].xyz car, [0].w heading, [1].xyz headlight.

use super::*;
use bevy::math::vec3;

fn sun() -> Vec3 {
    vec3(0.7, 0.18, -0.45).normalize()
}
// car path (x,z) along the street, ground height
const PA: [f32; 2] = [30.0, 29.0];
const PB: [f32; 2] = [88.0, 29.0];
const PY: f32 = 0.37;

fn movers(time_ms: f64) -> (Vec3, f32, Vec3) {
    let tt = time_ms * 0.0002;
    let t = (0.5 + 0.5 * tt.sin()) as f32;
    let (dx, dz) = (PB[0] - PA[0], PB[1] - PA[1]);
    let (x, z) = (PA[0] + dx * t, PA[1] + dz * t);
    let dir = if tt.cos() >= 0.0 { 1.0 } else { -1.0 };
    let l = (dx * dx + dz * dz).sqrt();
    (vec3(x, PY + 0.75, z), dz.atan2(dx), vec3(x + dir * dx / l * 2.4, PY + 0.7, z + dir * dz / l * 2.4))
}

const WGSL: &str = r#"
fn scene_static(p: vec3f) -> vec2f { return sdf_baked(p); }
fn scene_dynamic(p: vec3f) -> vec2f {
  if (frame.light_on == 0u) { return vec2f(1e9, -1.); }
  var q = p - frame.params[0].xyz; let c = cos(frame.params[0].w); let s = sin(frame.params[0].w);
  // GLSL mat2(c,-s,s,c) * v (column-major)
  q = vec3f(c * q.x + s * q.z, q.y, -s * q.x + c * q.z);
  var r = vec2f(sd_box(q, vec3f(2.1, .55, .9)) - .15, 1000.);
  r = op_u(r, vec2f(sd_sphere(p - frame.params[1].xyz, .15), 1001.));
  return r;
}
fn material(p: vec3f, id: f32) -> Material {
  if (id < 999.5) { return mesh_material(id); }
  var m = Material(vec3f(0.), vec3f(0.), .3, 1.);
  if (id < 1000.5) { m.alb = vec3f(.8, .15, .1); }
  else { m.em = vec3f(1., .9, .7) * 60.; }
  return m;
}
fn is_direct_light(id: f32) -> bool { return id > 1000.5; }
fn sky(d: vec3f) -> vec3f {
  let h = clamp(d.y, 0., 1.);
  return mix(vec3f(1., .55, .3) * .9, vec3f(.12, .18, .4) * .8, pow(h, .5));
}
"#;

fn bind(t: &SceneTime) -> SceneUniforms {
    let (car, heading, lamp) = movers(t.time_ms);
    let mut u = SceneUniforms::default();
    u.params[0] = car.extend(heading);
    u.params[1] = lamp.extend(0.0);
    u.lights.sun_dir = sun();
    u.lights.sun_col = vec3(5.0, 2.6, 1.2);
    if t.light_on {
        u.lights.spheres.push(SphereLight { pos: lamp, r: 0.15, col: vec3(60.0, 54.0, 42.0) });
    }
    u
}

pub fn scene() -> Scene {
    Scene {
        key: "bistro-exterior",
        name: "Bistro exterior (glTF, 2.8M tris)",
        // filled in from the mesh (AABB + 5 cm)
        bounds: Bounds { min: Vec3::ZERO, size: Vec3::ZERO },
        probes: ProbeConfig { s0: 1.0, levels: 5, max_ray: Some(120.0), ..Default::default() },
        camera: CameraConfig { target: vec3(52.0, 2.5, 29.0), yaw: -1.35, pitch: 0.12, dist: 14.0, max_dist: Some(40.0), eye: None, bench: &[] },
        sdf: |_| 1e9,
        mesh: Some(MeshSpec {
            path: "proto/assets/bistro/exterior/BistroExterior.gltf",
            scale: 1.0,
            offset: Vec3::ZERO,
            sdf_res: 384,
            outside: &[[52.0, 2.5, 29.0], [60.0, 2.0, 55.0], [0.0, 42.0, 0.0]],
            emissive_scale: 6.0,
            clip_voxel: Some(0.1),
        }),
        wgsl: WGSL,
        bind,
        sdf_bounds: None,
        sdf_voxel: None,
        movers: vec![],
    }
}
