//! Port of proto/scenes/bistro-interior.js: Amazon Lumberyard Bistro interior (wine), ~1.2M opaque triangles after
//! glass/water (BLEND) is skipped. Dark bar: low sun + sky through the windows, the glTF's emissive lamps (×6),
//! and a person-sized box walking through the room. frame.params: [0].xyz person.

use super::*;
use bevy::math::vec3;

fn sun() -> Vec3 {
    vec3(-0.55, 0.42, 0.6).normalize()
}
const PA: [f32; 2] = [3.8, -1.2];
const PB: [f32; 2] = [7.8, -4.6];

const WGSL: &str = r#"
fn scene_static(p: vec3f) -> vec2f { return sdf_baked(p); }
fn scene_dynamic(p: vec3f) -> vec2f {
  if (frame.light_on == 0u) { return vec2f(1e9, -1.); }
  return vec2f(sd_box(p - frame.params[0].xyz, vec3f(.25, .9, .18)) - .05, 1000.);
}
fn material(p: vec3f, id: f32) -> Material {
  if (id < 999.5) { return mesh_material(id); }
  return Material(vec3f(.7, .2, .15), vec3f(0.), .8, 0.);
}
fn is_direct_light(id: f32) -> bool { return false; }
fn sky(d: vec3f) -> vec3f { return mix(vec3f(1., .8, .6) * 1.5, vec3f(.3, .45, .9) * 1.2, clamp(d.y * 1.5, 0., 1.)); }
"#;

fn bind(t: &SceneTime) -> SceneUniforms {
    let s = (0.5 + 0.5 * (t.time_ms * 0.00025).sin()) as f32;
    let mut u = SceneUniforms::default();
    u.params[0] = vec3(PA[0] + (PB[0] - PA[0]) * s, 1.2, PA[1] + (PB[1] - PA[1]) * s).extend(0.0);
    u.lights.sun_dir = sun();
    u.lights.sun_col = vec3(9.0, 6.5, 4.2);
    u
}

pub fn scene() -> Scene {
    Scene {
        key: "bistro-interior",
        name: "Bistro interior (glTF, 1.2M tris)",
        bounds: Bounds { min: vec3(-3.05, 0.2, -20.45), size: vec3(23.05, 10.85, 28.55) },
        probes: ProbeConfig { s0: 0.25, levels: 5, max_ray: Some(30.0), ..Default::default() },
        camera: CameraConfig { target: vec3(5.5, 1.5, -2.5), yaw: 2.4, pitch: 0.15, dist: 4.0, max_dist: Some(10.0), eye: None, bench: &[] },
        sdf: |_| 1e9,
        mesh: Some(MeshSpec {
            path: "proto/assets/bistro/interior/BistroInterior_Wine.gltf",
            scale: 1.0,
            offset: Vec3::ZERO,
            sdf_res: 320,
            outside: &[[5.5, 1.5, -2.5]],
            emissive_scale: 6.0,
            clip_voxel: Some(0.04),
        }),
        wgsl: WGSL,
        bind,
        sdf_bounds: None,
        sdf_voxel: None,
        movers: vec![],
    }
}
