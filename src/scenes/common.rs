//! Shared scene helpers: CPU SDF primitives with the same behaviour as the WGSL ones in
//! `shaders/scene_lib.wgsl`.

use bevy::math::Vec3;

pub fn sd_box(p: Vec3, b: Vec3) -> f32 {
    let q = p.abs() - b;
    q.max(Vec3::ZERO).length() + q.x.max(q.y.max(q.z)).min(0.0)
}

pub fn sd_sphere(p: Vec3, r: f32) -> f32 {
    p.length() - r
}
