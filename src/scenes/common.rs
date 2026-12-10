//! Shared scene helpers: CPU SDF primitives with the same behaviour as the WGSL ones in
//! `shaders/scene_lib.wgsl` (port of proto/scenes/common.js).

use bevy::math::Vec3;

pub fn sd_box(p: Vec3, b: Vec3) -> f32 {
    let q = p.abs() - b;
    q.max(Vec3::ZERO).length() + q.x.max(q.y.max(q.z)).min(0.0)
}

pub fn sd_sphere(p: Vec3, r: f32) -> f32 {
    p.length() - r
}

/// GLSL `mod()`: x - y*floor(x/y). Same as WGSL `mod_f` in scene_lib.wgsl.
pub fn mod_f(x: f32, y: f32) -> f32 {
    x - y * (x / y).floor()
}

pub fn sd_capsule(p: Vec3, a: Vec3, b: Vec3, r: f32) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = (pa.dot(ba) / ba.dot(ba)).clamp(0.0, 1.0);
    (pa - ba * h).length() - r
}

/// Torus in the xz plane (axis y). Same as WGSL `sd_torus`.
pub fn sd_torus(p: Vec3, big_r: f32, r: f32) -> f32 {
    let qx = (p.x * p.x + p.z * p.z).sqrt() - big_r;
    (qx * qx + p.y * p.y).sqrt() - r
}
