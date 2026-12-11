//! Uniformly scaled copy of an analytic scene (`--world-scale k`), for the scale-invariance test: geometry, bounds,
//! camera, sphere lights and movers scaled by k; the scene's own renderer settings (probe spacing, SDF voxel, LOD
//! range...) scaled with it. The WGSL scene functions are wrapped to evaluate the original at p / k. Radiance and
//! the sun are unchanged, so a renderer without absolute length constants gives the same image at any k.

use super::{Bounds, Pose, Scene, SceneTime, SceneUniforms};
use bevy::math::Vec3;
use std::sync::OnceLock;

struct Orig {
    k: f32,
    sdf: fn(Vec3) -> f32,
    bind: fn(&SceneTime) -> SceneUniforms,
    mover_sdf: Vec<Option<fn(Vec3) -> f32>>,
    mover_pose: Vec<fn(&SceneTime) -> Pose>,
}

static ORIG: OnceLock<Orig> = OnceLock::new();

fn o() -> &'static Orig {
    ORIG.get().expect("scaled scene not set up")
}

fn sdf(p: Vec3) -> f32 {
    let o = o();
    (o.sdf)(p / o.k) * o.k
}

fn bind(t: &SceneTime) -> SceneUniforms {
    let o = o();
    let mut u = (o.bind)(t);
    for s in &mut u.lights.spheres {
        s.pos *= o.k;
        s.r *= o.k;
    }
    u
}

macro_rules! mover_fns {
    ($($i:literal => $sdf:ident, $pose:ident;)*) => {
        $(
            fn $sdf(p: Vec3) -> f32 {
                let o = o();
                (o.mover_sdf[$i].unwrap())(p / o.k) * o.k
            }
            fn $pose(t: &SceneTime) -> Pose {
                let o = o();
                let mut p = (o.mover_pose[$i])(t);
                p.pos *= o.k;
                p
            }
        )*
        const MOVER_SDF: &[fn(Vec3) -> f32] = &[$($sdf),*];
        const MOVER_POSE: &[fn(&SceneTime) -> Pose] = &[$($pose),*];
    };
}
mover_fns! {
    0 => msdf0, mpose0; 1 => msdf1, mpose1; 2 => msdf2, mpose2; 3 => msdf3, mpose3;
    4 => msdf4, mpose4; 5 => msdf5, mpose5; 6 => msdf6, mpose6; 7 => msdf7, mpose7;
}

fn scale_bounds(b: Bounds, k: f32) -> Bounds {
    Bounds { min: b.min * k, size: b.size * k }
}

/// The scene scaled by k (analytic scenes only; call once per process).
pub fn scaled(mut s: Scene, k: f32) -> Scene {
    assert!(s.mesh.is_none(), "--world-scale: analytic scenes only");
    assert!(s.movers.len() <= MOVER_SDF.len(), "--world-scale: at most {} movers", MOVER_SDF.len());
    let orig = Orig {
        k,
        sdf: s.sdf,
        bind: s.bind,
        mover_sdf: s.movers.iter().map(|m| m.sdf).collect(),
        mover_pose: s.movers.iter().map(|m| m.pose).collect(),
    };
    if ORIG.set(orig).is_err() {
        panic!("--world-scale: scene already scaled");
    }
    s.sdf = sdf;
    s.bind = bind;
    s.bounds = scale_bounds(s.bounds, k);
    s.sdf_bounds = s.sdf_bounds.map(|b| scale_bounds(b, k));
    s.sdf_voxel = s.sdf_voxel.map(|v| v * k);
    let p = &mut s.probes;
    p.s0 *= k;
    p.offset *= k;
    p.l0 = p.l0.map(|v| v * k);
    p.max_ray = p.max_ray.map(|v| v * k);
    p.lod_r = p.lod_r.map(|v| v * k);
    let c = &mut s.camera;
    c.target *= k;
    c.dist *= k;
    c.max_dist = c.max_dist.map(|v| v * k);
    c.eye = c.eye.map(|v| v * k);
    for (i, m) in s.movers.iter_mut().enumerate() {
        m.bounds = m.bounds.map(|b| scale_bounds(b, k));
        if m.sdf.is_some() {
            m.sdf = Some(MOVER_SDF[i]);
        }
        m.pose = MOVER_POSE[i];
        m.s0 = m.s0.map(|v| v * k);
        m.offset = m.offset.map(|v| v * k);
    }
    // WGSL: the scene's position functions evaluated at p / k (distances scaled back by k)
    let w = s
        .wgsl
        .replacen("fn scene_static(p: vec3f)", "fn scene_static_u(p: vec3f)", 1)
        .replacen("fn scene_dynamic(p: vec3f)", "fn scene_dynamic_u(p: vec3f)", 1)
        .replacen("fn material(p: vec3f, id: f32)", "fn material_u(p: vec3f, id: f32)", 1);
    let w = format!(
        "{w}\nconst WORLD_K: f32 = {k:?};\n\
         fn scene_static(p: vec3f) -> vec2f {{ let r = scene_static_u(p / WORLD_K); return vec2f(r.x * WORLD_K, r.y); }}\n\
         fn scene_dynamic(p: vec3f) -> vec2f {{ let r = scene_dynamic_u(p / WORLD_K); return vec2f(r.x * WORLD_K, r.y); }}\n\
         fn material(p: vec3f, id: f32) -> Material {{ return material_u(p / WORLD_K, id); }}\n"
    );
    s.wgsl = Box::leak(w.into_boxed_str());
    s
}
