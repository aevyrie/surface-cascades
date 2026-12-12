//! A scene defined entirely by one .glb (`--scene assets/scenes/<name>.glb`, authored by tools/scenes/<name>.py):
//! geometry and materials through the mesh-scene path (mesh.rs, baked SDF), the camera from the glTF's first camera
//! node, and the lights:
//! - nodes tagged `{"light": "rect"}` in their extras: their emissive triangles form a planar rectangle, emitting
//!   along the triangles' normal with the emissive material's radiance (a RectLight),
//! - nodes tagged `{"light": "sphere"}`: a sphere (centre and radius from its vertices) with its material's radiance,
//! - a KHR_lights_punctual directional light: the sun, intensity = irradiance (W/m², exported with lighting mode RAW).
//! The tagged lights' materials are the scene's `is_direct_light` ids (mesh material index = SDF material id).
//! Static geometry is the glTF at its rest pose; animated nodes are not movers yet.

use super::*;
use bevy::math::{Mat4, Quat, Vec3};
use std::sync::OnceLock;

struct Loaded {
    uniforms: SceneUniforms,
}

static LOADED: OnceLock<Loaded> = OnceLock::new();

fn bind(_: &SceneTime) -> SceneUniforms {
    LOADED.get().expect("glTF scene not loaded").uniforms.clone()
}

fn leak(s: String) -> &'static str {
    Box::leak(s.into_boxed_str())
}

/// world-space emissive triangles of a node: (positions, material index, emission)
fn node_tris(node: &gltf::Node, xf: Mat4, bufs: &[gltf::buffer::Data]) -> Vec<([Vec3; 3], usize, Vec3)> {
    let mut out = vec![];
    let Some(mesh) = node.mesh() else { return out };
    for prim in mesh.primitives() {
        let m = prim.material();
        let em = Vec3::from_array(m.emissive_factor()) * m.emissive_strength().unwrap_or(1.0);
        let r = prim.reader(|b| Some(&bufs[b.index()]));
        let Some(pos) = r.read_positions() else { continue };
        let pos: Vec<Vec3> = pos.map(|p| xf.transform_point3(Vec3::from_array(p))).collect();
        let idx: Vec<u32> = match r.read_indices() {
            Some(i) => i.into_u32().collect(),
            None => (0..pos.len() as u32).collect(),
        };
        for t in idx.chunks_exact(3) {
            out.push(([pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]], m.index().unwrap_or(0), em));
        }
    }
    out
}

/// Rectangle spanned by planar triangles (the emitting ones), emitting along their normal.
fn rect_of(tris: &[[Vec3; 3]]) -> (Vec3, Vec3, Vec3) {
    let n = tris.iter().map(|t| (t[1] - t[0]).cross(t[2] - t[0])).sum::<Vec3>().normalize();
    // in-plane axes: of the triangles' edge directions, the one whose bounding rectangle is smallest (a quad's
    // diagonal would give a rectangle of twice the area)
    let pts: Vec<Vec3> = tris.iter().flatten().copied().collect();
    let bound = |a: Vec3| {
        let b = n.cross(a);
        let (mut lo, mut hi) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
        for p in &pts {
            let c = Vec3::new(p.dot(a), p.dot(b), p.dot(n));
            lo = lo.min(c);
            hi = hi.max(c);
        }
        (a, b, lo, hi)
    };
    let (a, b, lo, hi) = tris
        .iter()
        .flat_map(|t| [t[1] - t[0], t[2] - t[1], t[0] - t[2]])
        .map(|e| e - n * e.dot(n))
        .filter(|e| e.length() > 1e-6)
        .map(|e| bound(e.normalize()))
        .min_by(|x, y| ((x.3.x - x.2.x) * (x.3.y - x.2.y)).total_cmp(&((y.3.x - y.2.x) * (y.3.y - y.2.y))))
        .expect("degenerate rectangle light");
    let corner = a * lo.x + b * lo.y + n * (0.5 * (lo.z + hi.z));
    // e1 × e2 = (a × b) |e1||e2| = n |e1||e2|: emitting toward n
    (corner, a * (hi.x - lo.x), b * (hi.y - lo.y))
}

pub fn scene(path: &str) -> Scene {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let (doc, bufs, _) = gltf::import(root.join(path)).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut u = SceneUniforms::default();
    let mut direct: Vec<usize> = vec![];
    let mut cam: Option<(Vec3, Vec3)> = None;
    let mut stack: Vec<(gltf::Node, Mat4)> = doc.default_scene().or(doc.scenes().next()).expect("glTF without a scene").nodes().map(|n| (n, Mat4::IDENTITY)).collect();
    while let Some((node, parent)) = stack.pop() {
        let (t, r, s) = node.transform().decomposed();
        let xf = parent * Mat4::from_scale_rotation_translation(Vec3::from_array(s), Quat::from_array(r), Vec3::from_array(t));
        if node.camera().is_some() && cam.is_none() {
            cam = Some((xf.transform_point3(Vec3::ZERO), xf.transform_vector3(-Vec3::Z).normalize()));
        }
        if let Some(l) = node.light() {
            if let gltf::khr_lights_punctual::Kind::Directional = l.kind() {
                u.lights.sun_dir = xf.transform_vector3(Vec3::Z).normalize(); // the light shines along -z
                u.lights.sun_col = Vec3::from_array(l.color()) * l.intensity();
            }
        }
        let tag = node.extras().as_ref().and_then(|x| serde_json::from_str::<serde_json::Value>(x.get()).ok()).and_then(|v| v.get("light")?.as_str().map(String::from));
        if let Some(tag) = tag {
            let tris = node_tris(&node, xf, &bufs);
            let em: Vec<_> = tris.iter().filter(|t| t.2.max_element() > 0.0).collect();
            assert!(!em.is_empty(), "light node {:?} has no emissive triangles", node.name());
            let col = em[0].2;
            direct.extend(em.iter().map(|t| t.1));
            match tag.as_str() {
                "rect" => {
                    let (corner, e1, e2) = rect_of(&em.iter().map(|t| t.0).collect::<Vec<_>>());
                    u.lights.rects.push(RectLight { corner, e1, e2, col });
                }
                "sphere" => {
                    let pts: Vec<Vec3> = em.iter().flat_map(|t| t.0).collect();
                    let c = pts.iter().sum::<Vec3>() / pts.len() as f32;
                    let r = pts.iter().map(|p| (*p - c).length()).fold(0.0, f32::max);
                    u.lights.spheres.push(SphereLight { pos: c, r, col });
                }
                t => panic!("unknown light tag {t:?} on node {:?}", node.name()),
            }
        }
        stack.extend(node.children().map(|c| (c, xf)));
    }
    direct.sort();
    direct.dedup();
    let (eye, fw) = cam.expect("glTF scene without a camera");
    let ids = if direct.is_empty() { "false".to_string() } else { direct.iter().map(|i| format!("abs(id - {i}.) < .5")).collect::<Vec<_>>().join(" || ") };
    let wgsl = leak(format!(
        "fn scene_static(p: vec3f) -> vec2f {{ return sdf_baked(p); }}\n\
         fn scene_dynamic(p: vec3f) -> vec2f {{ return vec2f(1e9, -1.); }}\n\
         fn material(p: vec3f, id: f32) -> Material {{ return mesh_material(id); }}\n\
         fn is_direct_light(id: f32) -> bool {{ return {ids}; }}\n\
         fn sky(d: vec3f) -> vec3f {{ return vec3f(0.); }}\n"
    ));
    println!("glTF scene {path}: camera {eye:?} -> {fw:?}, {} rect / {} sphere lights, direct ids {direct:?}, rects {:?}, spheres {:?}", u.lights.rects.len(), u.lights.spheres.len(), u.lights.rects, u.lights.spheres);
    let _ = LOADED.set(Loaded { uniforms: u });
    let path = leak(path.to_string());
    Scene {
        key: path,
        name: path,
        bounds: Bounds { min: Vec3::ZERO, size: Vec3::ZERO }, // from the mesh
        probes: ProbeConfig::default(),
        // orbit pivot 1 m ahead of the camera (also a known-empty point for the bake's sign)
        camera: CameraConfig { target: eye + fw, yaw: 0.0, pitch: 0.0, dist: 1.0, max_dist: None, eye: Some(eye), bench: &[] },
        sdf: |_| 1e9,
        mesh: Some(MeshSpec { path, scale: 1.0, offset: Vec3::ZERO, sdf_res: 256, outside: &[], emissive_scale: 1.0, clip_voxel: None }),
        wgsl,
        bind,
        sdf_voxel: None,
        movers: vec![],
    }
}
