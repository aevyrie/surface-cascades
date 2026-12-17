//! A scene defined entirely by one .glb (`--scene assets/scenes/<name>.glb`, authored by tools/scenes/<name>.py):
//! geometry and materials through the mesh-scene path (mesh.rs, baked SDF), the cameras (the first in node order is
//! the scene's camera; all of them are camera presets by node name, `--room <name>`; a camera node's extras
//! `{"room": [min x, y, z, max x, y, z]}` give the box of what it views, which the orbit camera turns about; the
//! preset of the first animated camera follows its animation), the environment (the glTF
//! scene's extras `{"sky": [r, g, b]}`: uniform sky radiance, black without it; `{"bench": [[eye, target], ...]}`:
//! the benchmark's camera keyframes, as six numbers each; `{"exposure": k}`: the default exposure, 1.2 without it;
//! `{"probe_spacing": m}`: the level-0 probe spacing, 0.0625 m without it)
//! and the lights:
//! - nodes tagged `{"light": "rect"}` in their extras: their emissive triangles form a planar rectangle, emitting
//!   along the triangles' normal with the emissive material's radiance (a RectLight),
//! - nodes tagged `{"light": "sphere"}`: a sphere (centre and radius from its vertices) with its material's radiance,
//! - a KHR_lights_punctual directional light: the sun, intensity = irradiance (W/m², exported with lighting mode RAW).
//! Nodes tagged `{"probe_volume": true}` (empties drawn as a cube, half extent 1 in the node's frame) are probe
//! volumes: probes sit only on surfaces inside their union (scene_lib.probe_volume); without any, on every surface.
//! The tagged lights' materials are the scene's `is_direct_light` ids (mesh material index = SDF material id).
//! Nodes that an animation targets are movers (mesh movers: their triangles in the node's frame, posed each frame
//! from the glTF animation that Bevy plays, gltf_anim.rs); a tagged sphere light among them moves with its node.
//! Skinned meshes (glTF skins, skin.rs) are drawn skinned by the raster pass from the joint matrices of the same
//! animation, and are otherwise rigid segments, one per dominant joint, each a mesh mover posed by its joint; the
//! segments are the last movers.
//! Everything else is static geometry (mesh.rs leaves the animated nodes and the skinned meshes out).

use super::*;
use crate::fields::MeshSrc;
use bevy::math::{Mat3, Mat4, Quat, Vec3};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// at most this many rigid movers (the movers drawn by the raster, raster::MAX_MV), and movers in all with the skin
/// segments (the mesh-mover field limit, clipmap::MAXMV)
const MAX_RIGID: usize = 8;
const MAX_MOVERS: usize = 32;
/// at most this many segments per scene's skinned meshes; smaller segments (by area) join their parent joint's
const MAX_SEGMENTS: usize = 24;
const MIN_SEGMENT_AREA: f32 = 0.01;

struct MoverSrc {
    node: String,
    mesh: MeshSrc,
    /// sphere light carried by the mover: centre in the node's frame, radius, radiance
    light: Option<(Vec3, f32, Vec3)>,
    /// some material of the mover has a non-black base colour (it reflects light, so it gets probes)
    reflects: bool,
    /// a skin segment (node: its joint)
    skin: bool,
    /// tagged and emissive all over: every surface of it is a direct light
    all_light: bool,
}

struct Loaded {
    uniforms: SceneUniforms,
    movers: Vec<MoverSrc>,
    /// the movers' world-from-node rest poses
    rest: Vec<(Vec3, Mat3)>,
    /// skin joints: node name, inverse bind matrix, rest world transform
    joints: Vec<(String, Mat4, Mat4)>,
    skin: Option<crate::skin::SkinRaster>,
    /// rigid-segment error check of the skinned meshes
    check: Option<crate::skin::RigidCheck>,
}

// The loaded scene (the last `scene` call), until `unload`: what its movers, lights and cameras read each frame.
static LOADED: Mutex<Option<Arc<Loaded>>> = Mutex::new(None);
static CAMERA_NODE: Mutex<Option<String>> = Mutex::new(None);
static PRESETS: Mutex<&'static [(&'static str, CameraConfig)]> = Mutex::new(&[]);
static STILL: AtomicBool = AtomicBool::new(false);

fn loaded() -> Option<Arc<Loaded>> {
    LOADED.lock().unwrap().clone()
}

/// Forget the loaded scene (a scene switch, loader.rs), before the next one loads.
pub fn unload() {
    *LOADED.lock().unwrap() = None;
    *CAMERA_NODE.lock().unwrap() = None;
    *PRESETS.lock().unwrap() = &[];
}

/// The WGSL of the glTF scenes: their geometry and materials are the mesh's (the SDF provider's sdf_baked and
/// mesh_material, fields.wgsl's mesh movers), their sky and lights the scene uniforms' (`bind`): frame.params[0].xyz
/// = the sky's radiance, frame.params[1..8] = a bit per material id (bit i % 32 of word i / 32) that is a direct
/// light. One source per combination of two features, `WGSL[movers][lights]`: whether the scene has movers and
/// whether any of its surfaces is a direct light. A source without a feature leaves its code out of every pass
/// (evaluating no movers at run time costs about a tenth of the cascades', direct light's and view's time; shadow
/// marches that can meet a light's surface about a sixth of direct light's), and each pipeline is compiled at most
/// once per source for all scenes (shader_registry's pipe cache, the browser's shader cache).
macro_rules! gltf_wgsl {
    ($dynamic:literal, $light:literal) => {
        concat!(
            "fn scene_static(p: vec3f) -> vec2f { return sdf_baked(p); }
fn scene_dynamic(p: vec3f) -> vec2f { return ",
            $dynamic,
            "; }
fn material(p: vec3f, id: f32) -> Material { return mesh_material(id); }
fn is_direct_light(id: f32) -> bool {
",
            $light,
            "
}
fn sky(d: vec3f) -> vec3f { return frame.params[0].xyz; }
const MAX_LIGHT_ID: u32 = 896u;
"
        )
    };
    ($dynamic:literal) => {
        [
            gltf_wgsl!($dynamic, "  return false;"),
            gltf_wgsl!(
                $dynamic,
                "  if (id < -.5 || id >= f32(MAX_LIGHT_ID) - .5) { return false; }
  let i = u32(id + .5);
  return ((bitcast<u32>(frame.params[1u + i / 128u][(i / 32u) % 4u]) >> (i % 32u)) & 1u) != 0u;"
            ),
        ]
    };
}
pub const WGSL: [[&str; 2]; 2] = [gltf_wgsl!("vec2f(1e9, -1.)"), gltf_wgsl!("sdf_mesh_movers(p)")];
/// material ids that can be direct lights: the bits of frame.params[1..8] (WGSL)
const MAX_LIGHT_ID: usize = 896;

/// Name of the first camera node an animation moves (its preset follows the animation).
pub fn animated_camera() -> Option<String> {
    CAMERA_NODE.lock().unwrap().clone()
}

/// Keep the camera where the command line puts it (`--target`): called before the scene loads, the glTF's cameras
/// (its animation and its presets) then don't move it.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub fn still_camera() {
    STILL.store(true, Ordering::Relaxed);
}

/// The glb's cameras by node name, in node order (scenes::camera_presets: `--room <name>`, I key).
pub fn presets() -> &'static [(&'static str, CameraConfig)] {
    *PRESETS.lock().unwrap()
}

/// A camera at eye looking along fw; its target 1 m ahead is a known-empty point for the bake's sign and the centre
/// of the bench sweep (the interactive orbit turns about the centre of `room`, else of the scene, viewer.rs
/// `Controls::turn`).
fn orbit_at(eye: Vec3, fw: Vec3, yfov: f32, room: Option<Bounds>) -> CameraConfig {
    CameraConfig { target: eye + fw, yaw: 0.0, pitch: 0.0, dist: 1.0, max_dist: None, eye: Some(eye), bench: &[], yfov, room }
}

/// Names of the animated nodes that are movers, in mover order.
pub fn mover_nodes() -> Vec<String> {
    loaded().map_or(vec![], |l| l.movers.iter().map(|m| m.node.clone()).collect())
}

/// The movers' rest poses (world-from-node translation and rotation), in mover order.
pub fn rest_poses() -> Vec<(Vec3, Mat3)> {
    loaded().map_or(vec![], |l| l.rest.clone())
}

/// Mover i's pose at the frame's time (SceneTime::poses, written by gltf_anim.rs; the rest pose before that).
fn pose(i: usize, t: &SceneTime) -> Pose {
    let (pos, rot) = t.poses.get(i).copied().unwrap_or_else(|| loaded().expect("glTF scene not loaded").rest[i]);
    Pose { pos, rot, on: true }
}

/// Names of the skins' joint nodes, in joint order.
pub fn skin_joints() -> Vec<String> {
    loaded().map_or(vec![], |l| l.joints.iter().map(|j| j.0.clone()).collect())
}

/// The skinning matrices at the frame's time: joint world transform (SceneTime::joints; the rest pose before the
/// animation has posed it) × inverse bind matrix, per joint.
pub fn skin_matrices(t: &SceneTime) -> Vec<Mat4> {
    loaded().map_or(vec![], |l| l.joints.iter().enumerate().map(|(j, (_, ibm, rest))| *t.joints.get(j).unwrap_or(rest) * *ibm).collect())
}

/// How far the skin segments (rigid, posed by their joints) are from the skinned mesh at the frame's time: the largest
/// vertex offset (0 without skins).
pub fn skin_rigid_error(t: &SceneTime) -> f32 {
    loaded().and_then(|l| l.check.as_ref().map(|c| c.max_error(&skin_matrices(t)))).unwrap_or(0.0)
}

/// The skinned meshes' raster payload, when the scene has any.
pub fn skin_raster() -> Option<crate::skin::SkinRaster> {
    loaded().and_then(|l| l.skin.clone())
}

fn mesh(i: usize) -> MeshSrc {
    let l = loaded().expect("glTF scene not loaded");
    let m = &l.movers[i].mesh;
    MeshSrc { name: m.name.clone(), positions: m.positions.clone(), indices: m.indices.clone(), tri_mat: m.tri_mat.clone(), normals: m.normals.clone(), uvs: m.uvs.clone() }
}

macro_rules! per_mover {
    ($($i:literal)*) => {
        const POSE: [fn(&SceneTime) -> Pose; MAX_MOVERS] = [$(|t| pose($i, t)),*];
        const MESH: [fn() -> MeshSrc; MAX_MOVERS] = [$(|| mesh($i)),*];
    };
}
per_mover!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31);

fn bind(t: &SceneTime) -> SceneUniforms {
    let l = loaded().expect("glTF scene not loaded");
    let mut u = l.uniforms.clone();
    for (i, m) in l.movers.iter().enumerate() {
        if let Some((c, r, col)) = m.light {
            let p = pose(i, t);
            u.lights.spheres.push(SphereLight { pos: p.pos + p.rot * c, r, col });
        }
    }
    u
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

/// A mover's triangles in its node's frame, three vertices each, with the file's shading normals (zero where it has
/// none) and base-colour UVs.
fn node_local_mesh(node: &gltf::Node, bufs: &[gltf::buffer::Data]) -> MeshSrc {
    let mut s = MeshSrc { name: node.name().unwrap_or("mover").to_string(), positions: vec![], indices: vec![], tri_mat: vec![], normals: vec![], uvs: vec![] };
    let Some(mesh) = node.mesh() else { return s };
    for prim in mesh.primitives() {
        if prim.mode() != gltf::mesh::Mode::Triangles {
            continue;
        }
        let m = prim.material();
        let r = prim.reader(|b| Some(&bufs[b.index()]));
        let Some(pos) = r.read_positions() else { continue };
        let pos: Vec<Vec3> = pos.map(Vec3::from_array).collect();
        let nrm: Vec<Vec3> = r.read_normals().map_or(vec![Vec3::ZERO; pos.len()], |n| n.map(|n| Vec3::from_array(n).normalize_or_zero()).collect());
        let set = m.pbr_metallic_roughness().base_color_texture().map_or(0, |t| t.tex_coord());
        let uv: Vec<[f32; 2]> = r.read_tex_coords(set).map_or(vec![[0.0; 2]; pos.len()], |t| t.into_f32().collect());
        let idx: Vec<u32> = match r.read_indices() {
            Some(i) => i.into_u32().collect(),
            None => (0..pos.len() as u32).collect(),
        };
        for t in idx.chunks_exact(3) {
            let k = s.positions.len() as u32;
            for &i in t {
                s.positions.push(pos[i as usize]);
                s.normals.push(nrm[i as usize]);
                s.uvs.push(uv[i as usize]);
            }
            s.indices.push([k, k + 1, k + 2]);
            s.tri_mat.push(m.index().unwrap_or(0) as u16);
        }
    }
    s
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

/// The skinned meshes: their joints (name, inverse bind matrix, rest world transform), their raster payload, the
/// rigid-segment check, and one mover per segment (appended to `movers`, in its joint's bind frame, at the joint's
/// rest pose).
fn load_skins(
    doc: &gltf::Document,
    bufs: &[gltf::buffer::Data],
    skinned: &[gltf::Node],
    world: &[Mat4],
    movers: &mut Vec<MoverSrc>,
    poses: &mut Vec<(Vec3, Mat3)>,
) -> (Vec<(String, Mat4, Mat4)>, Option<crate::skin::SkinRaster>, Option<crate::skin::RigidCheck>) {
    if skinned.is_empty() {
        return (vec![], None, None);
    }
    let mut parent_node = vec![None; doc.nodes().len()];
    for n in doc.nodes() {
        for c in n.children() {
            parent_node[c.index()] = Some(n.index());
        }
    }
    let mut joints: Vec<(String, Mat4, Mat4)> = vec![];
    let mut joint_node: Vec<usize> = vec![];
    let mut sm = crate::skin::SkinMesh::default();
    for node in skinned {
        let skin = node.skin().unwrap();
        let base = joints.len() as u16;
        let ibm: Vec<Mat4> = match skin.reader(|b| Some(&bufs[b.index()])).read_inverse_bind_matrices() {
            Some(it) => it.map(|m| Mat4::from_cols_array_2d(&m)).collect(),
            None => vec![Mat4::IDENTITY; skin.joints().count()],
        };
        for (j, m) in skin.joints().zip(ibm) {
            joints.push((j.name().unwrap_or("joint").to_string(), m, world[j.index()]));
            joint_node.push(j.index());
        }
        for prim in node.mesh().unwrap().primitives() {
            if prim.mode() != gltf::mesh::Mode::Triangles {
                continue;
            }
            let r = prim.reader(|b| Some(&bufs[b.index()]));
            let (Some(pos), Some(js), Some(ws)) = (r.read_positions(), r.read_joints(0), r.read_weights(0)) else { continue };
            let v0 = sm.pos.len() as u32;
            sm.pos.extend(pos.map(Vec3::from_array));
            let nv = sm.pos.len() - v0 as usize;
            match r.read_normals() {
                Some(n) => sm.nrm.extend(n.map(Vec3::from_array)),
                None => sm.nrm.extend((0..nv).map(|_| Vec3::ZERO)),
            }
            let set = prim.material().pbr_metallic_roughness().base_color_texture().map_or(0, |t| t.tex_coord());
            match r.read_tex_coords(set) {
                Some(uv) => sm.uv.extend(uv.into_f32()),
                None => sm.uv.extend((0..nv).map(|_| [0.0, 0.0])),
            }
            sm.joints.extend(js.into_u16().map(|j| j.map(|k| k + base)));
            sm.weights.extend(ws.into_f32());
            sm.vmat.extend((0..nv).map(|_| prim.material().index().unwrap_or(0) as u32));
            let idx: Vec<u32> = match r.read_indices() {
                Some(i) => i.into_u32().collect(),
                None => (0..nv as u32).collect(),
            };
            sm.tris.extend(idx.chunks_exact(3).map(|t| [t[0] + v0, t[1] + v0, t[2] + v0]));
        }
    }
    // a joint's parent: the nearest ancestor node that is a joint
    let parent: Vec<Option<usize>> = joint_node
        .iter()
        .map(|&n| {
            let mut a = parent_node[n];
            while let Some(k) = a {
                if let Some(j) = joint_node.iter().position(|&x| x == k) {
                    return Some(j);
                }
                a = parent_node[k];
            }
            None
        })
        .collect();
    let max = MAX_SEGMENTS.min(MAX_MOVERS - movers.len()).max(1);
    let segs = sm.segments(&parent, max, MIN_SEGMENT_AREA);
    for (j, tris) in &segs {
        let local = sm.closed(tris, joints[*j].1);
        let mat = sm.vmat[sm.tris[tris[0]][0] as usize] as u16;
        let mut src = MeshSrc { name: joints[*j].0.clone(), positions: vec![], indices: vec![], tri_mat: vec![], normals: vec![], uvs: vec![] };
        for (k, t) in local.iter().enumerate() {
            src.positions.extend(t);
            src.indices.push([3 * k as u32, 3 * k as u32 + 1, 3 * k as u32 + 2]);
            src.tri_mat.push(mat);
        }
        let (_, rot, pos) = joints[*j].2.to_scale_rotation_translation();
        poses.push((pos, Mat3::from_quat(rot)));
        movers.push(MoverSrc { node: src.name.clone(), mesh: src, light: None, reflects: false, skin: true, all_light: false });
    }
    println!(
        "skin: {} joints, {} triangles, {} segments ({})",
        joints.len(),
        sm.tris.len(),
        segs.len(),
        segs.iter().map(|(j, t)| format!("{} {}", joints[*j].0, t.len())).collect::<Vec<_>>().join(", ")
    );
    let raster = sm.raster(joints.len());
    let check = sm.rigid_check(&segs);
    (joints, Some(raster), Some(check))
}

/// The scene of a glTF scene spec (`<file>.glb` or `<file>.glb#<scene>`, scenes::split_spec): the nodes, extras and
/// cameras of that glTF scene.
pub fn scene(spec: &str) -> Scene {
    let (path, gltf_scene) = super::split_spec(spec);
    // natively from the repository, on the web from the files prefetched before the app starts (main.rs)
    #[cfg(not(target_arch = "wasm32"))]
    let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(path);
    #[cfg(target_arch = "wasm32")]
    let file = std::path::PathBuf::from(path);
    let raw = crate::assets::read(&file).unwrap_or_else(|e| panic!("{e}"));
    let (doc, bufs, _) = gltf::import_slice(&raw).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut u = SceneUniforms::default();
    let mut direct: Vec<usize> = vec![];
    // every camera: (node index, name, eye, forward, animated, yfov, room); the first in node order is the scene's camera
    let mut cams: Vec<(usize, String, Vec3, Vec3, bool, f32, Option<Bounds>)> = vec![];
    let mut animated = vec![false; doc.nodes().len()];
    for a in doc.animations() {
        for c in a.channels() {
            animated[c.target().node().index()] = true;
        }
    }
    let mut movers: Vec<MoverSrc> = vec![];
    let mut volumes: Vec<Bounds> = vec![];
    let mut poses: Vec<(Vec3, Mat3)> = vec![];
    // world transform per node, and the skinned mesh nodes (posed by their joints, after the traversal)
    let mut world = vec![Mat4::IDENTITY; doc.nodes().len()];
    let mut skinned: Vec<gltf::Node> = vec![];
    let the_scene = crate::mesh::pick_scene(&doc, gltf_scene).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut stack: Vec<(gltf::Node, Mat4)> = the_scene.nodes().map(|n| (n, Mat4::IDENTITY)).collect();
    while let Some((node, parent)) = stack.pop() {
        let (t, r, s) = node.transform().decomposed();
        let xf = parent * Mat4::from_scale_rotation_translation(Vec3::from_array(s), Quat::from_array(r), Vec3::from_array(t));
        world[node.index()] = xf;
        if node.skin().is_some() && node.mesh().is_some() {
            skinned.push(node.clone());
            stack.extend(node.children().map(|c| (c, xf)));
            continue;
        }
        if let Some(cam) = node.camera() {
            let name = node.name().unwrap_or("camera").to_string();
            let yfov = match cam.projection() {
                gltf::camera::Projection::Perspective(p) => p.yfov(),
                gltf::camera::Projection::Orthographic(_) => 70f32.to_radians(),
            };
            // the box it views: extras {"room": [min x, y, z, max x, y, z]} (world coordinates)
            let ex = node.extras().as_ref().and_then(|x| serde_json::from_str::<serde_json::Value>(x.get()).ok());
            let room = ex.and_then(|v| {
                let c: Vec<f32> = v["room"].as_array()?.iter().filter_map(|x| x.as_f64().map(|x| x as f32)).collect();
                (c.len() == 6).then(|| Bounds { min: Vec3::new(c[0], c[1], c[2]), size: Vec3::new(c[3] - c[0], c[4] - c[1], c[5] - c[2]) })
            });
            cams.push((node.index(), name, xf.transform_point3(Vec3::ZERO), xf.transform_vector3(-Vec3::Z).normalize(), animated[node.index()], yfov, room));
        }
        if let Some(l) = node.light() {
            if let gltf::khr_lights_punctual::Kind::Directional = l.kind() {
                u.lights.sun_dir = xf.transform_vector3(Vec3::Z).normalize(); // the light shines along -z
                u.lights.sun_col = Vec3::from_array(l.color()) * l.intensity();
                // angular diameter: the light node's extras {"sun_angle": radians} (Blender's sun angle), else the sun's 0.53°
                let ex = node.extras().as_ref().and_then(|x| serde_json::from_str::<serde_json::Value>(x.get()).ok());
                u.lights.sun_angle = ex.and_then(|x| x["sun_angle"].as_f64()).map_or(0.53f32.to_radians(), |a| a as f32);
            }
        }
        if animated[node.index()] && node.mesh().is_some() {
            // a mover: its triangles in its own frame, posed by the animation (rest pose for now)
            assert!(movers.len() < MAX_RIGID, "more than {MAX_RIGID} animated nodes");
            let local = node_tris(&node, Mat4::IDENTITY, &bufs);
            let src = node_local_mesh(&node, &bufs);
            let tagged = node.extras().as_ref().is_some_and(|x| x.get().contains("\"sphere\""));
            let light = tagged.then(|| {
                let em: Vec<Vec3> = local.iter().filter(|t| t.2.max_element() > 0.0).flat_map(|t| t.0).collect();
                let c = em.iter().sum::<Vec3>() / em.len() as f32;
                (c, em.iter().map(|p| (*p - c).length()).fold(0.0, f32::max), local.iter().find(|t| t.2.max_element() > 0.0).unwrap().2)
            });
            if tagged {
                direct.extend(local.iter().filter(|t| t.2.max_element() > 0.0).map(|t| t.1));
            }
            let (_, rot, pos) = xf.to_scale_rotation_translation();
            poses.push((pos, Mat3::from_quat(rot)));
            let reflects = node.mesh().is_some_and(|m| {
                m.primitives().any(|p| {
                    let pbr = p.material().pbr_metallic_roughness();
                    pbr.base_color_texture().is_some() || pbr.base_color_factor()[..3].iter().any(|&c| c > 0.0)
                })
            });
            let all_light = tagged && local.iter().all(|t| t.2.max_element() > 0.0);
            movers.push(MoverSrc { node: src.name.clone(), mesh: src, light, reflects, skin: false, all_light });
            continue;
        }
        let ex = node.extras().as_ref().and_then(|x| serde_json::from_str::<serde_json::Value>(x.get()).ok());
        if ex.as_ref().is_some_and(|v| v.get("probe_volume").is_some_and(|b| b.as_bool().unwrap_or(false) || b.as_f64().is_some_and(|x| x != 0.0))) {
            // a probe volume: the node's unit cube (an empty drawn as a cube, half extent 1) in world space
            let corners = (0..8).map(|i| xf.transform_point3(Vec3::new([-1.0, 1.0][i & 1], [-1.0, 1.0][(i >> 1) & 1], [-1.0, 1.0][i >> 2])));
            let (lo, hi) = corners.fold((Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)), |(lo, hi), p| (lo.min(p), hi.max(p)));
            volumes.push(Bounds { min: lo, size: hi - lo });
            continue;
        }
        let tag = ex.and_then(|v| v.get("light")?.as_str().map(String::from));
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
    let (joints, skin, check) = load_skins(&doc, &bufs, &skinned, &world, &mut movers, &mut poses);
    direct.sort();
    direct.dedup();
    cams.sort_by_key(|c| c.0);
    let extras = the_scene.extras().as_ref().and_then(|x| serde_json::from_str::<serde_json::Value>(x.get()).ok()).unwrap_or_default();
    let num = |v: &serde_json::Value| v.as_f64().map(|x| x as f32);
    // environment: the scene's extras {"sky": [r, g, b]}, uniform radiance in every direction (black without it)
    let sky = (|| Some(Vec3::new(num(&extras["sky"][0])?, num(&extras["sky"][1])?, num(&extras["sky"][2])?)))().unwrap_or(Vec3::ZERO);
    // level-0 probe spacing: the scene's extras {"probe_spacing": m} (a per-scene renderer parameter, kept from the
    // analytic scenes until the spacing follows from the scene; tools/invariants.py knobs lists the scenes setting it)
    let probes = ProbeConfig { s0: num(&extras["probe_spacing"]).unwrap_or(ProbeConfig::default().s0), volumes: volumes.leak(), ..Default::default() };
    // default exposure: the scene's extras {"exposure": k}
    let exposure = num(&extras["exposure"]).unwrap_or(1.2);
    // benchmark camera path: the scene's extras {"bench": [[eye x, y, z, target x, y, z], ...]}
    let bench: Vec<([f32; 3], [f32; 3])> = extras["bench"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|k| {
            let c: Vec<f32> = k.as_array()?.iter().filter_map(num).collect();
            (c.len() == 6).then(|| ([c[0], c[1], c[2]], [c[3], c[4], c[5]]))
        })
        .collect();
    let (_, _, eye, fw, _, yfov0, room0) = *cams.first().expect("glTF scene without a camera");
    if !STILL.load(Ordering::Relaxed) {
        *CAMERA_NODE.lock().unwrap() = cams.iter().find(|c| c.4).map(|c| c.1.clone());
        let presets: Vec<(&'static str, CameraConfig)> = cams.iter().map(|(_, n, e, f, _, y, r)| (&*leak(n.clone()), orbit_at(*e, *f, *y, *r))).collect();
        *PRESETS.lock().unwrap() = presets.leak();
    }
    u.params[0] = sky.extend(0.0);
    for &i in &direct {
        assert!(i < MAX_LIGHT_ID, "{path}: direct light material {i}: the light ids are limited to {MAX_LIGHT_ID}");
        let w = &mut u.params[1 + i / 128][(i / 32) % 4];
        *w = f32::from_bits(w.to_bits() | 1 << (i % 32));
    }
    println!("glTF scene {path}: camera {eye:?} -> {fw:?}, {} rect / {} sphere lights, direct ids {direct:?}, rects {:?}, spheres {:?}", u.lights.rects.len(), u.lights.spheres.len(), u.lights.rects, u.lights.spheres);
    let mover_defs: Vec<MoverDef> = movers
        .iter()
        .enumerate()
        .map(|(i, m)| MoverDef {
            name: leak(m.node.clone()),
            mat: m.mesh.tri_mat[0] as f32,
            bounds: None,
            sdf: None,
            pose: POSE[i],
            s0: None,
            offset: None,
            mesh: Some(MESH[i]),
            probes: m.reflects,
            skin: m.skin,
            direct_light: m.all_light,
        })
        .collect();
    *LOADED.lock().unwrap() = Some(Arc::new(Loaded { uniforms: u, movers, rest: poses, joints, skin, check }));
    let (path, gltf_scene, spec) = (leak(path.to_string()), gltf_scene.map(|s| leak(s.to_string())), leak(spec.to_string()));
    Scene {
        key: spec,
        name: spec,
        bounds: Bounds { min: Vec3::ZERO, size: Vec3::ZERO }, // from the mesh
        probes,
        camera: CameraConfig { bench: bench.leak(), ..orbit_at(eye, fw, yfov0, room0) },
        sdf: |_| 1e9,
        mesh: Some(MeshSpec { path, gltf_scene, scale: 1.0, offset: Vec3::ZERO, outside: &[], emissive_scale: 1.0, clip_voxel: None }),
        wgsl: WGSL[!mover_defs.is_empty() as usize][!direct.is_empty() as usize],
        bind,
        sdf_voxel: None,
        movers: mover_defs,
        exposure,
        direct_ids: direct,
    }
}
