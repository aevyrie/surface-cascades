//! A scene defined entirely by one .glb (`--scene assets/scenes/<name>.glb`, authored by tools/scenes/<name>.py):
//! geometry and materials through the mesh-scene path (mesh.rs, per-mesh fields), the cameras (the first in node order is
//! the scene's camera; all of them are camera presets by node name, `--room <name>`; a camera node's extras
//! `{"room": [min x, y, z, max x, y, z]}` give the box of what it views, which the orbit camera turns about; the
//! preset of the first animated camera follows its animation), the environment (the glTF
//! scene's extras `{"sky": [r, g, b]}`: uniform sky radiance, black without it; `{"bench": [[eye, target], ...]}`:
//! the benchmark's camera keyframes, as six numbers each; `{"exposure": k}`: the default exposure, 1.2 without it;
//! `{"probe_spacing": m}`: the level-0 probe spacing, 0.0625 m without it)
//! and the lights:
//! - nodes tagged `{"light": "rect"}` in their extras: their emissive triangles, a flat emitter
//!   (a rectangle, a disc), give a RectLight: the smallest rectangle around them, emitting along their normal with
//!   the emissive material's radiance times their area (seen along that normal) over the rectangle's, so its power
//!   is theirs,
//! - untagged flat glowing rectangles with something close behind them, while there is room for more RectLights (`Glow`),
//! - nodes tagged `{"light": "sphere"}`: a sphere (centre and radius from its vertices) with its material's radiance,
//! - a KHR_lights_punctual directional light: the sun, intensity = irradiance (W/m², exported with lighting mode RAW).
//! Nodes tagged `{"probe_volume": true}` (empties drawn as a cube, half extent 1 in the node's frame) are probe
//! volumes: probes sit only on surfaces inside their union (scene_lib.probe_volume); without any, on every surface.
//! These lights' materials are the scene's `is_direct_light` ids (mesh material index = SDF material id).
//! Nodes that an animation targets are movers (mesh movers: their triangles in the node's frame, posed each frame
//! from the glTF animation that Bevy plays, gltf_anim.rs); a tagged sphere light among them moves with its node.
//! Skinned meshes (glTF skins, skin.rs) are drawn skinned by the raster pass from the joint matrices of the same
//! animation, and nowhere else: they are in no distance field and have no probes. Rigid meshes on a skin's
//! joints (a helmet on the head bone) are drawn with them.
//! Everything else is static geometry (mesh.rs leaves the animated nodes and the skinned meshes out).

use super::*;
use crate::fields::MeshSrc;
use bevy::math::{Mat3, Mat4, Quat, Vec3};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// at most this many movers (the movers drawn by the raster, raster::MAX_MV)
const MAX_MOVERS: usize = crate::raster::MAX_MV;

struct MoverSrc {
    node: String,
    mesh: MeshSrc,
    /// sphere light carried by the mover: centre in the node's frame, radius, radiance
    light: Option<(Vec3, f32, Vec3)>,
    /// some material of the mover has a non-black base colour (it reflects light, so it gets probes)
    reflects: bool,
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
    bodies: Vec<crate::skin::Body>,
    /// the file has animations (Bevy plays them: gltf_anim.rs)
    animated: bool,
    /// the material of the wall that setting `rainbow` paints
    rainbow: Option<usize>,
}

/// The material (its row in the scene's table) of the wall that setting `rainbow` paints: the zoo's red one, in 2.1.
pub fn rainbow_wall() -> Option<usize> {
    loaded()?.rainbow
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
    *crate::walk::FIELD.lock().unwrap() = None;
}

/// The WGSL of the glTF scenes: their geometry and materials are the mesh's (the SDF provider's sdf_baked and
/// mesh_material, fields.wgsl's mesh movers), their sky and lights the scene uniforms' (`bind`): frame.params[0].xyz
/// = the sky's radiance and .w the turn of its map (common.wgsl sky_light). One source per combination of two features, `WGSL[movers][lights]`: whether the scene has movers and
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
fn sky(d: vec3f, w: f32) -> vec3f { return sky_light(d, w); }
"
        )
    };
    ($dynamic:literal) => {
        [
            gltf_wgsl!($dynamic, "  return false;"),
            gltf_wgsl!(
                $dynamic,
                "  return id > -.5 && mesh_glow(id) == GLOW_DIRECT;"
            ),
        ]
    };
}
pub const WGSL: [[&str; 2]; 2] = [gltf_wgsl!("vec2f(1e9, -1.)"), gltf_wgsl!("sdf_mesh_movers(p)")];

/// Whether the loaded glTF has animations, which Bevy plays (main.rs, gltf_anim.rs).
pub fn animated() -> bool {
    loaded().is_some_and(|l| l.animated)
}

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

/// A camera at eye looking along fw; its target 1 m ahead is the centre of the bench sweep (the interactive orbit
/// turns about the centre of `room`, else of the scene, viewer.rs `Controls::turn`).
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

/// The skinned meshes' raster payload, when the scene has any.
pub fn skin_raster() -> Option<crate::skin::SkinRaster> {
    loaded().and_then(|l| l.skin.clone())
}

/// The skinned meshes' bodies (skin.rs).
pub fn skin_bodies() -> Vec<crate::skin::Body> {
    loaded().map_or(vec![], |l| l.bodies.clone())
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
per_mover!(0 1 2 3 4 5 6 7);

fn bind(t: &SceneTime) -> SceneUniforms {
    let l = loaded().expect("glTF scene not loaded");
    let mut u = l.uniforms.clone();
    for (i, m) in l.movers.iter().enumerate() {
        if let Some((c, r, col)) = m.light {
            let p = pose(i, t);
            u.lights.spheres.push(SphereLight::new(p.pos + p.rot * c, r, col));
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

/// Gives every mover a first material that is no other mover's first (the id its surface has in the field, by which its
/// probes are found) and not in `taken`: one that isn't free gets a copy, numbered from `next` on. The copied materials,
/// in order.
fn own_materials(meshes: &mut [&mut MeshSrc], mut taken: Vec<u16>, next: u16) -> Vec<u16> {
    let mut copies = vec![];
    for s in meshes {
        let Some(&first) = s.tri_mat.first() else { continue };
        if taken.contains(&first) {
            let own = next + copies.len() as u16;
            s.tri_mat.iter_mut().filter(|m| **m == first).for_each(|m| *m = own);
            copies.push(first);
        } else {
            taken.push(first);
        }
    }
    copies
}

/// The untagged surfaces that glow, by material: a hit's id tells its material alone, so all of a material's glow is light
/// of its own (`is_direct_light`) or none.
#[derive(Default)]
struct Glow {
    /// each material's rectangles: the light it would give and its node
    rects: std::collections::BTreeMap<usize, Vec<(RectLight, usize)>>,
    /// the materials that also glow otherwise: on another shape, by a texture, or on something that moves
    other: std::collections::BTreeSet<usize>,
    /// each material's glowing triangles that stand still, and the materials that also glow by a texture or on something that moves and is no moving object
    solid: std::collections::BTreeMap<usize, Vec<[Vec3; 3]>>,
    loose: std::collections::BTreeSet<usize>,
}

impl Glow {
    /// Adds a node's glowing primitives; `fixed`: the node never moves, `mover`: it is a moving object (its mesh is added later).
    fn add(&mut self, node: &gltf::Node, xf: Mat4, bufs: &[gltf::buffer::Data], fixed: bool, mover: bool) {
        for prim in node.mesh().iter().flat_map(|m| m.primitives()) {
            let m = prim.material();
            let col = Vec3::from_array(m.emissive_factor()) * m.emissive_strength().unwrap_or(1.0);
            let Some(id) = m.index().filter(|_| col.max_element() > 0.0) else { continue };
            let flat = fixed && m.emissive_texture().is_none() && prim.mode() == gltf::mesh::Mode::Triangles;
            if m.emissive_texture().is_some() || !fixed && !mover {
                self.loose.insert(id);
            } else if flat {
                self.solid.entry(id).or_default().extend(triangles(&prim, xf, bufs));
            }
            match flat.then(|| quad(&prim, xf, bufs)).flatten() {
                Some((corner, e1, e2)) => self.rects.entry(id).or_default().push((RectLight::new(corner, e1, e2, col), node.index())),
                None => {
                    self.other.insert(id);
                }
            }
        }
    }

    /// The materials that become lights, with their rectangles: those with the brightest rectangle first (radiance times
    /// area), each that still fits in `room`. The ones in `lights` (a tagged light has them) are lights already, so they
    /// come before the rest.
    fn lights(mut self, lights: &[usize], room: usize, covered: impl Fn(&RectLight) -> bool) -> Vec<(usize, Vec<RectLight>)> {
        let power = |l: &RectLight| l.col.dot(Vec3::new(0.2126, 0.7152, 0.0722)) * l.e1.cross(l.e2).length();
        self.rects.retain(|m, r| !self.other.contains(m) && r.len() <= room && r.iter().all(|(l, _)| covered(l)));
        let mut all: Vec<_> = self.rects.into_iter().collect();
        for (_, r) in &mut all {
            r.sort_by(|a, b| power(&b.0).total_cmp(&power(&a.0)).then(a.1.cmp(&b.1)));
        }
        all.sort_by(|a, b| lights.contains(&b.0).cmp(&lights.contains(&a.0)).then(power(&b.1[0].0).total_cmp(&power(&a.1[0].0))));
        let mut left = room;
        all.retain(|(_, r)| {
            let fits = r.len() <= left;
            left -= if fits { r.len() } else { 0 };
            fits
        });
        all.into_iter().map(|(m, r)| (m, r.into_iter().map(|(l, _)| l).collect())).collect()
    }
}

/// A primitive's triangles in the world.
fn triangles(prim: &gltf::Primitive, xf: Mat4, bufs: &[gltf::buffer::Data]) -> Vec<[Vec3; 3]> {
    let r = prim.reader(|b| Some(&bufs[b.index()]));
    let Some(pos) = r.read_positions() else { return vec![] };
    let pos: Vec<Vec3> = pos.map(|p| xf.transform_point3(Vec3::from_array(p))).collect();
    let idx: Vec<u32> = match r.read_indices() {
        Some(i) => i.into_u32().collect(),
        None => (0..pos.len() as u32).collect(),
    };
    idx.chunks_exact(3).map(|t| [pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]]).collect()
}

/// The rectangle that a primitive is, if it is one: two triangles that fill the rectangle around them.
fn quad(prim: &gltf::Primitive, xf: Mat4, bufs: &[gltf::buffer::Data]) -> Option<(Vec3, Vec3, Vec3)> {
    let r = prim.reader(|b| Some(&bufs[b.index()]));
    let pos: Vec<Vec3> = r.read_positions()?.map(|p| xf.transform_point3(Vec3::from_array(p))).collect();
    let idx: Vec<u32> = match r.read_indices() {
        Some(i) => i.into_u32().collect(),
        None => (0..pos.len() as u32).collect(),
    };
    let tris: Vec<[Vec3; 3]> = idx.chunks_exact(3).map(|t| [pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]]).collect();
    let areas: Vec<Vec3> = tris.iter().map(|t| 0.5 * (t[1] - t[0]).cross(t[2] - t[0])).collect();
    let area = areas.iter().sum::<Vec3>().length();
    if tris.len() != 2 || areas.iter().any(|a| a.length() <= 1e-3 * area) || area.is_nan() || area <= 0.0 {
        return None;
    }
    let (corner, e1, e2) = rect_of(&tris);
    let n = e1.cross(e2).normalize();
    let thick = tris.iter().flatten().map(|p| (*p - corner).dot(n).abs()).fold(0.0, f32::max);
    // (two triangles that lie one on the other fill it too: their corners don't span its four)
    let fills = (area / e1.cross(e2).length() - 1.0).abs() < 0.01 && thick < 0.01 * e1.length().min(e2.length());
    let corners = [corner, corner + e1, corner + e2, corner + e1 + e2];
    let near = 0.02 * (e1 + e2).length();
    (fills && corners.iter().all(|c| tris.iter().flatten().any(|p| (*p - *c).length() < near))).then_some((corner, e1, e2))
}

/// Whether something stands close behind the whole of a rectangle, within a tenth of its shorter side: a RectLight shines
/// one way, and what a free sheet sends the other way would be lost.
fn covered(l: &RectLight, nodes: &[(gltf::Node, Mat4)], bufs: &[gltf::buffer::Data]) -> bool {
    let n = l.e1.cross(l.e2).normalize();
    let reach = 0.1 * l.e1.length().min(l.e2.length());
    // the middle and four points near the corners, from just behind it
    let from = [(0.5, 0.5), (0.1, 0.1), (0.9, 0.1), (0.1, 0.9), (0.9, 0.9)].map(|(a, b)| l.corner + l.e1 * a + l.e2 * b - n * (0.01 * reach));
    let (lo, hi) = from.iter().flat_map(|p| [*p, *p - n * reach]).fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(lo, hi), p| (lo.min(p), hi.max(p)));
    let mut met = [false; 5];
    for (node, xf) in nodes {
        for prim in node.mesh().iter().flat_map(|m| m.primitives()).filter(|p| p.mode() == gltf::mesh::Mode::Triangles) {
            let b = prim.bounding_box();
            let (c, h) = (0.5 * (Vec3::from_array(b.min) + Vec3::from_array(b.max)), 0.5 * (Vec3::from_array(b.max) - Vec3::from_array(b.min)));
            let (c, m) = (xf.transform_point3(c), Mat3::from_mat4(*xf));
            let h = m.x_axis.abs() * h.x + m.y_axis.abs() * h.y + m.z_axis.abs() * h.z;
            if (c - h).cmpgt(hi).any() || (c + h).cmplt(lo).any() {
                continue;
            }
            let r = prim.reader(|b| Some(&bufs[b.index()]));
            let Some(pos) = r.read_positions() else { continue };
            let pos: Vec<Vec3> = pos.map(|p| xf.transform_point3(Vec3::from_array(p))).collect();
            let idx: Vec<u32> = match r.read_indices() {
                Some(i) => i.into_u32().collect(),
                None => (0..pos.len() as u32).collect(),
            };
            for t in idx.chunks_exact(3) {
                let [a, b, c] = [pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]];
                for (p, met) in from.iter().zip(&mut met) {
                    *met = *met || meets(*p, -n, reach, [a, b, c]);
                }
            }
        }
    }
    met.iter().all(|m| *m)
}

/// Whether a ray from p along d meets the triangle within `reach`.
fn meets(p: Vec3, d: Vec3, reach: f32, [a, b, c]: [Vec3; 3]) -> bool {
    let (e1, e2, s) = (b - a, c - a, p - a);
    let (h, q) = (d.cross(e2), s.cross(e1));
    let det = e1.dot(h);
    let (u, v, t) = (s.dot(h) / det, d.dot(q) / det, e2.dot(q) / det);
    det != 0.0 && u >= 0.0 && v >= 0.0 && u + v <= 1.0 && (0.0..=reach).contains(&t)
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

/// Per node, whether an animation moves it: its own or that of a node above it.
fn moving(scene: &gltf::Scene, animated: &[bool]) -> Vec<bool> {
    let mut out = animated.to_vec();
    let mut stack: Vec<gltf::Node> = scene.nodes().collect();
    while let Some(node) = stack.pop() {
        for c in node.children() {
            out[c.index()] |= out[node.index()];
            stack.push(c);
        }
    }
    out
}

/// The rigid meshes that hang below a skin's joint and move with it alone (a helmet on the head bone), with that joint's
/// node: no mesh of their own skin, no animation of their own or on a node between.
fn on_joints<'a>(doc: &'a gltf::Document, scene: &gltf::Scene<'a>, animated: &[bool]) -> Vec<(gltf::Node<'a>, gltf::Node<'a>)> {
    let mut is_joint = vec![false; animated.len()];
    for j in doc.skins().flat_map(|s| s.joints().collect::<Vec<_>>()) {
        is_joint[j.index()] = true;
    }
    let mut out = vec![];
    // (node, the joint it moves with, whether an animation moves it)
    let mut stack: Vec<(gltf::Node, Option<gltf::Node>, bool)> = scene.nodes().map(|n| (n, None, false)).collect();
    while let Some((node, over, moves)) = stack.pop() {
        let i = node.index();
        if let Some(j) = over.clone().filter(|_| moves && !animated[i] && !is_joint[i] && node.mesh().is_some() && node.skin().is_none()) {
            out.push((node.clone(), j));
        }
        let over = if is_joint[i] { Some(node.clone()) } else { over.filter(|_| !animated[i]) };
        stack.extend(node.children().map(|c| (c, over.clone(), moves || animated[i])));
    }
    out
}

/// The skinned meshes and the rigid ones on a skin's joints (`on_joints`): the joints (node name, inverse bind matrix,
/// rest world transform), each skin's once for all its meshes, then one for each rigid mesh, which moves with its
/// joint's node from its own place on it; the meshes' raster payload and their bodies.
#[allow(clippy::type_complexity)]
fn load_skins(
    bufs: &[gltf::buffer::Data],
    skinned: &[gltf::Node],
    rigid: &[(gltf::Node, gltf::Node)],
    world: &[Mat4],
) -> (Vec<(String, Mat4, Mat4)>, Option<crate::skin::SkinRaster>, Vec<crate::skin::Body>) {
    if skinned.is_empty() && rigid.is_empty() {
        return (vec![], None, vec![]);
    }
    let name = |n: &gltf::Node| n.name().unwrap_or("joint").to_string();
    let mut joints: Vec<(String, Mat4, Mat4)> = vec![];
    let mut sm = crate::skin::SkinMesh::default();
    // of each joint, its node and the joint it hangs from
    let (mut nodes, mut parent): (Vec<usize>, Vec<Option<usize>>) = (vec![], vec![]);
    // the first joint of each skin listed so far
    let mut first: std::collections::HashMap<usize, u16> = Default::default();
    for node in skinned {
        let skin = node.skin().unwrap();
        let base = *first.entry(skin.index()).or_insert_with(|| {
            let base = joints.len() as u16;
            let ibm: Vec<Mat4> = match skin.reader(|b| Some(&bufs[b.index()])).read_inverse_bind_matrices() {
                Some(it) => it.map(|m| Mat4::from_cols_array_2d(&m)).collect(),
                None => vec![Mat4::IDENTITY; skin.joints().count()],
            };
            let of: Vec<gltf::Node> = skin.joints().collect();
            let over = |j: &gltf::Node| of.iter().position(|p| p.children().any(|c| c.index() == j.index()));
            parent.extend(of.iter().map(|j| over(j).map(|p| p + base as usize)));
            nodes.extend(of.iter().map(|j| j.index()));
            joints.extend(skin.joints().zip(ibm).map(|(j, m)| (name(&j), m, world[j.index()])));
            base
        });
        add_mesh(&mut sm, node, bufs, Hold::Skin(base));
    }
    for (node, joint) in rigid {
        let rest = world[joint.index()];
        parent.push(nodes.iter().position(|&n| n == joint.index()));
        nodes.push(joint.index());
        joints.push((name(joint), rest.inverse() * world[node.index()], rest));
        add_mesh(&mut sm, node, bufs, Hold::Joint(joints.len() as u16 - 1));
    }
    let rest: Vec<Mat4> = joints.iter().map(|(_, ibm, rest)| *rest * *ibm).collect();
    let bodies = crate::skin::bodies(&sm, &rest, &parent);
    println!("skin: {} joints, {} triangles, bodies of {:?} bones", joints.len(), sm.tris.len(), bodies.iter().map(|b| b.bones.len()).collect::<Vec<_>>());
    let raster = sm.raster(joints.len());
    (joints, Some(raster), bodies)
}

/// What holds a mesh's vertices: their own joints and weights, counted from the skin's first joint; or one joint.
enum Hold {
    Skin(u16),
    Joint(u16),
}

fn add_mesh(sm: &mut crate::skin::SkinMesh, node: &gltf::Node, bufs: &[gltf::buffer::Data], hold: Hold) {
    for prim in node.mesh().unwrap().primitives() {
        if prim.mode() != gltf::mesh::Mode::Triangles {
            continue;
        }
        let r = prim.reader(|b| Some(&bufs[b.index()]));
        let Some(pos) = r.read_positions() else { continue };
        let v0 = sm.pos.len() as u32;
        let nv = pos.len();
        match hold {
            Hold::Skin(base) => {
                let (Some(js), Some(ws)) = (r.read_joints(0), r.read_weights(0)) else { continue };
                sm.joints.extend(js.into_u16().map(|j| j.map(|k| k + base)));
                sm.weights.extend(ws.into_f32());
            }
            Hold::Joint(j) => {
                sm.joints.extend((0..nv).map(|_| [j, 0, 0, 0]));
                sm.weights.extend((0..nv).map(|_| [1.0, 0.0, 0.0, 0.0]));
            }
        }
        sm.pos.extend(pos.map(Vec3::from_array));
        match r.read_normals() {
            Some(n) => sm.nrm.extend(n.map(Vec3::from_array)),
            None => sm.nrm.extend((0..nv).map(|_| Vec3::ZERO)),
        }
        let set = prim.material().pbr_metallic_roughness().base_color_texture().map_or(0, |t| t.tex_coord());
        match r.read_tex_coords(set) {
            Some(uv) => sm.uv.extend(uv.into_f32()),
            None => sm.uv.extend((0..nv).map(|_| [0.0, 0.0])),
        }
        sm.vmat.extend((0..nv).map(|_| prim.material().index().unwrap_or(0) as u32));
        let idx: Vec<u32> = match r.read_indices() {
            Some(i) => i.into_u32().collect(),
            None => (0..nv as u32).collect(),
        };
        sm.tris.extend(idx.chunks_exact(3).map(|t| [t[0] + v0, t[1] + v0, t[2] + v0]));
    }
}

/// The scene of a glTF scene spec (`<file>.glb` or `<file>.glb#<scene>`, scenes::split_spec): the nodes, extras and
/// cameras of that glTF scene.
pub fn scene(spec: &str) -> Scene {
    let (path, gltf_scene) = super::split_spec(spec);
    // natively from the repository, on the web from the files prefetched before the app starts (main.rs), or the
    // file a procedural scene made (assets.rs provide)
    let file = crate::assets::file(path);
    let raw = crate::assets::read(&file).unwrap_or_else(|e| panic!("{e}"));
    let gltf::Gltf { document: doc, blob } = gltf::Gltf::from_slice(&raw).unwrap_or_else(|e| panic!("{path}: {e}"));
    let bufs = gltf::import_buffers(&doc, None, blob).unwrap_or_else(|e| panic!("{path}: {e}"));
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
    // the untagged surfaces that glow, and the nodes that stand still
    let mut glow = Glow::default();
    let mut still: Vec<(gltf::Node, Mat4)> = vec![];
    let the_scene = crate::mesh::pick_scene(&doc, gltf_scene).unwrap_or_else(|e| panic!("{path}: {e}"));
    let moves = moving(&the_scene, &animated);
    let mut stack: Vec<(gltf::Node, Mat4)> = the_scene.nodes().map(|n| (n, Mat4::IDENTITY)).collect();
    while let Some((node, parent)) = stack.pop() {
        let (t, r, s) = node.transform().decomposed();
        let xf = parent * Mat4::from_scale_rotation_translation(Vec3::from_array(s), Quat::from_array(r), Vec3::from_array(t));
        world[node.index()] = xf;
        if node.skin().is_some() && node.mesh().is_some() {
            glow.add(&node, xf, &bufs, false, false);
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
            assert!(movers.len() < MAX_MOVERS, "more than {MAX_MOVERS} animated nodes");
            let local = node_tris(&node, Mat4::IDENTITY, &bufs);
            let src = node_local_mesh(&node, &bufs);
            let tagged = node.extras().as_ref().is_some_and(|x| x.get().contains("\"sphere\""));
            let light = tagged.then(|| {
                let em: Vec<Vec3> = local.iter().filter(|t| t.2.max_element() > 0.0).flat_map(|t| t.0).collect();
                let c = em.iter().sum::<Vec3>() / em.len() as f32;
                (c, em.iter().map(|p| (*p - c).length()).fold(0.0, f32::max), local.iter().find(|t| t.2.max_element() > 0.0).unwrap().2)
            });
            if !tagged {
                glow.add(&node, xf, &bufs, false, true);
            } else {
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
            movers.push(MoverSrc { node: src.name.clone(), mesh: src, light, reflects, all_light });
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
        let range = ex.as_ref().and_then(|v| v.get("range")?.as_f64()).map(|r| r as f32);
        let tag = ex.and_then(|v| v.get("light")?.as_str().map(String::from));
        if let Some(tag) = tag {
            let tris = node_tris(&node, xf, &bufs);
            let em: Vec<_> = tris.iter().filter(|t| t.2.max_element() > 0.0).collect();
            assert!(!em.is_empty(), "light node {:?} has no emissive triangles", node.name());
            let col = em[0].2;
            direct.extend(em.iter().map(|t| t.1));
            match tag.as_str() {
                "rect" => {
                    let tris: Vec<[Vec3; 3]> = em.iter().map(|t| t.0).collect();
                    let (corner, e1, e2) = rect_of(&tris);
                    // the emitter's area seen along the normal (a disc fills pi / 4 of its square)
                    let area = 0.5 * tris.iter().map(|t| (t[1] - t[0]).cross(t[2] - t[0])).sum::<Vec3>().length();
                    let col = col * (area / e1.cross(e2).length()).min(1.0);
                    let l = RectLight::new(corner, e1, e2, col);
                    u.lights.rects.push(RectLight { range: range.unwrap_or(l.range), ..l });
                }
                "sphere" => {
                    let pts: Vec<Vec3> = em.iter().flat_map(|t| t.0).collect();
                    let c = pts.iter().sum::<Vec3>() / pts.len() as f32;
                    let r = pts.iter().map(|p| (*p - c).length()).fold(0.0, f32::max);
                    let l = SphereLight::new(c, r, col);
                    u.lights.spheres.push(SphereLight { range: range.unwrap_or(l.range), ..l });
                }
                t => panic!("unknown light tag {t:?} on node {:?}", node.name()),
            }
        } else {
            glow.add(&node, xf, &bufs, !moves[node.index()], false);
        }
        if node.mesh().is_some() && !moves[node.index()] {
            still.push((node.clone(), xf));
        }
        stack.extend(node.children().map(|c| (c, xf)));
    }
    // LAMPS=n (measuring runs): of the tagged rectangles only every nth is a light, counted from the one nearest the origin; 0: none.
    // Their surfaces stay as they are
    if let Some(n) = std::env::var("LAMPS").ok().and_then(|v| v.parse::<usize>().ok()) {
        let all = &mut u.lights.rects;
        let first = all.iter().enumerate().min_by(|a, b| a.1.corner.length().total_cmp(&b.1.corner.length())).map_or(0, |(i, _)| i);
        all.rotate_left(first);
        let mut i = 0;
        all.retain(|_| (n > 0 && i % n == 0, i += 1).0);
        println!("LAMPS={n}: {} rectangles light the scene", all.len());
    }
    let (still_glow, loose) = (std::mem::take(&mut glow.solid), std::mem::take(&mut glow.loose));
    let room = MAX_RECTS.saturating_sub(u.lights.rects.len());
    for (id, rects) in glow.lights(&direct, room, |l| covered(l, &still, &bufs)) {
        direct.push(id);
        u.lights.rects.extend(rects);
    }
    let (joints, skin, bodies) = load_skins(&bufs, &skinned, &on_joints(&doc, &the_scene, &animated), &world);
    // the mesh's materials: the file's, the default one, then the movers' copies (mesh.rs, MeshSpec::copies); a direct
    // light's copy is one too. The field holds the skinned meshes' bodies under their materials' ids as well
    let worn: Vec<u16> = bodies.iter().map(|b| b.mat as u16).collect();
    let next = doc.materials().len() as u16 + 1;
    let copies = own_materials(&mut movers.iter_mut().map(|m| &mut m.mesh).collect::<Vec<_>>(), worn.clone(), next);
    let lights: Vec<usize> = copies.iter().enumerate().filter(|(_, m)| direct.contains(&(**m as usize))).map(|(i, _)| next as usize + i).collect();
    direct.extend(lights);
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
    // what glows and is no light: its small solids
    let file_mat = |id: usize| id.checked_sub(next as usize).map_or(id, |c| copies[c] as usize);
    let lum = |id: usize| {
        let col = |m: gltf::Material| Vec3::from_array(m.emissive_factor()) * m.emissive_strength().unwrap_or(1.0);
        doc.materials().nth(file_mat(id)).map_or(0.0, |m| col(m).dot(Vec3::new(0.2126, 0.7152, 0.0722)))
    };
    let mut solid: std::collections::BTreeMap<usize, super::emitters::Glowing> = still_glow.into_iter().map(|(m, t)| (m, [(None, t)].into())).collect();
    for (i, m) in movers.iter().enumerate() {
        for (t, &id) in m.mesh.indices.iter().zip(&m.mesh.tri_mat).filter(|(_, id)| lum(**id as usize) > 0.0) {
            solid.entry(id as usize).or_default().entry(Some(i)).or_default().push(t.map(|v| m.mesh.positions[v as usize]));
        }
    }
    solid.retain(|m, _| !direct.contains(m) && !loose.contains(&file_mat(*m)) && !worn.contains(&(*m as u16)));
    let emitters = super::emitters::pick(solid, probes.s0);
    println!("glTF scene {path}: {} emitters", emitters.len());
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
    // its map, by direction (sky.rs): {"environment": {"map": path, "turn": degrees, "background": [r, g, b]}}
    let env = &extras["environment"];
    let sky_map = env["map"].as_str().map(|p| crate::sky::SkyMap {
        path: leak(p.to_string()),
        background: (|| Some([num(&env["background"][0])?, num(&env["background"][1])?, num(&env["background"][2])?]))(),
    });
    u.params[0] = sky.extend(num(&env["turn"]).unwrap_or(0.0).to_radians());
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
            direct_light: m.all_light,
        })
        .collect();
    let lights = u.lights.spheres.len() + movers.iter().filter(|m| m.light.is_some()).count() + u.lights.rects.len();
    let animated = doc.animations().next().is_some();
    let rainbow = if path.ends_with("zoo.glb") { doc.materials().position(|m| m.name() == Some("red")) } else { None };
    *LOADED.lock().unwrap() = Some(Arc::new(Loaded { uniforms: u, movers, rest: poses, joints, skin, bodies, animated, rainbow }));
    let (path, gltf_scene, spec) = (leak(path.to_string()), gltf_scene.map(|s| leak(s.to_string())), leak(spec.to_string()));
    Scene {
        key: spec,
        name: spec,
        bounds: Bounds { min: Vec3::ZERO, size: Vec3::ZERO }, // from the mesh
        probes,
        camera: CameraConfig { bench: bench.leak(), ..orbit_at(eye, fw, yfov0, room0) },
        sdf: |_| 1e9,
        mesh: Some(MeshSpec { path, gltf_scene, scale: 1.0, offset: Vec3::ZERO, emissive_scale: 1.0, clip_voxel: None, copies: copies.leak() }),
        wgsl: WGSL[!mover_defs.is_empty() as usize][!direct.is_empty() as usize],
        bind,
        movers: mover_defs,
        exposure,
        direct_ids: direct,
        emitters,
        file: None,
        lights,
        sky: sky_map,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A glb of one skin (joints "hip" and "head", the head 1 above the hip, the hip scaled by 2) that two meshes wear,
    /// one triangle each (on the hip, on the head), and a rigid triangle "hat" on the head; and a rigid "sign" on an
    /// animated node that is no joint. The clip turns the head about z by 90 degrees and moves the hip, over 1 s.
    fn glb() -> (gltf::Document, Vec<gltf::buffer::Data>) {
        let mut bin: Vec<u8> = vec![];
        let (mut views, mut accs) = (vec![], vec![]);
        let mut acc = |f: &[f32], ty: &str, n: usize| {
            views.push(serde_json::json!({"buffer": 0, "byteOffset": bin.len(), "byteLength": f.len() * 4}));
            bin.extend(f.iter().flat_map(|x| x.to_le_bytes()));
            let (lo, hi) = (f.iter().copied().fold(f32::MAX, f32::min), f.iter().copied().fold(f32::MIN, f32::max));
            let mut a = serde_json::json!({"bufferView": views.len() - 1, "componentType": 5126, "count": f.len() / n, "type": ty});
            if ty == "SCALAR" {
                (a["min"], a["max"]) = (serde_json::json!([lo]), serde_json::json!([hi]));
            } else if ty == "VEC3" {
                (a["min"], a["max"]) = (serde_json::json!([lo, lo, lo]), serde_json::json!([hi, hi, hi]));
            }
            accs.push(a);
            accs.len() - 1
        };
        let tri = acc(&[0., 0., 0., 1., 0., 0., 0., 1., 0.], "VEC3", 3);
        let id = Mat4::IDENTITY.to_cols_array();
        let head = Mat4::from_translation(Vec3::NEG_Y).to_cols_array();
        let ibm = acc(&[id, head].concat(), "MAT4", 16);
        let on_hip = acc(&[1., 0., 0., 0.].repeat(3), "VEC4", 4);
        let time = acc(&[0., 1.], "SCALAR", 1);
        let h = std::f32::consts::FRAC_1_SQRT_2;
        let turn = acc(&[0., 0., 0., 1., 0., 0., h, h], "VEC4", 4);
        let walk = acc(&[0., 0., 0., 3., 0., 0.], "VEC3", 3);
        // (joint indices are integers)
        let mut joints = |j: u8| {
            views.push(serde_json::json!({"buffer": 0, "byteOffset": bin.len(), "byteLength": 12}));
            bin.extend([j, 0, 0, 0].repeat(3));
            accs.push(serde_json::json!({"bufferView": views.len() - 1, "componentType": 5121, "count": 3, "type": "VEC4"}));
            accs.len() - 1
        };
        let (j0, j1) = (joints(0), joints(1));
        let worn = |j: usize| serde_json::json!({"primitives": [{"attributes": {"POSITION": tri, "JOINTS_0": j, "WEIGHTS_0": on_hip}}]});
        let json = serde_json::json!({
            "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0, 5]}],
            "nodes": [
                {"name": "rig", "children": [1, 3, 4]},
                {"name": "hip", "scale": [2, 2, 2], "children": [2]},
                {"name": "head", "translation": [0, 1, 0], "children": [7]},
                {"name": "trousers", "mesh": 0, "skin": 0},
                {"name": "face", "mesh": 1, "skin": 0},
                {"name": "tram", "children": [6]},
                {"name": "sign", "mesh": 2},
                {"name": "hat", "mesh": 2, "translation": [0, 0.5, 0]},
            ],
            "meshes": [worn(j0), worn(j1), {"primitives": [{"attributes": {"POSITION": tri}}]}],
            "skins": [{"joints": [1, 2], "inverseBindMatrices": ibm}],
            "animations": [{"channels": [
                {"sampler": 0, "target": {"node": 2, "path": "rotation"}},
                {"sampler": 1, "target": {"node": 1, "path": "translation"}},
                {"sampler": 1, "target": {"node": 5, "path": "translation"}},
            ], "samplers": [{"input": time, "output": turn}, {"input": time, "output": walk}]}],
            "accessors": accs, "bufferViews": views, "buffers": [{"byteLength": bin.len()}],
        });
        let header = gltf::binary::Header { magic: *b"glTF", version: 2, length: 0 };
        let raw = gltf::binary::Glb { header, json: serde_json::to_vec(&json).unwrap().into(), bin: Some(bin.into()) }.to_vec().unwrap();
        let gltf::Gltf { document, blob } = gltf::Gltf::from_slice(&raw).unwrap();
        let bufs = gltf::import_buffers(&document, None, blob).unwrap();
        (document, bufs)
    }

    /// Which of these quads (corner, edges, material) become lights, with `room` for so many: (material, their number), in
    /// order. Material i glows with radiance glow[i].
    fn lights(quads: &[([f32; 3], [f32; 3], [f32; 3], usize)], glow: &[f32], tagged: &[usize], room: usize) -> Vec<(usize, usize)> {
        let mut bin: Vec<u8> = vec![];
        let (mut views, mut accs, mut meshes, mut nodes) = (vec![], vec![], vec![], vec![]);
        for (i, (c, a, b, m)) in quads.iter().enumerate() {
            let (c, a, b) = (Vec3::from_array(*c), Vec3::from_array(*a), Vec3::from_array(*b));
            let p = [c, c + a, c + a + b, c, c + a + b, c + b];
            let (lo, hi) = p.iter().fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(lo, hi), p| (lo.min(*p), hi.max(*p)));
            views.push(serde_json::json!({"buffer": 0, "byteOffset": bin.len(), "byteLength": 72}));
            bin.extend(p.iter().flat_map(|p| p.to_array()).flat_map(f32::to_le_bytes));
            accs.push(serde_json::json!({"bufferView": i, "componentType": 5126, "count": 6, "type": "VEC3", "min": lo.to_array(), "max": hi.to_array()}));
            meshes.push(serde_json::json!({"primitives": [{"attributes": {"POSITION": i}, "material": m}]}));
            nodes.push(serde_json::json!({"mesh": i}));
        }
        let mats: Vec<_> = glow.iter().map(|g| serde_json::json!({"emissiveFactor": [g, g, g]})).collect();
        let json = serde_json::json!({"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": (0..quads.len()).collect::<Vec<_>>()}],
            "nodes": nodes, "meshes": meshes, "materials": mats, "accessors": accs, "bufferViews": views, "buffers": [{"byteLength": bin.len()}]});
        let header = gltf::binary::Header { magic: *b"glTF", version: 2, length: 0 };
        let raw = gltf::binary::Glb { header, json: serde_json::to_vec(&json).unwrap().into(), bin: Some(bin.into()) }.to_vec().unwrap();
        let gltf::Gltf { document, blob } = gltf::Gltf::from_slice(&raw).unwrap();
        let bufs = gltf::import_buffers(&document, None, blob).unwrap();
        let still: Vec<_> = document.nodes().map(|n| (n, Mat4::IDENTITY)).collect();
        let mut g = Glow::default();
        still.iter().for_each(|(n, xf)| g.add(n, *xf, &bufs, true, false));
        g.lights(tagged, room, |l| covered(l, &still, &bufs)).iter().map(|(m, r)| (*m, r.len())).collect()
    }

    /// Untagged glowing rectangles are lights where something covers their back, all of a material's or none, the brightest
    /// first while there is room.
    #[test]
    fn glowing_quads_are_lights() {
        let (x, z) = ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]); // (x × z points down)
        let ceiling = ([-50.0, 3.05, -50.0], [100.0, 0.0, 0.0], [0.0, 0.0, 100.0], 0);
        let at = |i: usize, m: usize| ([2.0 * i as f32, 3.0, 0.0], x, z, m);
        let glow = [0.0, 0.2, 0.9, 0.5];
        let all = [ceiling, at(0, 1), at(1, 2), at(2, 3), at(3, 3)];
        assert_eq!(lights(&all, &glow, &[], 12), [(2, 1), (3, 2), (1, 1)]);
        // no room for both of the second: the third still fits; a tagged light's material comes first
        assert_eq!(lights(&all, &glow, &[], 2), [(2, 1), (1, 1)]);
        assert_eq!(lights(&all, &glow, &[3], 2), [(3, 2)]);
        // a free sheet, one that shines at the ceiling, one of a material that also glows on another shape
        assert_eq!(lights(&all[1..], &glow, &[], 12), []);
        assert_eq!(lights(&[ceiling, ([0.0, 3.0, 0.0], z, x, 1)], &glow, &[], 12), []);
        let slanted = ([4.0, 3.0, 0.0], x, [0.5, 0.0, 1.0], 1);
        assert_eq!(lights(&[ceiling, at(0, 1), slanted, at(1, 2)], &glow, &[], 12), [(2, 1)]);
    }

    /// The nodes' world transforms with the head turned by `a` and the hip at x.
    fn posed(doc: &gltf::Document, a: f32, x: f32) -> Vec<Mat4> {
        let mut world = vec![Mat4::IDENTITY; doc.nodes().len()];
        let mut stack: Vec<(gltf::Node, Mat4)> = doc.scenes().next().unwrap().nodes().map(|n| (n, Mat4::IDENTITY)).collect();
        while let Some((n, over)) = stack.pop() {
            let (mut t, mut r, s) = n.transform().decomposed();
            match n.name().unwrap() {
                "head" => r = Quat::from_rotation_z(a).to_array(),
                "hip" | "tram" => t = [x, 0.0, 0.0],
                _ => {}
            }
            let m = over * Mat4::from_scale_rotation_translation(Vec3::from_array(s), Quat::from_array(r), Vec3::from_array(t));
            world[n.index()] = m;
            stack.extend(n.children().map(|c| (c, m)));
        }
        world
    }

    /// Where the raster draws each vertex, given the spawned nodes at a pose (gltf_anim.rs reads the joints by name).
    fn drawn(joints: &[(String, Mat4, Mat4)], r: &crate::skin::SkinRaster, doc: &gltf::Document, world: &[Mat4]) -> Vec<Vec3> {
        let names: Vec<String> = joints.iter().map(|j| j.0.clone()).collect();
        let at = crate::gltf_anim::joint_poses(&names, doc.nodes().map(|n| (n.name().unwrap(), world[n.index()])));
        assert_eq!(at.len(), joints.len(), "a joint has no pose");
        let m: Vec<Mat4> = at.iter().zip(joints).map(|(w, j)| *w * j.1).collect();
        r.vtx.chunks_exact(5).map(|v| (0..4).map(|k| m[v[2][k] as usize].transform_point3(Vec3::new(v[0][0], v[0][1], v[0][2])) * v[3][k]).sum()).collect()
    }

    const TRI: [Vec3; 3] = [Vec3::ZERO, Vec3::X, Vec3::Y];

    fn close(a: &[Vec3], b: &[Vec3]) {
        assert!(a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (*a - *b).length() < 1e-5), "{a:?} is not {b:?}");
    }

    fn loaded_skins(doc: &gltf::Document, bufs: &[gltf::buffer::Data]) -> (Vec<(String, Mat4, Mat4)>, crate::skin::SkinRaster) {
        let animated: Vec<bool> = doc.nodes().map(|n| matches!(n.name().unwrap(), "hip" | "head" | "tram")).collect();
        let skinned: Vec<gltf::Node> = doc.nodes().filter(|n| n.skin().is_some()).collect();
        let rigid = on_joints(doc, &doc.scenes().next().unwrap(), &animated);
        // the hat alone: what hangs below an animated node that is no joint isn't a skin's
        assert_eq!(rigid.iter().map(|(n, j)| (n.name().unwrap(), j.name().unwrap())).collect::<Vec<_>>(), [("hat", "head")]);
        let (j, r, _) = load_skins(bufs, &skinned, &rigid, &posed(doc, 0.0, 0.0));
        (j, r.unwrap())
    }

    #[test]
    fn meshes_share_their_skins_joints() {
        let (doc, bufs) = glb();
        let (joints, r) = loaded_skins(&doc, &bufs);
        assert_eq!(joints.iter().map(|j| j.0.as_str()).collect::<Vec<_>>(), ["hip", "head", "head"]); // (the last for the hat)
        for (a, x) in [(0.0, 0.0), (0.7, 1.5)] {
            let w = posed(&doc, a, x);
            let v = drawn(&joints, &r, &doc, &w);
            close(&v[..3], &TRI.map(|p| w[1].transform_point3(p)));
            // (the face is modelled in the skin's bind pose, the head 1 above the hip)
            close(&v[3..6], &TRI.map(|p| w[2].transform_point3(p - Vec3::Y)));
        }
    }

    /// The shaders know a skinned mesh's pixels by its materials, from the first to the last of a body's (sdf_clip.wgsl
    /// on_skin): in the scenes with a figure nothing else may have one of them.
    #[test]
    fn a_figures_materials_are_its_own() {
        for scene in ["character", "zoo"] {
            let path = format!("{}/assets/scenes/{scene}.glb", env!("CARGO_MANIFEST_DIR"));
            let doc = gltf::Gltf::open(&path).unwrap().document;
            let of = |skinned: bool| -> Vec<usize> {
                let nodes = doc.nodes().filter(|n| n.skin().is_some() == skinned);
                nodes.filter_map(|n| n.mesh()).flat_map(|m| m.primitives().map(|p| p.material().index().unwrap_or(0)).collect::<Vec<_>>()).collect()
            };
            let (his, others) = (of(true), of(false));
            let (first, last) = (*his.iter().min().unwrap(), *his.iter().max().unwrap());
            let shared: Vec<_> = others.iter().filter(|m| (first..=last).contains(*m)).collect();
            assert!(shared.is_empty(), "{scene}: other surfaces have materials {shared:?} of the figure's {first}..={last}");
        }
    }

    #[test]
    fn a_rigid_mesh_follows_its_joint() {
        let (doc, bufs) = glb();
        let (joints, r) = loaded_skins(&doc, &bufs);
        for (a, x) in [(0.0, 0.0), (0.7, 1.5)] {
            let w = posed(&doc, a, x);
            close(&drawn(&joints, &r, &doc, &w)[6..], &TRI.map(|p| w[7].transform_point3(p)));
        }
    }

    /// Movers that share their first material, with each other or with a body: each keeps its look, under its own id.
    #[test]
    fn movers_have_ids_of_their_own() {
        let mesh = |m: &[u16]| MeshSrc { name: "m".into(), positions: vec![], indices: vec![], tri_mat: m.to_vec(), normals: vec![], uvs: vec![] };
        let mut m = [mesh(&[0, 1, 0]), mesh(&[4]), mesh(&[4, 0, 4]), mesh(&[0, 0]), mesh(&[1]), mesh(&[7])];
        let copies = own_materials(&mut m.iter_mut().collect::<Vec<_>>(), vec![7], 10);
        assert_eq!(copies, [4, 0, 7]);
        assert_eq!(m.map(|m| m.tri_mat), [vec![0, 1, 0], vec![4], vec![10, 0, 10], vec![11, 11], vec![1], vec![12]]);
    }
}
