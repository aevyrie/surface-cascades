//! Scenes: geometry (a glTF mesh, or an analytic SDF) + materials + lights.
//!
//! A scene provides:
//! - a CPU distance function to its STATIC geometry (`sdf`), used by the snapper and linker,
//! - WGSL defining `scene_static`, `scene_dynamic`, `material`, `is_direct_light`, `sky`
//!   (see `shaders/common.wgsl` for the `Material` struct and `frame` uniform they may read); `is_direct_light` holds
//!   the ids of the sphere and rectangle lights' surfaces, whose emission reaches surfaces only by next-event estimation,
//! - `bind`, which fills the per-frame scene uniforms (`frame.params[..]`, lights) from the frame state.

pub mod scaled;
pub mod common;
pub mod emitters;
pub mod furnace;
pub mod gltf_scene;
pub mod kit_city;

use bevy::math::{Mat3, Mat4, Vec3, Vec4};

#[derive(Clone, Copy, Debug)]
pub struct Bounds {
    pub min: Vec3,
    pub size: Vec3,
}

#[derive(Clone, Copy, Debug)]
pub struct ProbeConfig {
    /// cascade-0 spacing (m)
    pub s0: f32,
    /// number of cascades
    pub levels: usize,
    /// optional cascade-0 interval length (default 1.92 * s0)
    pub l0: Option<f32>,
    /// probe offset from the surface along the normal (m)
    pub offset: f32,
    /// ray end of the top cascade (m); default: bounds diagonal
    pub max_ray: Option<f32>,
    /// probe volumes: probes are placed only inside their union (all surfaces when empty); the SDF and tracing
    /// still cover the whole scene
    pub volumes: &'static [Bounds],
}

impl Default for ProbeConfig {
    fn default() -> Self {
        Self { s0: 0.0625, levels: 5, l0: None, offset: 0.02, max_ray: None, volumes: &[] }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CameraConfig {
    pub target: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub dist: f32,
    pub max_dist: Option<f32>,
    /// optional eye position; when set, yaw/pitch/dist are derived from eye - target
    pub eye: Option<Vec3>,
    /// benchmark camera path keyframes (eye, target); empty = sweep around the initial view
    pub bench: &'static [([f32; 3], [f32; 3])],
    /// vertical field of view (radians)
    pub yfov: f32,
    /// the box of what the camera views (a room): the orbit camera turns about its centre and zooms out to its
    /// extent; None: the scene's bounds centre
    pub room: Option<Bounds>,
}

/// A light's `range` (metres) is a property of its own, as bevy's: its light fades to nothing there (shaders/light_map.wgsl
/// `light_window`), and dimming it, switching it or colouring it leaves the range as it is. A scene may give it (glTF
/// extras {"range": m}); else it is set once, when the light is made, from the light at full power: [`default_range`].
#[derive(Clone, Copy, Debug)]
pub struct SphereLight {
    pub pos: Vec3,
    pub r: f32,
    pub col: Vec3,
    pub range: f32,
}

/// Where a light of radiance `col` and projected area `area` gives a surface facing it an irradiance of 0.004: a light's
/// range unless the scene gives it one.
pub fn default_range(col: Vec3, area: f32) -> f32 {
    (col.dot(Vec3::new(0.2126, 0.7152, 0.0722)) * area / 0.004).sqrt()
}

impl SphereLight {
    pub fn new(pos: Vec3, r: f32, col: Vec3) -> Self {
        Self { pos, r, col, range: default_range(col, std::f32::consts::PI * r * r) }
    }
}

/// What the frame uniform holds for the reference tracer (common.wgsl MAX_LIGHTS, MAX_RECTS): the first of the sphere
/// lights and of the rectangles. Everything else reads the table of lights (lights.rs), which has them all. MAX_RECTS is
/// also how many rectangles a scene's glowing surfaces may become lights with (gltf_scene.rs `Glow::lights`).
pub const MAX_LIGHTS: usize = 8;
pub const MAX_RECTS: usize = 12;
/// The most light slots a block of the world has (common.wgsl N_SLOTS); their shadow factors take 8 bits each, four to a word
/// (SLOT_WORDS), the last byte for the lights past the slots.
pub const N_SLOTS: usize = 23;
pub const SLOT_WORDS: usize = (N_SLOTS + 1) / 4;

/// The slots a scene of n lights gets: one each, up to N_SLOTS, and the last word of their factors filled up.
pub const fn slots(n: usize) -> usize {
    let s = (n + 1).div_ceil(4) * 4 - 1;
    if s > N_SLOTS { N_SLOTS } else { s }
}

/// A scene's lights for one frame.
#[derive(Clone, Debug, Default)]
pub struct Lights {
    /// points toward the sun
    pub sun_dir: Vec3,
    /// irradiance on a surface facing the sun (0 = no sun)
    pub sun_col: Vec3,
    /// the sun's angular diameter (radians)
    pub sun_angle: f32,
    pub spheres: Vec<SphereLight>,
    /// one-sided rectangular emitters, lit by next-event estimation like the spheres
    pub rects: Vec<RectLight>,
    /// the glowing balls in flight (orb.rs), each in the place of its number % MAX_ORBS
    pub shot: [Option<SphereLight>; crate::orb::MAX_ORBS],
}

/// A one-sided rectangular emitter: corner, two edges, emitting toward e1 × e2. Its surface's material id must be
/// one of the scene's `is_direct_light` ids; its radiance is that surface's times the surface's area over the
/// rectangle's (1 for a rectangular surface), so the light's power is the surface's.
#[derive(Clone, Copy, Debug)]
pub struct RectLight {
    pub corner: Vec3,
    pub e1: Vec3,
    pub e2: Vec3,
    pub col: Vec3,
    /// `SphereLight`
    pub range: f32,
}

impl RectLight {
    pub fn new(corner: Vec3, e1: Vec3, e2: Vec3, col: Vec3) -> Self {
        Self { corner, e1, e2, col, range: default_range(col, e1.cross(e2).length()) }
    }
}

/// Inputs the scene can animate from (subset of the frame state).
#[derive(Clone, Debug)]
pub struct SceneTime {
    /// milliseconds, like requestAnimationFrame time
    pub time_ms: f64,
    pub light_on: bool,
    /// glTF scenes: the animated movers' world-from-node poses (translation, rotation) at time_ms, in mover order
    /// (gltf_anim.rs; empty: the rest poses)
    pub poses: Vec<(Vec3, Mat3)>,
    /// glTF scenes with skins: the joints' world transforms at time_ms, in joint order (gltf_anim.rs; empty: the rest
    /// pose)
    pub joints: Vec<Mat4>,
}

/// What `bind` produces: scene-defined params + lights.
#[derive(Clone, Debug, Default)]
pub struct SceneUniforms {
    /// Free-form, scene-defined (read in the scene's WGSL as `frame.params[i]`).
    pub params: [Vec4; 8],
    pub lights: Lights,
}

/// Triangle-mesh scene source (glTF), traced through per-mesh fields (see sdf.rs).
#[derive(Clone, Debug)]
pub struct MeshSpec {
    /// path to a .gltf/.glb, relative to the repository root (assets/...)
    pub path: &'static str,
    /// the glTF scene in it, by name (None: its default scene; see split_spec)
    pub gltf_scene: Option<&'static str>,
    /// optional uniform scale + offset applied after the glTF scene graph
    pub scale: f32,
    pub offset: Vec3,
    /// multiplies the glTF emission
    pub emissive_scale: f32,
    /// clipmap SDF mode: finest clip voxel (m)
    pub clip_voxel: Option<f32>,
    /// materials that follow the file's own and the default one, each a copy of the one named here (scenes/gltf_scene.rs
    /// `own_materials`)
    pub copies: &'static [u16],
}

/// A moving object's pose for one frame.
#[derive(Clone, Copy, Debug)]
pub struct Pose {
    pub pos: Vec3,
    /// world-from-local rotation
    pub rot: Mat3,
    pub on: bool,
}

impl Pose {
    pub fn at(pos: Vec3, on: bool) -> Self {
        Self { pos, rot: Mat3::IDENTITY, on }
    }
}

/// A moving object (an entry of `scene.movers`). Movers with `sdf` + `bounds` (local frame) and `probes` get
/// object-space cascade-0 probes (movers.rs). The scene's `bind` must drive its WGSL from the same `pose`.
#[derive(Clone)]
pub struct MoverDef {
    pub name: &'static str,
    /// material id of its surface in `scene_dynamic`: no other mover's, since a point on a mover finds it by this id
    /// (shaders/mover_lookup.wgsl `mover_of`)
    pub mat: f32,
    /// local-frame bounds and distance function (None = no probes, e.g. a direct-light emitter)
    pub bounds: Option<Bounds>,
    pub sdf: Option<fn(Vec3) -> f32>,
    pub pose: fn(&SceneTime) -> Pose,
    /// probe spacing (default: the scene's s0) and surface offset (default .02)
    pub s0: Option<f32>,
    pub offset: Option<f32>,
    /// mesh mover (mesh scenes): local-frame triangles; sdf.rs bakes a field for it (fills the probe sdf/bounds)
    /// and the scene WGSL adds `sdf_mesh_movers(p)` to scene_dynamic
    pub mesh: Option<fn() -> crate::fields::MeshSrc>,
    /// false: no probes (a surface that reflects nothing, e.g. a black emitter: its radiance is its emission)
    pub probes: bool,
    /// every surface of it is a direct light (`is_direct_light`): shadow marches step through it, it occludes nothing
    pub direct_light: bool,
}

pub struct Scene {
    pub key: &'static str,
    pub name: &'static str,
    pub bounds: Bounds,
    pub probes: ProbeConfig,
    pub camera: CameraConfig,
    /// CPU distance to static geometry (analytic scenes; unused when `mesh` is set).
    pub sdf: fn(Vec3) -> f32,
    /// Mesh scene: static geometry comes from this glTF instead of `sdf`/`scene_static`.
    pub mesh: Option<MeshSpec>,
    /// Scene WGSL (see module docs).
    pub wgsl: &'static str,
    pub bind: fn(&SceneTime) -> SceneUniforms,
    pub movers: Vec<MoverDef>,
    /// default exposure of the tonemap (1 - exp(-L k)); the `expo` setting overrides it
    pub exposure: f32,
    /// the material ids for which the WGSL's `is_direct_light` holds
    pub direct_ids: Vec<usize>,
    /// the small glowing solids whose light is found from their shape (emitters.rs)
    pub emitters: Vec<emitters::Emitter>,
    /// the glTF file it is made of (mesh.rs TriMesh::file), once loaded
    pub file: Option<blake3::Hash>,
    /// how many sphere lights and rectangles `bind` gives, every frame as many
    pub lights: usize,
    /// what lights it from beyond (sky.rs), if not the one colour its WGSL's `sky` gives
    pub sky: Option<crate::sky::SkyMap>,
}

/// The scene menu (web panel, `--scene <key>`, `--bench all`): key, name, and the glTF scene spec that defines the scene
/// (a .glb built by tools/scenes/<script>.py, with `#<scene>` for a glTF scene other than its default; see
/// gltf_scene.rs), or for a procedural scene the kit it is generated from at load (kit_city.rs).
pub const SCENES: &[(&str, &str, &str)] = &[
    ("gi-showcase", "GI showcase (cove, reflector, leak)", "assets/scenes/gi-showcase.glb"),
    ("cornell", "Cornell box", "assets/scenes/cornell.glb"),
    ("test-room", "Test room", "assets/scenes/test-room.glb"),
    ("window-room", "Window room (sun + sky only)", "assets/scenes/window-room.glb"),
    ("tunnel", "Tunnel (entrance light + neon chamber)", "assets/scenes/tunnel.glb"),
    ("gallery", "Gallery (glossy / metal)", "assets/scenes/gallery.glb"),
    ("house", "House (two storeys)", "assets/scenes/house.glb"),
    ("city", "City (400 m district)", "assets/scenes/city.glb"),
    ("zoo", "Zoo (test cases)", "assets/scenes/zoo.glb"),
    ("character", "Character (skinned robot)", "assets/scenes/character.glb"),
    ("street", "Japanese street (diorama by Michał Solarek)", "assets/scenes/street.glb"),
    ("street-night", "Japanese street at night (lanterns, windows)", "assets/scenes/street.glb#night"),
    ("inn", "Fantasy inn (diorama by sirsaugsage)", "assets/scenes/inn.glb"),
    ("inn-night", "Fantasy inn at night (candles, lantern, stove)", "assets/scenes/inn.glb#night"),
    ("tokyo", "Littlest Tokyo (diorama by Glen Fox)", "assets/scenes/tokyo.glb"),
    ("tokyo-night", "Littlest Tokyo at night (lamps, shop lights, lanterns)", "assets/scenes/tokyo.glb#night"),
    ("picapica", "PICA PICA (diorama by SEED)", "assets/scenes/picapica.glb"),
    (kit_city::KEY, "Bevy city (procedural, Kenney kits)", kit_city::KIT),
    ("bevy-city-dusk", "Bevy city at dusk (street lamps, lit signs)", kit_city::KIT),
];

/// A glTF scene spec, `<file>.glb` or `<file>.glb#<name>`: the file, and the name of the glTF scene in it (None: the
/// file's default scene). One file can hold variants of a scene, such as day and night, as glTF scenes that share
/// their meshes and images.
pub fn split_spec(spec: &str) -> (&str, Option<&str>) {
    match spec.split_once('#') {
        Some((file, scene)) => (file, Some(scene)),
        None => (spec, None),
    }
}

/// The glTF scene spec of a scene key (a menu key, or a path to a .glb / .gltf with an optional `#<scene>`); for a
/// procedural scene the kit it is generated from (the file to fetch before `find`).
pub fn glb_path(key: &str) -> Option<&'static str> {
    let file = split_spec(key).0;
    if file.ends_with(".glb") || file.ends_with(".gltf") {
        return Some(Box::leak(key.to_string().into_boxed_str()));
    }
    if kit_city::params(key).is_some() {
        return Some(kit_city::KIT);
    }
    SCENES.iter().find(|s| s.0 == key).map(|s| s.2)
}

/// The scene of a key: a menu scene, a .glb / .gltf path, a city of another seed and size (`bevy-city:<seed>:<size>`,
/// kit_city.rs), or the hidden `furnace` test scene (tools/qgate.py, tools/invariants.py).
pub fn find(key: &str) -> Option<Scene> {
    if key == "furnace" {
        return Some(furnace::scene());
    }
    let mut s = match kit_city::params(key) {
        Some((seed, size)) => {
            let mut s = gltf_scene::scene(kit_city::generate(key));
            s.key = Box::leak(key.to_string().into_boxed_str());
            s.name = Box::leak(format!("Bevy city (seed {seed}, {size} x {size} blocks)").into_boxed_str());
            s
        }
        None => gltf_scene::scene(glb_path(key)?),
    };
    if let Some(e) = SCENES.iter().find(|s| s.0 == key) {
        (s.key, s.name) = (e.0, e.1);
    }
    Some(s)
}

/// Named camera presets of the running scene: the glb's cameras (viewer: `room=<name|index>` setting, I key, web
/// panel "Room").
pub fn camera_presets() -> &'static [(&'static str, CameraConfig)] {
    gltf_scene::presets()
}

pub const DEFAULT_SCENE: &str = "test-room";
