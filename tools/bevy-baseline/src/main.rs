//! Plain-Bevy baseline: renders a glTF test scene (assets/scenes/<x>.glb) the way a stock Bevy 3D app would, as the
//! "no GI" point of comparison next to surface-rc and Cycles. An approximation by design:
//! - Bevy's glTF loader and StandardMaterial, its shadowed punctual lights, no ambient light and no environment
//!   lighting (the scene's sky colour, extras {"sky": [r, g, b]}, is only the background);
//! - emissive geometry glows but lights nothing by itself, so each tagged light gets a point light, as a Bevy user
//!   would add one: a sphere light ({"light": "sphere"}) a point light with its radius and the same power
//!   (4 pi^2 r^2 L lm), a rectangle light ({"light": "rect"}) a spot light 5 cm in front of it, facing along its
//!   normal, an approximation of the rectangle: a uniform cone of half-angle RECT_CONE carrying the rectangle's
//!   flux pi L A (Bevy spreads a spot light's lumens as lm / 4 pi cd over its cone, solid angle
//!   2 pi (1 - cos RECT_CONE), so 2 pi L A / (1 - cos RECT_CONE) lm). The flux matches; the angular shape does not
//!   (uniform inside the cone and nothing outside, where the rectangle falls off with the cosine to the horizon),
//!   and its shadows are shadow-mapped from a point instead of area shadows. (A hemisphere cone has no usable
//!   shadow map: Bevy's spot shadow frustum spans tan of the cone angle.);
//! - the sun is the glTF directional light (illuminance = irradiance), with shadows;
//! - the glb's animation plays, paused at the given time; exposure 1 (ev100 = -log2 1.2), no tonemapping; the frame is
//!   the camera renders headless into an rgba f32 image, captured with Bevy's screenshot API (Screenshot::image).
//!
//!   bevy-baseline <scene.glb> <camera node> <time_ms> <out.f32> [WxH]
//!
//! Writes the linear image as rgba f32, rows top-first (scene_diff.py reads it).

use bevy::animation::graph::{AnimationGraph, AnimationGraphHandle, AnimationNodeIndex};
use bevy::animation::AnimationClip;
use bevy::camera::{Exposure, Hdr, ImageRenderTarget, RenderTarget};
use bevy::gltf::{Gltf, GltfExtras};
use bevy::light::GlobalAmbientLight;
use bevy::mesh::VertexAttributeValues;
use bevy::prelude::*;
use bevy::render::view::screenshot::{Screenshot, ScreenshotCaptured};
use bevy::render::render_resource::{TextureFormat, TextureUsages};
use bevy::render::view::{DebandDither, Tonemapping};
use bevy::world_serialization::WorldAssetRoot;
use std::f32::consts::PI;
use std::time::Duration;

/// half-angle of the spot light standing in for a rectangle light (65 deg)
const RECT_CONE: f32 = 65.0 * PI / 180.0;

/// frames rendered after the scene is set up before the image is read (shadow maps, animation)
const SETTLE_FRAMES: u32 = 30;
/// and at least this long: Bevy compiles render pipelines in the background, and until the camera's are ready it
/// draws nothing (the image keeps alpha 0); the image is read once every pixel has been written after this
const SETTLE_S: f32 = 3.0;

#[derive(Resource)]
struct St {
    file: String,
    camera: String,
    t: f32,
    out: String,
    size: UVec2,
    sky: Vec3,
    /// the camera's target: linear rgba f32
    img: Handle<Image>,
    gltf: Option<Handle<Gltf>>,
    graph: Option<(Handle<AnimationGraph>, Vec<(AnimationNodeIndex, Handle<AnimationClip>)>)>,
    /// frames since the camera and lights were set up
    ready: Option<u32>,
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    assert!(a.len() >= 5, "usage: bevy-baseline <scene.glb> <camera node> <time_ms> <out.f32> [WxH]");
    let glb = std::fs::canonicalize(&a[1]).expect("glb not found");
    let size = a.get(5).map_or(UVec2::new(1280, 800), |s| {
        let (w, h) = s.split_once('x').expect("WxH");
        UVec2::new(w.parse().unwrap(), h.parse().unwrap())
    });
    let st = St {
        file: glb.file_name().unwrap().to_string_lossy().into(),
        camera: a[2].clone(),
        t: a[3].parse::<f32>().unwrap() / 1000.0,
        out: a[4].clone(),
        size,
        sky: sky_of(&glb),
        img: Handle::default(),
        gltf: None,
        graph: None,
        ready: None,
    };
    // watchdog: never hold the GPU for long (asset load, setup and the settle time fit well inside)
    std::thread::spawn(|| {
        std::thread::sleep(Duration::from_secs(60));
        eprintln!("BASELINE watchdog: no image after 60 s");
        std::process::exit(3);
    });
    App::new()
        .add_plugins(
            DefaultPlugins
                .set(AssetPlugin { file_path: glb.parent().unwrap().to_string_lossy().into(), ..default() })
                // headless, as examples/app/headless_renderer.rs: the camera renders to an image
                .set(WindowPlugin { primary_window: None, exit_condition: bevy::window::ExitCondition::DontExit, ..default() })
                .disable::<bevy::winit::WinitPlugin>(),
        )
        .add_plugins(bevy::app::ScheduleRunnerPlugin::run_loop(Duration::from_secs_f64(1.0 / 60.0)))
        .insert_resource(GlobalAmbientLight { brightness: 0.0, ..default() })
        .insert_resource(st)
        .add_systems(Startup, start)
        .add_systems(Update, (load, drive, setup, read).chain())
        .run();
}

/// the glTF scene's extras {"sky": [r, g, b]} (black without it)
fn sky_of(glb: &std::path::Path) -> Vec3 {
    let b = std::fs::read(glb).unwrap();
    let n = u32::from_le_bytes(b[12..16].try_into().unwrap()) as usize;
    let j: serde_json::Value = serde_json::from_slice(&b[20..20 + n]).unwrap();
    let s = &j["scenes"][j["scene"].as_u64().unwrap_or(0) as usize]["extras"]["sky"];
    Vec3::new(s[0].as_f64().unwrap_or(0.0) as f32, s[1].as_f64().unwrap_or(0.0) as f32, s[2].as_f64().unwrap_or(0.0) as f32)
}

fn start(mut st: ResMut<St>, server: Res<AssetServer>, mut images: ResMut<Assets<Image>>) {
    st.gltf = Some(server.load(st.file.clone()));
    let mut img = Image::new_target_texture(st.size.x, st.size.y, TextureFormat::Rgba32Float, None);
    img.texture_descriptor.usage |= TextureUsages::COPY_SRC;
    st.img = images.add(img);
}

fn load(mut st: ResMut<St>, gltfs: Res<Assets<Gltf>>, mut graphs: ResMut<Assets<AnimationGraph>>, mut commands: Commands) {
    if st.graph.is_some() {
        return;
    }
    let Some(g) = st.gltf.as_ref().and_then(|h| gltfs.get(h)) else { return };
    let (graph, nodes) = AnimationGraph::from_clips(g.animations.iter().cloned());
    let clips = nodes.into_iter().zip(g.animations.iter().cloned()).collect();
    commands.spawn(WorldAssetRoot(g.default_scene.clone().unwrap_or_else(|| g.scenes[0].clone())));
    st.graph = Some((graphs.add(graph), clips));
}

fn drive(st: Res<St>, clips: Res<Assets<AnimationClip>>, mut players: Query<(Entity, &mut AnimationPlayer, Option<&AnimationGraphHandle>)>, mut commands: Commands) {
    let Some((graph, nodes)) = &st.graph else { return };
    for (e, mut p, h) in &mut players {
        if h.is_none() {
            commands.entity(e).insert(AnimationGraphHandle(graph.clone()));
        }
        for (n, clip) in nodes {
            let d = clips.get(clip).map_or(0.0, |c| c.duration());
            p.play(*n).seek_to(if d > 0.0 { st.t.rem_euclid(d) } else { 0.0 }).pause();
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn setup(
    mut st: ResMut<St>,
    mut cams: Query<(&Name, &mut Camera, &GlobalTransform, &Projection)>,
    tagged: Query<(Entity, &GltfExtras)>,
    children: Query<&Children>,
    prims: Query<(&Mesh3d, &MeshMaterial3d<StandardMaterial>)>,
    meshes: Res<Assets<Mesh>>,
    mats: Res<Assets<StandardMaterial>>,
    mut points: Query<&mut PointLight>,
    mut spots: Query<&mut SpotLight>,
    mut suns: Query<&mut DirectionalLight>,
    mut commands: Commands,
) {
    if let Some(n) = st.ready.as_mut() {
        *n += 1;
        return;
    }
    // the glTF camera, once its transform has propagated
    let Some((_, _, gt, proj)) = cams.iter().find(|(n, _, gt, _)| n.as_str() == st.camera && gt.translation() != Vec3::ZERO) else { return };
    if tagged.is_empty() && st.graph.is_none() {
        return;
    }
    // a camera of our own at the glTF camera's pose and projection, rendering linear radiance into the rgba f32
    // image (exposure 1, no tone mapping); the glTF scene's own cameras are switched off (rendering to an image
    // from the glTF camera entity itself draws nothing)
    println!("BASELINE camera at {:?} rot {:?}, {proj:?}", gt.translation(), gt.rotation());
    commands.spawn((
        Camera3d::default(),
        Camera { clear_color: ClearColorConfig::Custom(Color::linear_rgb(st.sky.x, st.sky.y, st.sky.z)), ..default() },
        gt.compute_transform(),
        proj.clone(),
        RenderTarget::Image(ImageRenderTarget { handle: st.img.clone(), scale_factor: 1.0 }),
        Hdr,
        Tonemapping::None,
        DebandDither::Disabled,
        Exposure { ev100: -(1.2f32).log2() },
    ));
    for (_, mut cam, _, _) in &mut cams {
        cam.is_active = false;
    }
    // a punctual light for every tagged light: on each emissive primitive of the tagged node
    for (node, x) in &tagged {
        let kind = serde_json::from_str::<serde_json::Value>(&x.value).ok().and_then(|v| v["light"].as_str().map(String::from));
        let Some(kind) = kind else { continue };
        for c in children.iter_descendants(node).chain([node]) {
            let Ok((m, mat)) = prims.get(c) else { continue };
            let (Some(mesh), Some(mat)) = (meshes.get(&m.0), mats.get(&mat.0)) else { continue };
            let l = Vec3::new(mat.emissive.red, mat.emissive.green, mat.emissive.blue);
            if l.max_element() <= 0.0 {
                continue;
            }
            let Some(VertexAttributeValues::Float32x3(p)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION) else { continue };
            let p: Vec<Vec3> = p.iter().map(|v| Vec3::from_array(*v)).collect();
            let centre = p.iter().copied().sum::<Vec3>() / p.len() as f32;
            let color = Color::linear_rgb(l.x / l.max_element(), l.y / l.max_element(), l.z / l.max_element());
            if kind == "sphere" {
                let r = p.iter().map(|v| v.distance(centre)).fold(0.0, f32::max);
                let light = PointLight { color, intensity: 4.0 * PI * PI * r * r * l.max_element(), radius: r, range: 100.0, shadow_maps_enabled: true, ..default() };
                println!("BASELINE sphere light: centre {centre:?} radius {r} intensity {} lm", light.intensity);
                commands.entity(c).with_child((light, Transform::from_translation(centre)));
            } else {
                // planar emitter: area and normal from its triangles
                let idx: Vec<usize> = mesh.indices().map(|i| i.iter().collect()).unwrap_or_else(|| (0..p.len()).collect());
                let (mut area, mut nrm) = (0.0, Vec3::ZERO);
                for t in idx.chunks(3) {
                    let c = (p[t[1]] - p[t[0]]).cross(p[t[2]] - p[t[0]]);
                    area += c.length() / 2.0;
                    nrm += c;
                }
                let nrm = nrm.normalize_or_zero();
                let light = SpotLight {
                    color,
                    intensity: 2.0 * PI * l.max_element() * area / (1.0 - RECT_CONE.cos()),
                    range: 100.0,
                    outer_angle: RECT_CONE,
                    inner_angle: RECT_CONE,
                    shadow_maps_enabled: true,
                    ..default()
                };
                let pos = centre + nrm * 0.05;
                println!("BASELINE rect light: spot at {pos:?} facing {nrm:?}, area {area}, intensity {} lm", light.intensity);
                commands.entity(c).with_child((light, Transform::from_translation(pos).looking_to(nrm, nrm.any_orthonormal_vector())));
            }
        }
    }
    for mut p in &mut points {
        p.shadow_maps_enabled = true;
    }
    for mut p in &mut spots {
        p.shadow_maps_enabled = true;
    }
    for mut s in &mut suns {
        s.shadow_maps_enabled = true;
    }
    st.ready = Some(0);
}

/// screenshots of the image until the scene has drawn and settled: Bevy compiles pipelines in the background, so the
/// first frames can be black; a capture is kept once its count of lit pixels is non-zero and matches the previous one
#[derive(Default)]
struct Shots {
    pending: bool,
    last_lit: usize,
    count: u32,
}

fn read(st: Res<St>, mut t0: Local<Option<std::time::Instant>>, shots: Local<std::sync::Arc<std::sync::Mutex<Shots>>>, mut commands: Commands, cams: Query<(Option<&Name>, &Camera, Option<&RenderTarget>, &Projection, &GlobalTransform)>) {
    let Some(n) = st.ready else { return };
    let t = t0.get_or_insert_with(std::time::Instant::now).elapsed().as_secs_f32();
    if n == SETTLE_FRAMES {
        for (name, c, tg, pr, gt) in &cams {
            println!("BASELINE camera {name:?}: active {} target {:?} size {:?}", c.is_active, tg.map(|t| format!("{t:?}")).unwrap_or_default(), c.computed.target_info.as_ref().map(|i| i.physical_size));
            println!("BASELINE   {pr:?} at {:?} fw {:?}", gt.translation(), gt.forward());
        }
    }
    if n < SETTLE_FRAMES || t < SETTLE_S || n % 10 != 0 {
        return;
    }
    {
        let mut s = shots.lock().unwrap();
        if s.pending {
            return;
        }
        s.pending = true;
        s.count += 1;
    }
    let (out, size, shots, t) = (st.out.clone(), st.size, shots.clone(), t);
    commands.spawn(Screenshot::image(st.img.clone())).observe(move |ev: On<ScreenshotCaptured>, mut exit: MessageWriter<AppExit>| {
        let img = &ev.image;
        let fmt = img.texture_descriptor.format;
        let (w, h) = (img.width() as usize, img.height() as usize);
        let data = img.data.as_ref().expect("screenshot data");
        assert_eq!(fmt, TextureFormat::Rgba32Float);
        let px = |i: usize| f32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap());
        let lit = (0..w * h).filter(|&i| px(i * 4) > 0.0 || px(i * 4 + 1) > 0.0 || px(i * 4 + 2) > 0.0).count();
        let mut s = shots.lock().unwrap();
        println!("BASELINE capture {} at {t:.1} s: {lit} lit pixels", s.count);
        let stable = lit > 0 && lit.abs_diff(s.last_lit) * 1000 <= lit;
        s.last_lit = lit;
        s.pending = false;
        if !stable {
            return;
        }
        let f = data; // rgba f32, rows top-first
        std::fs::write(&out, f).unwrap();
        println!("BASELINE wrote {out}: {w}x{h} from {fmt:?} (requested {}x{})", size.x, size.y);
        exit.write(AppExit::Success);
    });
}
