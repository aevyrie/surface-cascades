//! Plain-Bevy baseline: renders a glTF test scene (assets/scenes/<x>.glb) the way a stock Bevy 3D app would, as the
//! "no GI" point of comparison next to surface-rc and Cycles. An approximation by design:
//! - Bevy's glTF loader and StandardMaterial, its shadowed punctual lights, no ambient light and no environment
//!   lighting (the scene's sky colour, extras {"sky": [r, g, b]}, is only the background);
//! - emissive geometry glows but lights nothing by itself, so each tagged light gets a point light, as a Bevy user
//!   would add one: a sphere light ({"light": "sphere"}) a point light with its radius and the same power
//!   (4 pi^2 r^2 L lm), a rectangle light ({"light": "rect"}) a point light 5 cm in front of it with the
//!   rectangle's on-axis intensity (L A cd, i.e. 4 pi L A lm);
//! - the sun is the glTF directional light (illuminance = irradiance), with shadows;
//! - the glb's animation plays, paused at the given time; exposure 1 (ev100 = -log2 1.2), no tonemapping.
//!
//!   bevy-baseline <scene.glb> <camera node> <time_ms> <out.f32> [WxH]
//!
//! Writes the linear image as rgba f32, rows top-first (scene_diff.py reads it).

use bevy::animation::graph::{AnimationGraph, AnimationGraphHandle, AnimationNodeIndex};
use bevy::animation::AnimationClip;
use bevy::app::ScheduleRunnerPlugin;
use bevy::camera::{Exposure, Hdr, ImageRenderTarget, RenderTarget};
use bevy::gltf::{Gltf, GltfExtras};
use bevy::light::GlobalAmbientLight;
use bevy::mesh::VertexAttributeValues;
use bevy::prelude::*;
use bevy::render::gpu_readback::{Readback, ReadbackComplete};
use bevy::render::render_resource::{TextureFormat, TextureUsages};
use bevy::render::view::{DebandDither, Tonemapping};
use bevy::window::ExitCondition;
use bevy::world_serialization::WorldAssetRoot;
use std::f32::consts::PI;
use std::time::Duration;

/// frames rendered after the scene is set up before the image is read (shadow maps, animation, pipelines)
const SETTLE_FRAMES: u32 = 30;

#[derive(Resource)]
struct St {
    file: String,
    camera: String,
    t: f32,
    out: String,
    size: UVec2,
    sky: Vec3,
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
    App::new()
        .add_plugins(
            DefaultPlugins
                .set(AssetPlugin { file_path: glb.parent().unwrap().to_string_lossy().into(), ..default() })
                .set(WindowPlugin { primary_window: None, exit_condition: ExitCondition::DontExit, ..default() })
                .disable::<bevy::winit::WinitPlugin>(),
        )
        .add_plugins(ScheduleRunnerPlugin::run_loop(Duration::from_millis(1)))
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
    img.texture_descriptor.usage |= TextureUsages::COPY_SRC; // read back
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
    mut cams: Query<(Entity, &Name, &mut Camera)>,
    tagged: Query<(Entity, &GltfExtras)>,
    children: Query<&Children>,
    prims: Query<(&Mesh3d, &MeshMaterial3d<StandardMaterial>)>,
    meshes: Res<Assets<Mesh>>,
    mats: Res<Assets<StandardMaterial>>,
    mut points: Query<&mut PointLight>,
    mut suns: Query<&mut DirectionalLight>,
    mut commands: Commands,
) {
    if let Some(n) = st.ready.as_mut() {
        *n += 1;
        return;
    }
    if !cams.iter().any(|(_, n, _)| n.as_str() == st.camera) || tagged.is_empty() && st.graph.is_none() {
        return;
    }
    for (e, name, mut cam) in &mut cams {
        if name.as_str() != st.camera {
            cam.is_active = false;
            continue;
        }
        cam.clear_color = ClearColorConfig::Custom(Color::linear_rgb(st.sky.x, st.sky.y, st.sky.z));
        commands.entity(e).insert((
            RenderTarget::Image(ImageRenderTarget { handle: st.img.clone(), scale_factor: 1.0 }),
            Hdr,
            Tonemapping::None,
            DebandDither::Disabled,
            Exposure { ev100: -(1.2f32).log2() },
        ));
    }
    // a point light for every tagged light: on each emissive primitive of the tagged node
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
            let light = if kind == "sphere" {
                let r = p.iter().map(|v| v.distance(centre)).fold(0.0, f32::max);
                (centre, PointLight { color, intensity: 4.0 * PI * PI * r * r * l.max_element(), radius: r, range: 100.0, shadow_maps_enabled: true, ..default() })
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
                (centre + nrm * 0.05, PointLight { color, intensity: 4.0 * PI * l.max_element() * area, range: 100.0, shadow_maps_enabled: true, ..default() })
            };
            println!("BASELINE {kind} light: centre {:?} radius {} intensity {} lm", light.0, light.1.radius, light.1.intensity);
            commands.entity(c).with_child((light.1, Transform::from_translation(light.0)));
        }
    }
    for mut p in &mut points {
        p.shadow_maps_enabled = true;
    }
    for mut s in &mut suns {
        s.shadow_maps_enabled = true;
    }
    st.ready = Some(0);
}

fn read(st: Res<St>, mut done: Local<bool>, mut commands: Commands) {
    if *done || st.ready.is_none_or(|n| n < SETTLE_FRAMES) {
        return;
    }
    *done = true;
    let (out, size) = (st.out.clone(), st.size);
    commands.spawn(Readback::texture(st.img.clone())).observe(move |ev: On<ReadbackComplete>, mut exit: MessageWriter<AppExit>| {
        let px = (size.x * size.y * 4) as usize;
        let data: &[u8] = &ev.data;
        let row = data.len() / size.y as usize; // bytes per (possibly padded) row
        let mut f = Vec::with_capacity(px * 4);
        for y in 0..size.y as usize {
            f.extend_from_slice(&data[y * row..y * row + size.x as usize * 16]);
        }
        std::fs::write(&out, &f).unwrap();
        println!("BASELINE wrote {out}");
        exit.write(AppExit::Success);
    });
}
