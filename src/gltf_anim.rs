//! Animation of glTF scenes (scenes/gltf_scene.rs): Bevy loads the .glb's nodes and animations (`moving_parts`: no
//! meshes, textures or cameras, which would be read and decoded for nothing) with bevy_gltf, plays all of its
//! animation clips (AnimationGraph + AnimationPlayer) paused at the frame time, and the movers and the camera take
//! their poses from the animated nodes' global transforms, and skinned meshes their joint matrices. The poses go into the frame state with the time they
//! were posed at (FrameState::poses, anim_camera), so a rendered frame takes them from its own snapshot: every pass
//! of the frame sees the same poses, those of the frame's time. A scene switch (loader.rs) ends the animation
//! (`stop`: the spawned scene and the glb's assets go) and starts the next scene's (`start`).

use crate::scenes::gltf_scene;
use crate::state::SharedFrame;
use bevy::animation::graph::{AnimationGraph, AnimationGraphHandle, AnimationNodeIndex};
use bevy::animation::{AnimationClip, AnimationPlayer};
use bevy::asset::io::embedded::EmbeddedAssetRegistry;
use bevy::gltf::Gltf;
use bevy::math::{Mat3, Mat4};
use bevy::prelude::*;
use bevy::world_serialization::WorldAssetRoot;
use serde_json::Value;
use std::path::Path;

/// The systems; a scene's animation runs while its `Anim` exists (`start`, `stop`).
pub struct GltfAnimPlugin;

/// The system that writes the frame's mover poses (systems that read them run after it).
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub struct AnimPoses;

/// A scene's animation, ready to play.
pub struct AnimBuild {
    /// the .glb, relative to the repository root (assets/scenes/<x>.glb)
    pub path: String,
    /// its nodes and animations (`moving_parts`)
    pub glb: Vec<u8>,
    /// the glTF scene of it to play, by name (None: its default scene)
    pub scene: Option<String>,
}

#[derive(Resource)]
struct Anim {
    path: String,
    /// the glTF scene of it that is spawned, by name (None: its default scene)
    scene: Option<String>,
    gltf: Option<Handle<Gltf>>,
    /// the spawned glTF scene
    root: Option<Entity>,
    graph: Option<(Handle<AnimationGraph>, Vec<(AnimationNodeIndex, Handle<AnimationClip>)>)>,
    movers: Vec<String>,
    joints: Vec<String>,
    camera: Option<String>,
}

impl Plugin for GltfAnimPlugin {
    fn build(&self, app: &mut App) {
        let on = resource_exists::<Anim>;
        app.add_systems(Update, load.run_if(on))
            // after Update, where the viewer sets the frame's time
            .add_systems(PostUpdate, drive.before(bevy::app::AnimationSystems).run_if(on))
            .add_systems(PostUpdate, read_poses.in_set(AnimPoses).run_if(on).after(TransformSystems::Propagate));
    }
}

/// The glb `raw` with its scenes, nodes and animations alone. Errors name what is malformed.
pub fn moving_parts(raw: &[u8]) -> Result<Vec<u8>, String> {
    let glb = gltf::binary::Glb::from_slice(raw).map_err(|e| e.to_string())?;
    let bin = glb.bin.as_deref().unwrap_or(&[]);
    let old: Value = serde_json::from_slice(&glb.json).map_err(|e| e.to_string())?;
    let mut new = serde_json::Map::new();
    for k in ["asset", "scene", "scenes", "nodes", "animations"] {
        if let Some(v) = old.get(k) {
            new.insert(k.into(), v.clone());
        }
    }
    for n in new.get_mut("nodes").and_then(Value::as_array_mut).into_iter().flatten().filter_map(Value::as_object_mut) {
        n.retain(|k, _| !matches!(k.as_str(), "mesh" | "skin" | "camera" | "weights" | "extensions"));
    }
    // the accessors that the clips read, their bytes one after another
    let (mut accessors, mut views, mut bytes) = (vec![], vec![], vec![]);
    let mut at = std::collections::HashMap::new();
    for a in new.get_mut("animations").and_then(Value::as_array_mut).into_iter().flatten() {
        // (morph weights belong to meshes)
        if let Some(c) = a["channels"].as_array_mut() {
            c.retain(|c| c["target"]["path"] != "weights");
        }
        for s in a["samplers"].as_array_mut().into_iter().flatten() {
            for k in ["input", "output"] {
                let i = s[k].as_u64().ok_or("an animation sampler without its accessors")?;
                let n = match at.get(&i) {
                    Some(&n) => n,
                    None => {
                        let mut acc = old["accessors"][i as usize].clone();
                        for p in ["", "/sparse/indices", "/sparse/values"] {
                            let Some(v) = acc.pointer_mut(p).and_then(|o| o.get_mut("bufferView")) else { continue };
                            let mut view = old["bufferViews"][v.as_u64().unwrap_or(u64::MAX) as usize].clone();
                            let (o, n) = (view["byteOffset"].as_u64().unwrap_or(0) as usize, view["byteLength"].as_u64().unwrap_or(0) as usize);
                            let part = bin.get(o..o + n).filter(|_| view["buffer"] == 0).ok_or("an animation outside the glb's own buffer")?;
                            view["byteOffset"] = bytes.len().into();
                            bytes.extend_from_slice(part);
                            bytes.resize(bytes.len().next_multiple_of(4), 0);
                            *v = views.len().into();
                            views.push(view);
                        }
                        accessors.push(acc);
                        at.insert(i, accessors.len() - 1);
                        accessors.len() - 1
                    }
                };
                s[k] = n.into();
            }
        }
    }
    if !bytes.is_empty() {
        new.insert("buffers".into(), serde_json::json!([{ "byteLength": bytes.len() }]));
        new.insert("bufferViews".into(), views.into());
        new.insert("accessors".into(), accessors.into());
    }
    let json = serde_json::to_vec(&new).map_err(|e| e.to_string())?;
    let header = gltf::binary::Header { magic: *b"glTF", version: 2, length: 0 };
    gltf::binary::Glb { header, json: json.into(), bin: (!bytes.is_empty()).then(|| bytes.into()) }.to_vec().map_err(|e| e.to_string())
}

/// Play the animation for the scene that gltf_scene has loaded.
pub fn start(world: &mut World, AnimBuild { path, glb, scene }: AnimBuild) {
    world.resource::<EmbeddedAssetRegistry>().insert_asset(path.clone().into(), Path::new(&path), glb);
    world.insert_resource(Anim {
        path,
        scene,
        gltf: None,
        root: None,
        graph: None,
        movers: gltf_scene::mover_nodes(),
        joints: gltf_scene::skin_joints(),
        camera: gltf_scene::animated_camera(),
    });
}

/// End the animation: the spawned glTF scene, and the glb's assets with the last handles to them.
pub fn stop(world: &mut World) {
    if let Some(a) = world.remove_resource::<Anim>() {
        if let Some(e) = a.root.and_then(|e| world.get_entity_mut(e).ok()) {
            e.despawn();
        }
    }
}

fn load(mut a: ResMut<Anim>, server: Res<AssetServer>, gltfs: Res<Assets<Gltf>>, mut graphs: ResMut<Assets<AnimationGraph>>, mut commands: Commands) {
    if a.graph.is_some() {
        return;
    }
    let Some(h) = a.gltf.clone() else {
        a.gltf = Some(server.load(format!("embedded://{}", a.path)));
        return;
    };
    let Some(g) = gltfs.get(&h) else { return };
    let (graph, nodes) = AnimationGraph::from_clips(g.animations.iter().cloned());
    a.graph = Some((graphs.add(graph), nodes.into_iter().zip(g.animations.iter().cloned()).collect()));
    // the same glTF scene as gltf_scene::scene and mesh::load_gltf read (mesh::pick_scene)
    let root = match &a.scene {
        Some(n) => g.named_scenes.get(n.as_str()).unwrap_or_else(|| panic!("{}: no glTF scene named {n:?}", a.path)).clone(),
        None => g.default_scene.clone().unwrap_or_else(|| g.scenes[0].clone()),
    };
    a.root = Some(commands.spawn(WorldAssetRoot(root)).id());
}

/// every clip playing, paused at the frame time (wrapped into each clip's duration)
fn drive(a: Res<Anim>, frame: Res<SharedFrame>, clips: Res<Assets<AnimationClip>>, mut players: Query<(Entity, &mut AnimationPlayer, Option<&AnimationGraphHandle>)>, mut commands: Commands) {
    let Some((graph, nodes)) = &a.graph else { return };
    let mut f = frame.0.lock().unwrap();
    let t = (f.time_ms / 1000.0) as f32;
    let length = |clip: &Handle<AnimationClip>| clips.get(clip).map_or(0.0, |c| c.duration());
    f.loops = nodes.iter().map(|(_, clip)| length(clip)).filter(|d| *d > 0.0).map(|d| t.div_euclid(d) as i32 as u32).fold(0, u32::wrapping_add);
    drop(f);
    for (e, mut p, h) in &mut players {
        if h.is_none() {
            commands.entity(e).insert(AnimationGraphHandle(graph.clone()));
        }
        for (n, clip) in nodes {
            let d = length(clip);
            p.play(*n).seek_to(if d > 0.0 { t.rem_euclid(d) } else { 0.0 }).pause();
        }
    }
}

/// the movers', the skin joints' and the animated camera's poses at the frame's time into the frame state (the rest
/// pose of a mover or joint whose node isn't spawned yet)
fn read_poses(a: Res<Anim>, frame: Res<SharedFrame>, nodes: Query<(&Name, &GlobalTransform)>) {
    let mut poses = gltf_scene::rest_poses();
    let mut camera = None;
    for (name, g) in &nodes {
        let (_, rot, pos) = g.to_scale_rotation_translation();
        if let Some(i) = a.movers.iter().position(|m| m.as_str() == name.as_str()) {
            poses[i] = (pos, Mat3::from_quat(rot));
        }
        if a.camera.as_deref() == Some(name.as_str()) {
            camera = Some((pos, Mat3::from_quat(rot)));
        }
    }
    let joints = joint_poses(&a.joints, nodes.iter().map(|(name, g)| (name.as_str(), g.to_matrix())));
    let mut f = frame.0.lock().unwrap();
    f.poses = poses;
    f.joints = joints;
    f.anim_camera = camera;
}

/// The joints' world transforms, from the spawned nodes' by name (several may follow one node): every joint's or none
/// (skin_matrices falls back to the rest pose for all of them).
pub fn joint_poses<'a>(joints: &[String], nodes: impl Iterator<Item = (&'a str, Mat4)>) -> Vec<Mat4> {
    let mut at: Vec<Option<Mat4>> = vec![None; joints.len()];
    for (name, m) in nodes {
        for (j, _) in joints.iter().enumerate().filter(|(_, j)| j.as_str() == name) {
            at[j] = Some(m);
        }
    }
    at.into_iter().collect::<Option<Vec<Mat4>>>().unwrap_or_default()
}

#[cfg(test)]
mod tests {
    /// Of a scene's glb the animation keeps every node, by index and name, and every clip's keys, and no mesh or image.
    #[test]
    fn moving_parts_keep_nodes_and_clips() {
        let keys = |g: &gltf::Gltf| -> Vec<Vec<f32>> {
            let read = |a: gltf::Accessor| -> Vec<f32> {
                let v = a.view().unwrap();
                let n = a.count() * a.dimensions().multiplicity() * 4;
                let at = v.offset() + a.offset();
                g.blob.as_ref().unwrap()[at..at + n].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
            };
            g.animations().flat_map(|a| a.samplers().flat_map(|s| [read(s.input()), read(s.output())]).collect::<Vec<_>>()).collect()
        };
        for f in ["tokyo", "street", "character"] {
            let raw = std::fs::read(format!("{}/assets/scenes/{f}.glb", env!("CARGO_MANIFEST_DIR"))).unwrap();
            let (a, b) = (gltf::Gltf::from_slice(&raw).unwrap(), gltf::Gltf::from_slice(&super::moving_parts(&raw).unwrap()).unwrap());
            let nodes = |g: &gltf::Gltf| g.nodes().map(|n| (n.name().map(String::from), n.transform().matrix(), n.children().map(|c| c.index()).collect::<Vec<_>>())).collect::<Vec<_>>();
            assert_eq!(nodes(&a), nodes(&b), "{f}");
            assert_eq!(keys(&a), keys(&b), "{f}");
            assert!(b.meshes().len() == 0 && b.images().len() == 0, "{f}");
        }
    }
}
