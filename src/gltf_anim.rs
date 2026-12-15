//! Animation of glTF scenes (scenes/gltf_scene.rs): Bevy loads the same .glb (bevy_gltf), plays all of its
//! animation clips (AnimationGraph + AnimationPlayer) paused at the frame time, and the movers and the camera take
//! their poses from the animated nodes' global transforms, and skinned meshes their joint matrices. The poses go into the frame state with the time they
//! were posed at (FrameState::poses, anim_camera), so a rendered frame takes them from its own snapshot: every pass
//! of the frame sees the same poses, those of the frame's time. Nothing of the spawned glTF scene is drawn by Bevy: its
//! cameras are deactivated, and surface-rc renders the scene itself.

use crate::scenes::gltf_scene;
use crate::state::SharedFrame;
use bevy::animation::graph::{AnimationGraph, AnimationGraphHandle, AnimationNodeIndex};
use bevy::animation::{AnimationClip, AnimationPlayer};
use bevy::gltf::Gltf;
use bevy::math::{Mat3, Mat4};
use bevy::prelude::*;
use bevy::world_serialization::WorldAssetRoot;

pub struct GltfAnimPlugin {
    /// the .glb, relative to the repository root (assets/scenes/<x>.glb)
    pub path: String,
    /// the glTF scene of it that is spawned, by name (None: its default scene)
    pub scene: Option<String>,
    pub frame: SharedFrame,
}

/// The system that writes the frame's mover poses (systems that read them run after it).
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub struct AnimPoses;

#[derive(Resource)]
struct Anim {
    path: String,
    scene: Option<String>,
    frame: SharedFrame,
    gltf: Option<Handle<Gltf>>,
    graph: Option<(Handle<AnimationGraph>, Vec<(AnimationNodeIndex, Handle<AnimationClip>)>)>,
    movers: Vec<String>,
    joints: Vec<String>,
    camera: Option<String>,
}

impl Plugin for GltfAnimPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(Anim {
            path: self.path.clone(),
            scene: self.scene.clone(),
            frame: self.frame.clone(),
            gltf: None,
            graph: None,
            movers: gltf_scene::mover_nodes(),
            joints: gltf_scene::skin_joints(),
            camera: gltf_scene::animated_camera(),
        })
        .add_systems(Update, load)
        // after Update, where the viewer sets the frame's time
        .add_systems(PostUpdate, drive.before(bevy::app::AnimationSystems))
        .add_systems(PostUpdate, (no_cameras, read_poses.in_set(AnimPoses)).after(TransformSystems::Propagate));
    }
}

fn load(mut a: ResMut<Anim>, server: Res<AssetServer>, gltfs: Res<Assets<Gltf>>, mut graphs: ResMut<Assets<AnimationGraph>>, mut commands: Commands) {
    if a.graph.is_some() {
        return;
    }
    let Some(h) = a.gltf.clone() else {
        // the asset root is the repository's assets/ (main.rs AssetPlugin)
        let rel = a.path.strip_prefix("assets/").unwrap_or(&a.path).to_string();
        a.gltf = Some(server.load(rel));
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
    commands.spawn(WorldAssetRoot(root));
}

/// every clip playing, paused at the frame time (wrapped into each clip's duration)
fn drive(a: Res<Anim>, clips: Res<Assets<AnimationClip>>, mut players: Query<(Entity, &mut AnimationPlayer, Option<&AnimationGraphHandle>)>, mut commands: Commands) {
    let Some((graph, nodes)) = &a.graph else { return };
    let t = (a.frame.0.lock().unwrap().time_ms / 1000.0) as f32;
    for (e, mut p, h) in &mut players {
        if h.is_none() {
            commands.entity(e).insert(AnimationGraphHandle(graph.clone()));
        }
        for (n, clip) in nodes {
            let d = clips.get(clip).map_or(0.0, |c| c.duration());
            p.play(*n).seek_to(if d > 0.0 { t.rem_euclid(d) } else { 0.0 }).pause();
        }
    }
}

/// the glTF's cameras are only read, never rendered by Bevy
fn no_cameras(mut cams: Query<&mut Camera, (Added<Camera>, With<Name>)>) {
    for mut c in &mut cams {
        c.is_active = false;
    }
}

/// the movers', the skin joints' and the animated camera's poses at the frame's time into the frame state (the rest
/// pose of a mover or joint whose node isn't spawned yet)
fn read_poses(a: Res<Anim>, nodes: Query<(&Name, &GlobalTransform)>) {
    let mut poses = gltf_scene::rest_poses();
    let mut joints: Vec<Option<Mat4>> = vec![None; a.joints.len()];
    let mut camera = None;
    for (name, g) in &nodes {
        let (_, rot, pos) = g.to_scale_rotation_translation();
        if let Some(i) = a.movers.iter().position(|m| m.as_str() == name.as_str()) {
            poses[i] = (pos, Mat3::from_quat(rot));
        }
        if let Some(j) = a.joints.iter().position(|j| j.as_str() == name.as_str()) {
            joints[j] = Some(g.to_matrix());
        }
        if a.camera.as_deref() == Some(name.as_str()) {
            camera = Some((pos, Mat3::from_quat(rot)));
        }
    }
    let mut f = a.frame.0.lock().unwrap();
    f.poses = poses;
    // every joint or none: skin_matrices falls back to the rest pose for all of them
    f.joints = joints.into_iter().collect::<Option<Vec<Mat4>>>().unwrap_or_default();
    f.anim_camera = camera;
}
