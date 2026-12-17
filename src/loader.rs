//! The running app's scene: installed from a `SceneBuild` (main.rs build_scene) and torn down for the next one, while
//! the app, its window and GPU device stay. A scene is its main-world resources (ViewerConfig, Controls), the glTF
//! animation (gltf_anim.rs), the scene globals of gltf_scene.rs, and the render world's GPU state, which render.rs
//! builds from the SceneSlot's SolverInit and drops when the slot moves on to another scene.
//!
//! Switching (the web page's rc_load, main.rs web_load): `unload` asks the app to tear the current scene down at its
//! next update and `claimed` turns false once it has; the next scene is then built (which loads it into gltf_scene's
//! globals) and handed over with `submit`, installed at the app's next update.

use crate::solver::SolverInit;
use crate::state::{FrameState, SharedFrame};
use crate::viewer::{Controls, ViewerConfig};
use bevy::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// A scene built on the CPU, ready to install: the render world's GPU setup data, the viewer's configuration, and the
/// glb that Bevy animates (its path and glTF scene).
pub struct SceneBuild {
    pub init: SolverInit,
    pub cfg: ViewerConfig,
    pub anim: Option<(String, Option<String>)>,
}

/// The render world's scene: its generation, and its SolverInit until render.rs takes it to build the GPU state.
#[derive(Default)]
pub struct Slot {
    pub scene: u32,
    pub init: Option<SolverInit>,
}

/// Shared by the main and render worlds.
#[derive(Resource, Clone, Default)]
pub struct SceneSlot(pub Arc<Mutex<Slot>>);

/// Requests for the app's next update: tear the scene down, or install a built one.
static UNLOAD: AtomicBool = AtomicBool::new(false);
static PENDING: Mutex<Option<SceneBuild>> = Mutex::new(None);
/// A scene is installed, or built and waiting to be: gltf_scene's globals are its own.
static CLAIMED: AtomicBool = AtomicBool::new(false);

#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
pub fn claimed() -> bool {
    CLAIMED.load(Ordering::Acquire)
}

/// Ask the app to tear down its scene (or drop the one waiting) at its next update; `claimed` then turns false.
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
pub fn unload() {
    if claimed() {
        UNLOAD.store(true, Ordering::Release);
    }
}

/// Hand a built scene to the running app, which installs it at its next update. Only when nothing is `claimed`.
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
pub fn submit(b: SceneBuild) {
    assert!(!claimed(), "a scene was submitted while another one holds the scene globals");
    CLAIMED.store(true, Ordering::Release);
    *PENDING.lock().unwrap() = Some(b);
}

pub struct LoaderPlugin;

impl Plugin for LoaderPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(First, requests);
    }
}

fn requests(world: &mut World) {
    if UNLOAD.swap(false, Ordering::AcqRel) {
        PENDING.lock().unwrap().take();
        teardown(world);
        CLAIMED.store(false, Ordering::Release);
    }
    let pending = PENDING.lock().unwrap().take();
    if let Some(b) = pending {
        install(world, b);
    }
}

/// Make `b` the app's scene (the first one before the app runs, main.rs run; later ones from `submit`).
pub fn install(world: &mut World, b: SceneBuild) {
    CLAIMED.store(true, Ordering::Release);
    world.insert_resource(Controls::new(&b.cfg));
    world.insert_resource(b.cfg);
    if let Some((path, scene)) = b.anim {
        crate::gltf_anim::start(world, path, scene);
    }
    let mut slot = world.resource::<SceneSlot>().0.lock().unwrap();
    slot.scene += 1;
    slot.init = Some(b.init);
}

/// Remove the current scene: the render world drops its GPU state at its next frame, the frame state keeps only the
/// output image (the window's, not the scene's).
fn teardown(world: &mut World) {
    world.remove_resource::<ViewerConfig>();
    world.remove_resource::<Controls>();
    crate::gltf_anim::stop(world);
    {
        let mut slot = world.resource::<SceneSlot>().0.lock().unwrap();
        slot.scene += 1;
        slot.init = None;
    }
    {
        let shared = world.resource::<SharedFrame>();
        let mut f = shared.0.lock().unwrap();
        let (image, res) = (f.image.take(), f.res);
        *f = FrameState { image, res, ..default() };
    }
    crate::viewer::UI_STATE.lock().unwrap().clear();
    crate::scenes::gltf_scene::unload();
}
