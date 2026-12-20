//! Frame state, written by the main world each frame and read by the render world.

use crate::scenes::SceneUniforms;
use bevy::prelude::*;
use std::sync::{Arc, Mutex};

#[derive(Clone, Default)]
pub struct FrameState {
    pub time_ms: f64,
    pub light_on: bool,
    /// glTF scenes: the animated movers' poses at time_ms (scenes::SceneTime::poses), written with the frame
    pub poses: Vec<(Vec3, Mat3)>,
    /// glTF scenes with skins: the joints' world transforms at time_ms (scenes::SceneTime::joints), written with the frame
    pub joints: Vec<Mat4>,
    /// glTF scenes whose camera node is animated: its pose at time_ms (eye, world-from-camera rotation), written with
    /// the frame (gltf_anim.rs; none until the animation has posed it)
    pub anim_camera: Option<(Vec3, Mat3)>,
    pub bounce: bool,
    /// 0..0.98 blend toward the previous frame (0 = off)
    pub temporal: f32,
    /// direct sun + sphere lights (debug toggle)
    pub direct: bool,
    /// indirect light in the final shading (false: direct light only; the probes keep updating)
    pub gi: bool,
    /// base-colour textures on primary pixels (false: the material's mean albedo, as everything the GI sees)
    pub textures: bool,
    pub expo: f32,
    /// lens glare (flare.rs): on, strength (1: a real lens at f/8), iris blades, firefly clamp
    pub flare: bool,
    pub flare_i: f32,
    pub flare_blades: u32,
    pub flare_fireflies: bool,
    /// temporal antialiasing (taa.rs)
    pub taa: bool,
    /// -1 = no overlay, else cascade level to draw
    pub probes: i32,
    /// overlay colours probes by frames since their last update (scheduler view) instead of by level
    pub probe_age: bool,
    /// 0 normal, 1 irradiance only, 2 normals
    pub debug: u32,
    /// reflections: 0 off, 1 medium, 2 high, 3 full (viewer.rs REFL_STEPS)
    pub refl: u8,
    /// near-field diffuse ("cascade -1"): 0 probes only, 1 per-pixel trace, 2 SDF AO × probes
    pub near: u32,
    pub near_rays: u32,
    /// 1: near trace every pixel; 2: one pixel per 2x2 quad per frame (view.wgsl near_main)
    pub near_res: u32,
    pub near_dist: f32,
    pub near_hist: u32,
    /// master temporal switch: false = no history reused anywhere (cascade blend, near-field accumulation, quad reuse)
    pub history: bool,
    pub near_lv: u32,
    /// primary visibility: 0 exact scene_static ∪ scene_dynamic, 1 SDF provider trace, 2 mesh raster G-buffer
    pub primary: u32,
    /// camera-relative LOD (settings lod/lodPx/lodRR/lodRate/lodHit)
    pub lod: bool,
    /// level-0 range (m): where s0 projects to lodPx pixels (level i: R·2^i)
    pub lod_r: f32,
    pub lod_rr: u32,
    pub lod_vis: u32,
    pub lod_rate: f32,
    /// GPU ms per frame for the probe updates (setting giQuality, solver.rs GI_QUALITY_MS)
    pub gi_ms: f32,
    /// the clipmap brick cache's memory cap, MB (setting clipMB; None: the start's, `--clip-mb`)
    pub clip_mb: Option<f32>,
    /// direct-light shadow quality (setting shadowQuality, viewer.rs SHADOW_QUALITY): (grid stride, weak share)
    pub shadow_q: (u32, f32),
    /// scripted runs (shots, gates, benches): the probe updates get gi_ms at a nominal cost per texel (solver.rs
    /// TEXELS_PER_MS) rather than at the measured one, so what they converge to doesn't depend on the machine's load
    pub fixed_budget: bool,
    pub lod_hit_c0: bool,
    /// object-space mover probes (settings movers / moverContact)
    pub movers: bool,
    pub mover_contact: f32,
    /// pause the GI update (view still renders from the last solution)
    pub freeze: bool,
    /// view: 0 rc, 1 reference, 2 split, 3 diff (reference.rs)
    pub view: u32,
    /// diff: absolute instead of relative luminance error; error mapped to full colour; split divider (0..1)
    pub diff_abs: bool,
    pub diff_scale: f32,
    pub split: f32,
    /// benchmark phase of this frame: 0 none, 1 warm-up, 2 measured (GPU timings logged only for 2)
    pub bench: u8,
    /// in-process A/B of the move budget (BUDGET_AB, viewer.rs Bench): this benchmark frame does the work a move
    /// brings in all at once, as unbudgeted runs do
    pub budget_off: bool,
    /// scripted runs: save the output image (read back from the GPU, without the HUD) to this path
    pub capture: Option<String>,
    /// raw dump of this frame's output (Rgba16Float rows, header: width, height as u32), e.g. the ghost test
    pub capture_now: Vec<String>,
    pub scene: SceneUniforms,
    // camera
    pub eye: Vec3,
    pub rt: Vec3,
    pub up: Vec3,
    pub fw: Vec3,
    pub tan_h: f32,
    // output
    pub image: Option<Handle<Image>>,
    pub res: UVec2,
    pub overlay_size: f32,
    pub overlay_col: Vec3,
}

impl FrameState {
    /// The scene's animation inputs of this frame: every pass of a frame poses the movers from this one snapshot.
    pub fn scene_time(&self) -> crate::scenes::SceneTime {
        crate::scenes::SceneTime { time_ms: self.time_ms, light_on: self.light_on, poses: self.poses.clone(), joints: self.joints.clone() }
    }
}

#[derive(Resource, Clone, Default)]
pub struct SharedFrame(pub Arc<Mutex<FrameState>>);
