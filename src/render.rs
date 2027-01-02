//! Render-world glue: creates the solver + view passes from the scene's `SolverInit` (loader.rs SceneSlot; a new
//! scene there drops the current one's), writes the frame uniform,
//! encodes all GI passes in the `RenderGraph` schedule (before Bevy's camera driver, so the UI that
//! displays the output image sees this frame's result), and reads back GPU timings.

use crate::gpu_util::FrameUniform;
use crate::scenes::{MAX_LIGHTS, MAX_RECTS};
use crate::perf::{GpuTimer, SharedPerf};
use crate::loader::SceneSlot;
use crate::solver::Solver;
use crate::state::{FrameState, SharedFrame};
use crate::viewer::{RefInit, ViewPasses};
use bevy::core_pipeline::core_2d::main_opaque_pass_2d;
use bevy::core_pipeline::schedule::{camera_driver, Core2d};
use bevy::ecs::schedule::ScheduleCleanupPolicy;
use bevy::platform::time::Instant;
use bevy::prelude::*;
use bevy::render::render_asset::RenderAssets;
use bevy::render::renderer::{RenderContext, RenderDevice, RenderGraph, RenderGraphSystems, RenderQueue};
use bevy::render::texture::GpuImage;
use bevy::render::view::prepare_windows;
use bevy::render::{ExtractSchedule, Render, RenderApp, RenderSystems};

#[derive(Resource, Clone)]
pub struct SharedPerfRes(pub SharedPerf);

/// Natively a dropped GPU resource is freed at once; the web's scope (web.rs) destroys a scene's resources with it.
#[cfg(target_arch = "wasm32")]
use crate::web::GpuScope;
#[cfg(not(target_arch = "wasm32"))]
struct GpuScope;
#[cfg(not(target_arch = "wasm32"))]
struct GpuScopeEntered;
#[cfg(not(target_arch = "wasm32"))]
impl GpuScope {
    fn new() -> Self {
        GpuScope
    }
    fn enter(&self) -> GpuScopeEntered {
        GpuScopeEntered
    }
}

/// The web: a scene's brick cache (clipmap.rs), created before its other GPU resources and in the scope they join.
#[cfg(target_arch = "wasm32")]
struct PoolWait {
    scene: u32,
    gpu: GpuScope,
    mb: f32,
    tex: wgpu::Texture,
    /// the GPU had no room for it, once that is known
    failed: std::sync::Arc<std::sync::OnceLock<bool>>,
}

#[cfg(target_arch = "wasm32")]
impl PoolWait {
    fn new(device: &wgpu::Device, scene: u32, fields: &crate::clipmap::FieldsInit, mb: f32) -> Self {
        let gpu = GpuScope::new();
        let entered = gpu.enter();
        let (tex, err) = fields.try_pool(device, mb);
        drop(entered);
        let failed = std::sync::Arc::new(std::sync::OnceLock::new());
        let set = failed.clone();
        wasm_bindgen_futures::spawn_local(async move {
            let _ = set.set(err.await);
        });
        Self { scene, gpu, mb, tex, failed }
    }
}

#[derive(Resource)]
struct Gi {
    /// web: this scene's pipelines haven't all compiled yet
    starting: bool,
    /// the scene (SceneSlot generation) this was built for
    scene: u32,
    /// the GPU resources made for the scene (by prepare_gi and run_gi)
    gpu: GpuScope,
    solver: Solver,
    view: ViewPasses,
    timer: GpuTimer,
    /// the material painted anew (FrameState::paint)
    painted: Option<(usize, [f32; 3], [f32; 3])>,
    /// the frame's buffer writes: gathered by prepare_gi, encoded first by run_gi
    uploads: crate::gpu_util::Uploads,
    frame: FrameState,
    /// this frame is not lit: the scene starts, or (on the web) a pipeline compiles
    waiting: bool,
    have_image: bool,
    /// offscreen capture: (path, readback buffer, size, padded row bytes, mapped flag)
    capture: Option<(String, wgpu::Buffer, UVec2, u32, std::sync::Arc<std::sync::atomic::AtomicU8>)>,
    capture_tex: Option<wgpu::Texture>,
    captured: Vec<String>,
    /// raw per-frame dumps in flight (FrameState::capture_now)
    raw_caps: Vec<(String, wgpu::Buffer, UVec2, u32, std::sync::Arc<std::sync::atomic::AtomicU8>)>,
    /// benchmarks and timing runs: the end of the last frame's GPU work, waited for after the next frame is submitted
    in_flight: Option<wgpu::SubmissionIndex>,
}

/// scripted run without a window (set by main before the app starts)
pub static HEADLESS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// `--timing` (set by main with HEADLESS): a scripted run paced as the live app is, one frame in flight and a move's CPU
/// work budgeted. Its readbacks then arrive when the GPU gets to them, so its images can differ from run to run.
pub static TIMING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub struct GiRenderPlugin {
    pub frame: SharedFrame,
    pub perf: SharedPerf,
    pub slot: SceneSlot,
}

impl Plugin for GiRenderPlugin {
    fn build(&self, app: &mut App) {
        let render_app = app.sub_app_mut(RenderApp);
        render_app
            .insert_resource(self.frame.clone())
            .insert_resource(self.slot.clone())
            .insert_resource(SharedPerfRes(self.perf.clone()))
            .init_resource::<FrameSnap>()
            .init_resource::<RenderClock>()
            .add_systems(ExtractSchedule, snapshot_frame)
            .add_systems(Render, prepare_gi.in_set(RenderSystems::Prepare))
            .add_systems(Render, gpu_slot.in_set(RenderSystems::Prepare).after(prepare_gi))
            .add_systems(Render, readback_timings.in_set(RenderSystems::Cleanup))
            .add_systems(RenderGraph, (run_gi.before(camera_driver), end_gi.after(camera_driver).in_set(RenderGraphSystems::Render)))
            // the frame's CPU sections (RenderClock)
            .add_systems(Render, (clock_start.before(RenderSystems::ExtractCommands), clock_mark.before(prepare_windows), clock_acquired.after(prepare_windows).before(RenderSystems::Prepare)))
            .add_systems(RenderGraph, clock_submitted.in_set(RenderGraphSystems::Finish));
        // the 2D camera draws only UI (the picture is a node of it), whose pass clears the target if it is the first; this one would
        // clear it and a depth buffer, and draw nothing
        render_app.remove_systems_in_set(Core2d, main_opaque_pass_2d, ScheduleCleanupPolicy::RemoveSystemsOnly).expect("Bevy's 2D graph");
        // Bevy's hot patch plugin only marks the main world; the render world's executors refresh their systems'
        // function pointers when its own HotPatchChanges changes
        #[cfg(feature = "hotpatch")]
        render_app.init_resource::<bevy::ecs::HotPatchChanges>().add_systems(ExtractSchedule, forward_hotpatch);
    }
}

#[cfg(feature = "hotpatch")]
fn forward_hotpatch(main: bevy::render::Extract<Res<bevy::ecs::HotPatchChanges>>, mut render: ResMut<bevy::ecs::HotPatchChanges>) {
    if main.is_changed() {
        render.set_changed();
    }
}

/// The render thread's CPU sections of a frame (perf.rs): when it started, the end of the last section, and the waits
/// its total leaves out.
#[derive(Resource)]
struct RenderClock {
    start: Instant,
    mark: Instant,
    waits: f64,
    /// sections timed before the frame's `Gi` is at hand (ms)
    sync: f64,
    acquire: f64,
    submit: f64,
}

impl Default for RenderClock {
    fn default() -> Self {
        let now = Instant::now();
        Self { start: now, mark: now, waits: 0.0, sync: 0.0, acquire: 0.0, submit: 0.0 }
    }
}

impl RenderClock {
    /// ms since the last mark, which moves to now
    fn lap(&mut self) -> f64 {
        let now = Instant::now();
        (now - std::mem::replace(&mut self.mark, now)).as_secs_f64() * 1e3
    }
}

fn clock_start(mut c: ResMut<RenderClock>) {
    *c = RenderClock { sync: crate::perf::since_main_end(), ..default() };
}

fn clock_mark(mut c: ResMut<RenderClock>) {
    c.lap();
}

/// The window's next surface texture is here (with vsync, the wait for the display).
fn clock_acquired(mut c: ResMut<RenderClock>) {
    c.acquire = c.lap();
    c.waits += c.acquire;
}

/// The frame's command buffers are finished and submitted (since end_gi).
fn clock_submitted(mut c: ResMut<RenderClock>) {
    c.submit = c.lap();
}

/// The main world's frame state as of its last update. Taken during extraction, while the main world waits, so each
/// rendered frame uses the state of exactly the update before it (the shared state itself is written by the next
/// update while this frame renders). Raw captures accumulate until prepare_gi takes them.
#[derive(Resource, Default)]
struct FrameSnap(FrameState);

fn snapshot_frame(shared: Res<SharedFrame>, mut snap: ResMut<FrameSnap>) {
    let mut s = shared.0.lock().unwrap();
    let mut pending = std::mem::take(&mut snap.0.capture_now);
    snap.0 = s.clone();
    pending.append(&mut s.capture_now);
    snap.0.capture_now = pending;
}

/// A scene's passes: its buffers, textures and pipelines. Those of the frame's debug view, primary mode and reference view
/// are among them, so a scripted run's GPU slot (gpu_slot, taken on a later frame) has nothing left to compile.
pub fn passes(device: &wgpu::Device, queue: &wgpu::Queue, init: crate::solver::SolverInit, f: &FrameState) -> (Solver, ViewPasses) {
    let solver = Solver::new(device, queue, &init);
    let mut view = ViewPasses::new(device, queue, &solver.prelude, &solver, init.time_dep, RefInit { opts: init.ref_opts, diag: init.diag, scene: init.ref_scene, raster: init.raster }, init.vskip);
    view.select_pipeline(device, &solver, f);
    view.select_reference(device, &solver, f);
    (solver, view)
}

fn prepare_gi(
    mut commands: Commands,
    gi: Option<ResMut<Gi>>,
    slot: Res<SceneSlot>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    mut snap: ResMut<FrameSnap>,
    perf: Res<SharedPerfRes>,
    images: Res<RenderAssets<GpuImage>>,
    #[cfg(not(target_arch = "wasm32"))] adapter: Res<bevy::render::renderer::RenderAdapter>,
    #[cfg(target_arch = "wasm32")] mut announced: Local<u32>,
    #[cfg(target_arch = "wasm32")] mut wait: Local<Option<PoolWait>>,
) {
    let wdev = device.wgpu_device();
    crate::shaders::reload(wdev);
    let mut slot = slot.0.lock().unwrap();
    // another scene: this one goes (its GPU resources with it), the next is built on a later frame
    if gi.as_ref().is_some_and(|gi| gi.scene != slot.scene) {
        commands.remove_resource::<Gi>();
        return;
    }
    let Some(mut gi) = gi else {
        #[cfg(target_arch = "wasm32")]
        crate::web::forget_compiles();
        if slot.init.is_none() {
            #[cfg(target_arch = "wasm32")]
            wait.take();
            return;
        }
        // web: the scene setup below blocks the page, so the status line says what comes next a frame before it (the
        // page then counts the compiles, web/pipelines.js)
        #[cfg(target_arch = "wasm32")]
        if std::mem::replace(&mut *announced, slot.scene) != slot.scene {
            crate::web::status("compiling shaders...");
            return;
        }
        // the clipmap's brick cache: natively its size from the GPU's memory; on the web its texture ahead of the rest,
        // because a frame or more passes until it is known whether the GPU had room for it
        #[cfg(target_arch = "wasm32")]
        let mut ahead = None;
        #[cfg(target_arch = "wasm32")]
        let scene = slot.scene;
        if let Some(f) = slot.init.as_mut().and_then(|i| i.fields.get_mut().unwrap().as_mut()).filter(|f| f.clip.is_some()) {
            #[cfg(not(target_arch = "wasm32"))]
            f.clip.as_mut().unwrap().cap_mb.get_or_insert_with(|| crate::clipmap::default_cap_mb(crate::gpu_util::gpu_memory(&adapter)));
            #[cfg(target_arch = "wasm32")]
            {
                use crate::clipmap::{fallback_mb, web_cap_mb};
                let w = wait.take().filter(|w| w.scene == scene).unwrap_or_else(|| PoolWait::new(wdev, scene, f, f.clip.as_ref().unwrap().cap_mb.unwrap_or_else(|| web_cap_mb(&wdev.limits()))));
                match w.failed.get().map(|&f| fallback_mb(w.mb).filter(|_| f)) {
                    None => {
                        *wait = Some(w);
                        return;
                    }
                    Some(Some(less)) => {
                        warn!("clipmap: no memory for a brick cache of {} MB, {less} MB instead", w.mb);
                        drop(w);
                        *wait = Some(PoolWait::new(wdev, scene, f, less));
                        return;
                    }
                    Some(None) => {
                        f.clip.as_mut().unwrap().pool = Some((w.tex, w.mb));
                        ahead = Some(w.gpu);
                    }
                }
            }
        }
        let Some(init) = slot.init.take() else { return };
        #[cfg(target_arch = "wasm32")]
        let gpu = ahead.unwrap_or_else(GpuScope::new);
        #[cfg(not(target_arch = "wasm32"))]
        let gpu = GpuScope::new();
        let entered = gpu.enter();
        let t0 = Instant::now();
        let (solver, view) = passes(wdev, &queue, init, &snap.0);
        info!("GPU setup (buffers + pipeline compile): {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
        let timer = GpuTimer::new(wdev, &queue, &perf.0);
        drop(entered);
        #[cfg(target_arch = "wasm32")]
        let start = view.can_start(&snap.0);
        commands.insert_resource(Gi { scene: slot.scene, gpu, solver, view, timer, painted: None, uploads: Default::default(), frame: FrameState::default(), starting: true, waiting: true, have_image: false, capture: None, capture_tex: None, captured: vec![], raw_caps: vec![], in_flight: None });
        // no pipeline left to compile (all of them were compiled before): nothing clears the status line
        #[cfg(target_arch = "wasm32")]
        if !crate::web::compiling() {
            crate::web::status("");
        }
        #[cfg(target_arch = "wasm32")]
        crate::web::set_starting(start);
        return;
    };
    let t_prepare = Instant::now();
    let _entered = gi.gpu.enter();
    // web: the frame's own view pipelines first (a changed setting may need new ones); while any compile, no frame is lit
    #[cfg(target_arch = "wasm32")]
    {
        let gi = &mut *gi;
        gi.view.select_pipeline(wdev, &gi.solver, &snap.0);
    }
    // A scene starts with its field: once all has compiled, the GPU fills it around the camera (clipmap.rs), then places the
    // probes by it (place.rs) and traces them all, over as many frames as it takes. Until then the web shows the scene's G-buffer in even light (viewer.rs
    // encode_start); later frames that wait for a pipeline are held by the page (web/pipelines.js).
    {
        let gi = &mut *gi;
        let f = &snap.0;
        #[cfg(target_arch = "wasm32")]
        let compiling = crate::web::compiling();
        #[cfg(not(target_arch = "wasm32"))]
        let compiling = false;
        #[cfg(target_arch = "wasm32")]
        let was = gi.starting;
        gi.starting &= compiling || !gi.solver.can_light() || !gi.solver.lit() && !f.freeze;
        // (the probes' first update takes the frames' usual course, but for the view)
        gi.waiting = compiling || gi.starting && !gi.solver.can_light();
        #[cfg(target_arch = "wasm32")]
        {
            crate::web::set_starting(gi.starting && gi.view.can_start(f));
            if was && !compiling {
                crate::web::set_status(&if gi.starting { format!("lighting the scene ({:.0}%)...", 100.0 * gi.solver.progress()) } else { String::new() });
            }
        }
        if gi.waiting {
            gi.have_image = false;
            if gi.starting {
                // (the page skips the dispatches of a pipeline that hasn't compiled)
                if !compiling {
                    gi.solver.fields.set_cap_mb(f.clip_mb);
                    gi.solver.fields.prepare(wdev, &queue, &f.scene_time(), f.eye);
                    if gi.solver.fields.settled() {
                        gi.uploads.write_buffer(&gi.solver.frame, 0, bytemuck::bytes_of(&frame_uniform(&gi.solver, f)));
                        gi.solver.follow_rings(ring_view(f), &mut gi.uploads);
                    }
                }
                #[cfg(target_arch = "wasm32")]
                if let Some((h, img)) = f.image.as_ref().filter(|_| gi.view.can_start(f)).and_then(|h| Some((h, images.get(h)?))) {
                    gi.view.set_target(wdev, &gi.solver, h.id(), &img.texture_view, f);
                    gi.view.prepare_raster(&mut gi.uploads, f, Vec2::ZERO);
                    gi.uploads.write_buffer(&gi.solver.frame, 0, bytemuck::bytes_of(&frame_uniform(&gi.solver, f)));
                    gi.have_image = true;
                }
            }
            return;
        }
    }
    // raw captures are queued by the main world and taken here exactly once
    let f = snap.0.clone();
    snap.0.capture_now.clear();

    // Output image (recreated by the main world on resize).
    gi.have_image = false;
    if let Some(h) = &f.image {
        if let Some(img) = images.get(h) {
            let gi = &mut *gi;
            if !gi.starting {
                gi.view.set_target(wdev, &gi.solver, h.id(), &img.texture_view, &f);
                gi.have_image = true;
            }
            #[cfg(target_arch = "wasm32")]
            if gi.starting && gi.view.can_start(&f) {
                gi.view.set_target(wdev, &gi.solver, h.id(), &img.texture_view, &f);
                gi.view.prepare_raster(&mut gi.uploads, &f, Vec2::ZERO);
                gi.have_image = true;
            }
            gi.capture_tex = Some((*img.texture).clone());
        }
    }
    if gi.have_image && !gi.starting {
        let gi = &mut *gi;
        gi.view.select_pipeline(wdev, &gi.solver, &f);
        gi.view.prepare(wdev, &queue, &mut gi.uploads, &f, &perf.0);
        gi.timer.cpu("view uniforms", t_prepare.elapsed().as_secs_f64() * 1e3);
    }

    let gi = &mut *gi;
    let st = f.scene_time();
    gi.solver.place_lights(&mut gi.uploads, &st);
    {
        // the clipmap's windows follow the camera, mesh-mover poses (before the solver: its schedule reads which movers moved)
        let t0 = Instant::now();
        gi.solver.fields.set_cap_mb(f.clip_mb);
        gi.solver.fields.prepare(wdev, &queue, &st, f.eye);
        gi.timer.cpu("clipmap", t0.elapsed().as_secs_f64() * 1e3);
        if crate::perf::CPU_FRAMES.lock().unwrap().is_some() {
            for (p, ms) in crate::clipmap::PHASES.iter().zip(gi.solver.fields.parts) {
                gi.timer.cpu(&format!("clipmap {p}"), ms);
            }
        }
    }
    if !f.freeze {
        gi.solver.follow_rings(ring_view(&f), &mut gi.uploads);
    }
    // the movers' probes, before the solver, whose texel budget they take their share of
    if !f.freeze {
        gi.solver.movers.prepare(&mut gi.uploads, &st, f.movers, f.bounce, f.temporal, f.mover_contact);
    }
    let lod = f.lod.then_some((f.lod_r, gi.solver.grid.2));
    if gi.solver.lit() || f.freeze {
        gi.solver.movers.schedule(&mut gi.uploads, f.eye, lod, crate::solver::MOVER_TEXELS);
    } else {
        gi.solver.movers.wait();
    }
    if !f.freeze {
        let t0 = Instant::now();
        gi.solver.prepare(wdev, &mut gi.uploads, f.bounce, f.light_on, &lod_params(&f, f.lod));
        for (label, ms) in std::mem::take(&mut gi.solver.cpu_ms) {
            gi.timer.cpu(label, ms);
        }
        gi.timer.cpu("probes", t0.elapsed().as_secs_f64() * 1e3);
    }
    if gi.painted != f.paint {
        if let Some((id, ..)) = gi.painted {
            gi.solver.paint(&mut gi.uploads, id, None);
            gi.view.paint(&mut gi.uploads, id, None);
        }
        if let Some((id, c, e)) = f.paint {
            gi.solver.paint(&mut gi.uploads, id, Some((c, e)));
            gi.view.paint(&mut gi.uploads, id, Some(c));
        }
        gi.painted = f.paint;
    }
    let mut u = frame_uniform(&gi.solver, &f);
    gi.solver.vis_stamps(&mut gi.uploads, &mut u, &f.scene.lights);
    gi.uploads.write_buffer(&gi.solver.frame, 0, bytemuck::bytes_of(&u));
    gi.frame = f;
    gi.timer.cpu("prepare", t_prepare.elapsed().as_secs_f64() * 1e3);
}

fn ring_view(f: &FrameState) -> crate::rings::View {
    crate::rings::View { eye: f.eye, fw: f.fw, rt: f.rt, up: f.up, tan_h: f.tan_h, aspect: f.res.x as f32 / f.res.y.max(1) as f32 }
}

fn lod_params(f: &FrameState, on: bool) -> crate::solver::LodParams {
    crate::solver::LodParams {
        on,
        cam: f.eye.to_array(),
        r: f.lod_r,
        marks: f.lod_vis,
        hit_c0: f.lod_hit_c0,
        work: f.gi_work,
    }
}

/// The frame uniform but for the lights' change stamps (Solver::vis_stamps).
fn frame_uniform(solver: &Solver, f: &FrameState) -> FrameUniform {
    let (dims, gmin, s0) = solver.grid;
    let l = &f.scene.lights;
    let mut u = FrameUniform {
        sun_dir: l.sun_dir.extend(0.0).to_array(),
        sun_col: l.sun_col.extend(0.0).to_array(),
        light_pos_r: [[0.0; 4]; 8],
        light_col: [[0.0; 4]; 8],
        params: f.scene.params.map(|v| v.to_array()),
        eye: f.eye.extend(0.0).to_array(),
        rt: f.rt.extend(0.0).to_array(),
        up: f.up.extend(0.0).to_array(),
        fw: f.fw.extend(0.0).to_array(),
        grid_min: [gmin[0], gmin[1], gmin[2], s0],
        grid: [dims[0], dims[1], dims[2], 0],
        res: f.res.as_vec2().to_array(),
        tan_h: f.tan_h,
        expo: f.expo,
        num_lights: l.spheres.len().min(MAX_LIGHTS) as u32,
        light_on: f.light_on as u32,
        bounce: f.bounce as u32,
        gi: f.gi as u32,
        direct: if f.direct { 1 | f.skip << 1 } else { 0 },
        time: f.time_ms as f32,
        overlay_size: f.overlay_size,
        debug: f.debug,
        overlay_col: f.overlay_col.extend(1.0).to_array(),
        temporal: f.temporal.clamp(0.0, 0.98),
        view: [solver.bias, solver.t_max, (f.refl > 0) as u32 as f32],
        lod: solver.lod_u[0],
        lod2: solver.lod_u[1],
        rects: [[0.0; 4]; 4 * MAX_RECTS],
        num_rects: [l.rects.len().min(MAX_RECTS) as u32, 0, 0, 0],
        sun_ext: [(0.5 * l.sun_angle).tan(), 0.0, 0.0, 0.0],
        static_lights: [solver.static_lights, 0, 0, f.now.to_bits()],
    };
    for (i, s) in l.spheres.iter().take(MAX_LIGHTS).enumerate() {
        u.light_pos_r[i] = s.pos.extend(s.r).to_array();
        u.light_col[i] = s.col.extend(0.0).to_array();
    }
    for (i, r) in l.rects.iter().take(MAX_RECTS).enumerate() {
        u.rects[4 * i] = r.corner.extend(0.0).to_array();
        u.rects[4 * i + 1] = r.e1.extend(0.0).to_array();
        u.rects[4 * i + 2] = r.e2.extend(0.0).to_array();
        u.rects[4 * i + 3] = r.col.extend(0.0).to_array();
    }
    u
}

fn run_gi(mut ctx: RenderContext, gi: Option<ResMut<Gi>>, queue: Res<RenderQueue>) {
    let Some(mut gi) = gi else { return };
    let device = ctx.render_device().clone();
    if gi.waiting {
        let gi = &mut *gi;
        if gi.starting {
            let _entered = gi.gpu.enter();
            let enc = ctx.command_encoder();
            gi.timer.frame_begin(enc, false);
            gi.uploads.flush(device.wgpu_device(), &queue, enc);
            gi.solver.fields.encode(device.wgpu_device(), &queue, enc, &mut gi.timer);
            gi.solver.encode_place(device.wgpu_device(), &queue, enc, &mut gi.timer);
            #[cfg(target_arch = "wasm32")]
            if gi.have_image {
                gi.view.encode_start(enc, &mut gi.timer, &gi.solver);
            }
        }
        return;
    }
    // the frame that made the solver prepared nothing for it: its uniforms are still zero
    if !gi.solver.prepared() {
        return;
    }
    let gi = &mut *gi;
    let _entered = gi.gpu.enter();
    let t0 = Instant::now();
    let enc = ctx.command_encoder();
    gi.timer.frame_begin(enc, gi.frame.timed);
    gi.uploads.flush(device.wgpu_device(), &queue, enc);
    gi.solver.fields.encode(device.wgpu_device(), &queue, enc, &mut gi.timer);
    if !gi.frame.freeze {
        gi.solver.encode_place(device.wgpu_device(), &queue, enc, &mut gi.timer);
    }
    gi.solver.encode_lights(enc, &mut gi.timer);
    if !gi.frame.freeze {
        gi.solver.encode(device.wgpu_device(), &queue, enc, &mut gi.timer);
        gi.solver.cut(device.wgpu_device(), &queue, enc);
    }
    #[cfg(target_arch = "wasm32")]
    if gi.have_image && gi.starting {
        gi.view.encode_start(enc, &mut gi.timer, &gi.solver);
    }
    if gi.have_image && !gi.starting {
        gi.view.encode(enc, &mut gi.timer, &gi.solver, &gi.frame);
        for path in std::mem::take(&mut gi.frame.capture_now) {
            let Some(tex) = gi.capture_tex.clone() else { break };
            let res = gi.frame.res;
            let row = (res.x * 8).div_ceil(256) * 256;
            let buf = ctx.render_device().wgpu_device().create_buffer(&wgpu::BufferDescriptor {
                label: Some("raw capture"),
                size: row as u64 * res.y as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            ctx.command_encoder().copy_texture_to_buffer(
                tex.as_image_copy(),
                wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None } },
                wgpu::Extent3d { width: res.x, height: res.y, depth_or_array_layers: 1 },
            );
            gi.raw_caps.push((path, buf, res, row, Default::default()));
        }
        // offscreen capture (scripted runs whose window isn't composited)
        if let (Some(path), Some(tex), None) = (gi.frame.capture.clone(), gi.capture_tex.as_ref(), gi.capture.as_ref()) {
            if !gi.captured.contains(&path) {
                let res = gi.frame.res;
                let row = (res.x * 8).div_ceil(256) * 256;
                let buf = ctx.render_device().wgpu_device().create_buffer(&wgpu::BufferDescriptor {
                    label: Some("capture"),
                    size: row as u64 * res.y as u64,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let enc = ctx.command_encoder();
                enc.copy_texture_to_buffer(
                    tex.as_image_copy(),
                    wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None } },
                    wgpu::Extent3d { width: res.x, height: res.y, depth_or_array_layers: 1 },
                );
                gi.captured.push(path.clone());
                gi.capture = Some((path, buf, res, row, Default::default()));
            }
        }
    }
    gi.timer.cpu("encode", t0.elapsed().as_secs_f64() * 1e3);
}

/// Close the frame's timing after Bevy's own passes, the last before the submission.
fn end_gi(mut ctx: RenderContext, gi: Option<ResMut<Gi>>, perf: Res<SharedPerfRes>, mut clock: ResMut<RenderClock>) {
    if let Some(mut gi) = gi {
        let bench = gi.frame.bench;
        gi.timer.frame_end(ctx.command_encoder(), bench, &perf.0);
    }
    clock.lap();
}

/// render-world frames completed (scripted runs' watchdog, main.rs)
pub static RENDER_FRAMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// The scene (SceneSlot generation) last drawn with all of the renderer's passes: not the start view (viewer.rs encode_start).
pub static LIT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

fn readback_timings(gi: Option<ResMut<Gi>>, mut clock: ResMut<RenderClock>, perf: Res<SharedPerfRes>, device: Res<RenderDevice>, queue: Res<RenderQueue>, shared: Res<SharedFrame>) {
    RENDER_FRAMES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let Some(mut gi) = gi else {
        // the scene went: its next one is built on the CPU, without the GPU
        #[cfg(not(target_arch = "wasm32"))]
        slot_frame_end(device.wgpu_device(), true);
        return;
    };
    let present = clock.lap();
    if gi.have_image {
        #[cfg(target_arch = "wasm32")]
        let starting = gi.starting;
        #[cfg(not(target_arch = "wasm32"))]
        let starting = false;
        if starting {
            crate::perf::first_picture();
        } else {
            crate::perf::first_frame();
            LIT.store(gi.scene, std::sync::atomic::Ordering::Relaxed);
        }
    }
    gi.timer.after_submit(&perf.0);
    if let Some(r) = &mut gi.view.reference {
        r.after_submit(&perf.0);
    }
    #[cfg(not(target_arch = "wasm32"))]
    gi.solver.bake_light(device.wgpu_device(), &queue);
    save_raw_captures(&mut gi);
    if let Some(done) = save_capture(&mut gi) {
        let mut f = shared.0.lock().unwrap();
        if f.capture.as_deref() == Some(done.as_str()) {
            f.capture = None; // tells the main world the file is written
        }
    }
    // Benchmarks and timing runs keep one frame in flight: once this frame is submitted, wait for the previous one. The
    // GPU runs this frame while the CPU updates, extracts, prepares and encodes the next, so the frame interval is the
    // slower of the two rather than their sum; every frame is still timed, and none queue up behind slow ones.
    // BENCH_PIPELINED=1: no wait (as in interactive use; some frames may go untimed).
    // Other headless runs wait for each frame: with no presentation to throttle them, frames would queue far ahead of
    // the GPU, and scripted shots see the same readback timing on every run.
    let paced = gi.frame.bench != 0 || TIMING.load(std::sync::atomic::Ordering::Relaxed);
    let poll = if paced && !*BENCH_PIPELINED {
        let end = queue.submit(std::iter::empty::<wgpu::CommandBuffer>());
        match gi.in_flight.replace(end) {
            Some(prev) => wgpu::PollType::Wait { submission_index: Some(prev), timeout: None },
            None => wgpu::PollType::Poll,
        }
    } else if HEADLESS.load(std::sync::atomic::Ordering::Relaxed) {
        wgpu::PollType::wait_indefinitely()
    } else {
        wgpu::PollType::Poll
    };
    let t0 = Instant::now();
    let _ = device.wgpu_device().poll(poll);
    let wait = t0.elapsed().as_secs_f64() * 1e3;
    let render = clock.start.elapsed().as_secs_f64() * 1e3 - clock.waits - wait;
    for (label, ms) in [("sync", clock.sync), ("acquire", clock.acquire), ("submit", clock.submit), ("present", present), ("gpu wait", wait), ("render", render)] {
        gi.timer.cpu(label, ms);
    }
    #[cfg(not(target_arch = "wasm32"))]
    slot_frame_end(device.wgpu_device(), false);
}

/// GPU slots (main.rs gpu_queue, gpuq.rs): a scripted run takes a slot once its scene is on the GPU (Gi exists:
/// buffers made, pipelines compiled) before the frame's GPU work is encoded, and releases it after a frame, with the
/// GPU idle, when the next one might not fit (`SLOT_TARGET`, `SLOT_MARGIN`), or when the scene goes. Its frames' GPU work is then
/// always inside a slot, and a long run is a series of slots; the frames don't depend on where the slots end (the
/// app's clock leaves out the waits: main.rs queue_clock).
#[cfg(not(target_arch = "wasm32"))]
pub static GPU_QUEUED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// waiting in line for a slot (the watchdog doesn't count it as a stall)
#[cfg(not(target_arch = "wasm32"))]
pub static GPU_WAITING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// total time spent waiting for slots
#[cfg(not(target_arch = "wasm32"))]
pub static GPU_WAITED_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// a slot is released by this long into it, or this long before its end if that comes first, less two of the
/// slot's longest frames
#[cfg(not(target_arch = "wasm32"))]
const SLOT_TARGET: std::time::Duration = std::time::Duration::from_secs(10);
#[cfg(not(target_arch = "wasm32"))]
const SLOT_MARGIN: std::time::Duration = std::time::Duration::from_secs(3);

#[cfg(not(target_arch = "wasm32"))]
struct HeldSlot {
    slot: crate::gpuq::Slot,
    /// end of the previous frame (or the grant)
    mark: std::time::Instant,
    longest: std::time::Duration,
    frames: u32,
}

#[cfg(not(target_arch = "wasm32"))]
static SLOT: std::sync::Mutex<Option<HeldSlot>> = std::sync::Mutex::new(None);
#[cfg(not(target_arch = "wasm32"))]
static SLOT_LABEL: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// Queue this run's GPU work (main.rs gpu_queue).
#[cfg(not(target_arch = "wasm32"))]
pub fn queue_gpu(label: String) {
    let _ = SLOT_LABEL.set(label);
    GPU_QUEUED.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Wait for a slot unless one is held (or the run isn't queued). Without the queue the run can't go on.
#[cfg(not(target_arch = "wasm32"))]
fn take_slot() {
    use std::sync::atomic::Ordering;
    let mut held = SLOT.lock().unwrap();
    if !GPU_QUEUED.load(Ordering::Relaxed) || held.is_some() {
        return;
    }
    GPU_WAITING.store(true, Ordering::Relaxed);
    // first the pipelines still compiling: that is CPU work, and on a loaded machine longer than a whole slot
    crate::shaders::wait_all();
    let t = std::time::Instant::now();
    let slot = crate::gpuq::acquire(SLOT_LABEL.get().map_or("surface-rc", |l| l.as_str()));
    GPU_WAITED_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    GPU_WAITING.store(false, Ordering::Relaxed);
    match slot {
        Ok(slot) => *held = Some(HeldSlot { slot, mark: std::time::Instant::now(), longest: Default::default(), frames: 0 }),
        Err(e) => {
            eprintln!("gpu queue: {e}");
            std::process::exit(4);
        }
    }
}

/// After a frame's GPU work was submitted: release the slot (once the GPU is idle) if the next frame might not fit
/// in it, or `now`.
#[cfg(not(target_arch = "wasm32"))]
fn slot_frame_end(device: &wgpu::Device, now: bool) {
    let mut held = SLOT.lock().unwrap();
    let Some(h) = held.as_mut() else { return };
    let t = std::time::Instant::now();
    h.longest = h.longest.max(t - h.mark);
    h.mark = t;
    h.frames += 1;
    if now || h.slot.elapsed() + 2 * h.longest >= SLOT_TARGET.min(h.slot.length().saturating_sub(SLOT_MARGIN)) {
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let h = held.take().unwrap();
        let (frames, longest) = (h.frames, h.longest);
        match h.slot.release() {
            Ok(d) => println!("gpu slot: {:.2} s, {frames} frames (longest {:.0} ms)", d.as_secs_f64(), longest.as_secs_f64() * 1e3),
            Err(e) => eprintln!("gpu queue: {e}"),
        }
    }
}

/// End of the run: release a slot still held (main.rs run). Not if the render thread is waiting for one: the process
/// ends, and with it its place in line.
#[cfg(not(target_arch = "wasm32"))]
pub fn release_gpu_slot() {
    if let Ok(mut held) = SLOT.try_lock() {
        if let Some(h) = held.take() {
            let _ = h.slot.release();
        }
    }
}

/// Take a slot before the frame's GPU work once the scene is on the GPU (GPU slots above).
fn gpu_slot(gi: Option<Res<Gi>>) {
    #[cfg(not(target_arch = "wasm32"))]
    if gi.is_some() {
        take_slot();
    }
    #[cfg(target_arch = "wasm32")]
    let _ = gi;
}

/// Raw dumps: map after submit, then write header (width, height: u32 LE) + unpadded Rgba16Float rows.
fn save_raw_captures(gi: &mut Gi) {
    use std::sync::atomic::Ordering;
    gi.raw_caps.retain(|(path, buf, res, row, st)| match st.load(Ordering::Acquire) {
        0 => {
            st.store(1, Ordering::Release);
            let s2 = st.clone();
            buf.slice(..).map_async(wgpu::MapMode::Read, move |r| s2.store(if r.is_ok() { 2 } else { 3 }, Ordering::Release));
            true
        }
        2 => {
            let mut out = Vec::with_capacity(8 + (res.x * res.y * 8) as usize);
            out.extend_from_slice(&res.x.to_le_bytes());
            out.extend_from_slice(&res.y.to_le_bytes());
            {
                let data = buf.slice(..).get_mapped_range().expect("raw capture mapped");
                for y in 0..res.y {
                    out.extend_from_slice(&data[(y * row) as usize..(y * row + res.x * 8) as usize]);
                }
            }
            buf.unmap();
            if let Err(e) = std::fs::write(path, out) {
                println!("raw capture {path}: {e}");
            }
            false
        }
        3 => {
            println!("raw capture {path}: map failed");
            false
        }
        _ => true,
    });
}

/// Map the capture buffer after submit; once mapped, write the PNG (linear Rgba16Float -> sRGB 8-bit).
fn save_capture(gi: &mut Gi) -> Option<String> {
    use std::sync::atomic::Ordering;
    let Some((path, buf, res, row, st)) = &gi.capture else { return None };
    match st.load(Ordering::Acquire) {
        0 => {
            st.store(1, Ordering::Release);
            let s2 = st.clone();
            buf.slice(..).map_async(wgpu::MapMode::Read, move |r| s2.store(if r.is_ok() { 2 } else { 3 }, Ordering::Release));
        }
        2 => {
            if path.ends_with(".stats") {
                // raw output means (vskip count: shadow steps, dynamic evals, id lookups, marches per pixel)
                let mut sum = [0f64; 4];
                {
                    let data = buf.slice(..).get_mapped_range().expect("capture mapped");
                    for y in 0..res.y {
                        let line: &[half::f16] = bytemuck::cast_slice(&data[(y * row) as usize..(y * row + res.x * 8) as usize]);
                        for (i, v) in line.iter().enumerate() {
                            sum[i % 4] += v.to_f32() as f64;
                        }
                    }
                }
                buf.unmap();
                let n = (res.x * res.y) as f64;
                println!("COUNT per pixel ({}x{}): shadow steps {:.1}  dynamic evals {:.1}  id lookups {:.1}  shadow marches {:.2}",
                    res.x, res.y, sum[0] / n, sum[1] / n, sum[2] / n, sum[3] / n);
                let p = path.clone();
                gi.capture = None;
                return Some(p);
            }
            let mut img = image::RgbaImage::new(res.x, res.y);
            {
                let data = buf.slice(..).get_mapped_range().expect("capture mapped");
                let enc = |c: f32| {
                    let c = c.clamp(0.0, 1.0);
                    let s = if c <= 0.0031308 { 12.92 * c } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
                    (s * 255.0 + 0.5) as u8
                };
                for y in 0..res.y {
                    let line: &[half::f16] = bytemuck::cast_slice(&data[(y * row) as usize..(y * row + res.x * 8) as usize]);
                    for x in 0..res.x {
                        let p = &line[(x * 4) as usize..(x * 4 + 4) as usize];
                        img.put_pixel(x, y, image::Rgba([enc(p[0].to_f32()), enc(p[1].to_f32()), enc(p[2].to_f32()), 255]));
                    }
                }
            }
            buf.unmap();
            match img.save(path) {
                Ok(()) => println!("saved {path} (offscreen capture, no HUD)"),
                Err(e) => println!("capture {path}: {e}"),
            }
            let p = path.clone();
            gi.capture = None;
            return Some(p);
        }
        3 => {
            let p = path.clone();
            gi.capture = None;
            return Some(p);
        }
        _ => {}
    }
    None
}

static BENCH_PIPELINED: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("BENCH_PIPELINED").is_some_and(|v| v != "0"));
