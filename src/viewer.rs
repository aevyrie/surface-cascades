//! Viewer: orbit camera, final shading, probe overlay, HUD with GPU timings.
//!
//! Render world: `ViewPasses` (compute passes writing an Rgba16Float storage image).
//! Main world: `ViewerPlugin` (camera/input, output image shown as a full-window UI node, HUD text).

use crate::gpu_util::*;
use crate::raster::{GBuffer, RasterData, RasterPass, RasterU};
use crate::perf::SharedPerf;
use crate::scenes::{CameraConfig, Scene, SceneTime};
use crate::solver::{CascadeInfo, Solver};
use crate::state::{FrameState, SharedFrame};
use crate::words::{Moves, WordMoves};
use bevy::asset::RenderAssetUsages;
use bevy::diagnostic::{DiagnosticsStore, FrameTimeDiagnosticsPlugin};
use bevy::input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll, MouseScrollUnit};
use bevy::prelude::*;
use bevy::window::{CursorGrabMode, CursorOptions};
use bevy::render::view::screenshot::{save_to_disk, Screenshot, ScreenshotCaptured};
use bevy::render::render_resource::{TextureFormat, TextureUsages};
use bytemuck::{Pod, Zeroable};

/// bevy_pbr's area-light LUTs (`src/ltc/ltc.ktx2`, the selfshadow/ltc_code GGX fit; Heitz et al. 2016), as bevy_pbr
/// embeds them: an rgba16f 64 × 64 array of 2 layers indexed by (perceptual roughness, sqrt(1 - n·v)). Layer 0: the
/// inverse LTC matrix's 4 non-trivial elements; layer 1: magnitude and Fresnel weights. Decoded by bevy_image's KTX2
/// loader and read by view.wgsl (ltc_lut) from a storage buffer.
const LTC_KTX2: &[u8] = include_bytes!("ltc.ktx2");
fn ltc_luts() -> Vec<u8> {
    let img = Image::from_buffer(
        LTC_KTX2,
        bevy::image::ImageType::Extension("ktx2"),
        bevy::image::CompressedImageFormats::NONE,
        false,
        bevy::image::ImageSampler::linear(),
        RenderAssetUsages::RENDER_WORLD,
    )
    .expect("LTC LUTs");
    let data = img.data.expect("LTC LUT data");
    assert_eq!(data.len(), 64 * 64 * 2 * 8, "LTC LUTs: 64 x 64 x 2 rgba16f");
    data
}

const OUT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const PROBE_COLORS: [[f32; 3]; 5] = [[0.1, 0.9, 0.6], [0.6, 0.55, 1.0], [1.0, 0.45, 0.25], [1.0, 0.8, 0.2], [1.0, 1.0, 1.0]];
const PROBE_SIZES: [f32; 5] = [3.0, 4.0, 6.0, 8.0, 12.0];

// ---------------------------------------------------------------- render world

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct OvUniform {
    n: u32,
    mover: u32,
    _p: [u32; 2],
    col: [f32; 4],
}

/// overlay colour of mover probes
const MOVER_PROBE_COLOR: [f32; 3] = [1.0, 0.2, 0.85];

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ViewU {
    /// near mode, rays, level, 1 where the short pass goes first (view_quick)
    near: [u32; 4],
    /// near distance factor, the near trace's grid stride in pixels, its columns and rows (near_grid)
    near_dist: [f32; 4],
    /// xy: primary-ray sample offset in pixels (TAA); z: 1 where TAA makes the image
    jit: [f32; 4],
    /// shadow quality (SHADOW_QUALITY): x the weak-light share, y the grid stride, z the tiles' stride, w the most lights marched per point
    dl: [f32; 4],
}

struct Target {
    id: AssetId<Image>,
    res: UVec2,
    bg_view: wgpu::BindGroup,
    bg_overlay: Vec<wgpu::BindGroup>,
    bg_ov_mover: wgpu::BindGroup,
    /// the passes that leave hits to hit_shade.wgsl (view.wgsl near_main, spec_main), and those hits' shading
    bg_trace: wgpu::BindGroup,
    bg_near_hits: wgpu::BindGroup,
    bg_lobe_hits: wgpu::BindGroup,
    /// room for hits, vec4s and list entries (hit_shade.wgsl)
    hits: (u64, u64),
    lists: wgpu::Buffer,
    /// the direct pass's bindings and its lists
    bg_edge: wgpu::BindGroup,
    edges: wgpu::Buffer,
    /// the workgroups of what is listed (at CELLS and so on), and what brings them there (words.rs): from `edges` ([`edge_moves`]),
    /// from `lists` ([`list_moves`], this frame's)
    args: wgpu::Buffer,
    edge_moves: WordMoves,
    list_moves: WordMoves,
    /// raster G-buffer (mesh scenes; 1×1 otherwise)
    gbuf: GBuffer,
    /// linear radiance of the view after TAA, with the lens glare in the RC view (reference diff, dumps)
    _hdr: wgpu::Buffer,
}

/// entries (vec4) per 8x8-pixel screen tile in the view scratch (view.wgsl TILE_N): the origins' ball, 4 empty balls,
/// the light slots' proved stretches (start and end, four slots a word), the masks, one entry per slot
pub(crate) const TILE_N: u64 = 6 + 2 * crate::scenes::SLOT_WORDS as u64 + crate::scenes::N_SLOTS as u64;
/// Where a dispatch lies in the target's `args` (byte): the refined cells' samples or the pixels in their place, their marches,
/// the reflections' points, the hits of the near trace or the reflections, the points that have any.
const CELLS: u64 = 0;
const MARCHES: u64 = 12;
const LOBES: u64 = 24;
const HITS: u64 = 36;
const HIT_POINTS: u64 = 48;
/// The sizes that `edge_moves` brings there (CELLS and MARCHES), from the front of `edges` (view.wgsl): the cells' counters,
/// then their marches', which start over once the cells' sizes are out, for those cells' own; all start over for new cells.
const TO_CELLS: usize = 0;
const TO_MARCHES: usize = 1;
const NEW_CELLS: usize = 2;
fn edge_moves() -> [Moves; 3] {
    let none = [0; 4];
    let size = |from, to: u64| [[from, to as u32 / 4, 3, 0], none];
    [Moves { copy: size(1, CELLS), zero: [[4, 4, 0, 0], none, none] }, Moves { copy: size(5, MARCHES), ..Default::default() }, Moves { zero: [[0, 8, 0, 0], none, none], ..Default::default() }]
}
/// and `list_moves`, from `lists`: the near trace's hits, the reflections' points, their hits; and the lists started over,
/// for the near trace and for the reflections
const TO_NEAR_HITS: usize = 0;
const TO_LOBES: usize = 1;
const TO_LOBE_HITS: usize = 2;
const NEW_NEAR: usize = 3;
const NEW_LOBES: usize = 4;
fn list_moves(f: &FrameState) -> [Moves; 5] {
    let (_, g) = near_grid(f.res, f.near_detail);
    let lobes = lobe_points(f.res);
    let (near, lobe_hits) = (points_list(g[0] * g[1] * f.near_rays.clamp(1, 16)) as u32 / 4, points_list(2 * lobes) as u32 / 4);
    let (own, none) = (own_list(lobes) as u32 / 4, [0; 4]);
    let size = |list: u32, to: u64| [list + 1, to as u32 / 4, 1, 0];
    let hits = |points| Moves { copy: [size(0, HITS), size(points, HIT_POINTS)], ..Default::default() };
    let new = |points, own| Moves { zero: [[0, 2, 0, 0], [points, 2, 0, 0], own], ..Default::default() };
    [hits(near), Moves { copy: [[own + 2, LOBES as u32 / 4, 3, 0], none], ..Default::default() }, hits(lobe_hits), new(near, none), new(lobe_hits, [own, 5, 0, 0])]
}
const DBG0: &str = "const DBG: u32 = 0u;";
const PRIM0: &str = "const PRIMARY: u32 = 0u;";
const REFL0: &str = "const REFL_MED: bool = false;";
const REFL_HALF0: &str = "const REFL_HALF: bool = false;";
/// reflections setting (refl): its steps by level (0 off, 1 medium: the nearest merged level, 2 high: traced at quarter
/// rate, 3 full: traced at every pixel, the reference the others are judged against; key R cycles the first three)
pub const REFL_STEPS: [&str; 4] = ["off", "medium", "high", "full"];
const WG0: &str = "@compute @workgroup_size(8, 8)   // the viewer rewrites this line (VIEW_WG)";

/// Composes the view source (viewer prelude + view.wgsl), before the per-pipeline specialization.
type ViewSrc = std::sync::Arc<dyn Fn() -> String + Send + Sync>;

/// The view pipeline's reflections specialization for setting refl: 1 medium (REFL_MED), 2 high (REFL_HALF, on the
/// raster G-buffer only), 3 full; off shares full's pipeline (its lobes are not evaluated).
fn refl_key(refl: u8) -> u8 {
    if refl == 0 { 3 } else { refl }
}

/// What the path-traced reference is built from (`ViewPasses::select_reference`).
pub struct RefInit {
    pub opts: crate::reference::RefOpts,
    pub diag: f32,
    pub scene: crate::reference::RefScene,
    pub raster: Option<RasterData>,
}

pub struct ViewPasses {
    /// the picture while the others compile (encode_start)
    #[cfg(target_arch = "wasm32")]
    start_pipe: Pipe<wgpu::ComputePipeline>,
    view_layout: wgpu::BindGroupLayout,
    ov_layout: wgpu::BindGroupLayout,
    /// view pipelines specialized per (debug view, primary mode), compiled on first use, each with its direct pass
    /// (view.wgsl dl_main, run before it where DL_PASS holds); `view_src` composes the full source with the
    /// specialization lines to rewrite
    /// per (debug, primary, B, reflections: refl_key): the view pass, the direct pass's three (what needs no march, the
    /// marches, their sum), the quarter-rate reflections'
    /// passes (their list, their rays) where the source reflects at quarter rate (view.wgsl REFL_HALF), and the direct pass's filled pixels
    view_pipes: std::collections::HashMap<(u32, u32, bool, u8), (Pipe<wgpu::ComputePipeline>, [Pipe<wgpu::ComputePipeline>; 3], Option<[Pipe<wgpu::ComputePipeline>; 2]>, [Pipe<wgpu::ComputePipeline>; 2])>,
    /// near trace, the small glowing solids' light in it and its filter (view.wgsl near_main, near_emit_main, near_filter_main), and the filter that the short pass reads (near_full_main), per (primary mode, B), compiled with its first view pipeline
    near_pipe: std::collections::HashMap<(u32, bool), [Pipe<wgpu::ComputePipeline>; 4]>,
    /// screen-tile shadow clearance (view.wgsl tile_main, tile_light_main, tile_mask_main), compiled with the first view
    /// pipeline of each A/B variant
    tile_pipe: [Option<[Pipe<wgpu::ComputePipeline>; 3]>; 2],
    /// in-process A/B (env VIEW_AB='from=>to' source substitutions, several joined by '&&&', and/or VIEW_WG_B=XxY):
    /// odd frames run the B pipeline, timed as "view B", so both variants see the same clocks and GPU contention
    view_ab: Option<(Vec<(String, String)>, (u32, u32))>,
    view_b: bool,
    trace_layout: wgpu::BindGroupLayout,
    /// hit_shade.wgsl `HitU` of the near trace's and the reflections' hits
    near_hit_u: wgpu::Buffer,
    lobe_hit_u: wgpu::Buffer,
    /// shadow edges (view.wgsl dl_edge_main) per B,
    /// compiled with its first G-buffer view pipeline
    edge_pipe: [Option<Pipe<wgpu::ComputePipeline>>; 2],
    edge_layout: wgpu::BindGroupLayout,
    view_src: ViewSrc,
    view_key: (u32, u32, u8),
    /// view workgroup size (env VIEW_WG=XxY, default 8x8)
    view_wg: (u32, u32),
    ov_pipe: Pipe<wgpu::ComputePipeline>,
    ov_uniforms: Vec<wgpu::Buffer>,
    /// frames since the mover probes last updated (probe-age overlay)
    mover_age: u32,
    /// mover probe overlay (drawn with cascade 0)
    ov_mover_u: wgpu::Buffer,
    mover_n: u32,
    target: Option<Target>,
    view_u: wgpu::Buffer,
    /// whether this frame's view has the short pass (quick), as its uniform says
    view_quick: bool,
    frame_no: u32,
    raster: Option<RasterPass>,
    /// path-traced reference + reference/split/diff composite, once one of its views is shown (select_reference)
    pub reference: Option<crate::reference::Reference>,
    ref_init: RefInit,
    /// lens glare on the displayed RC image
    flare: crate::flare::Flare,
    /// temporal antialiasing of the view pass's samples
    taa: crate::taa::Taa,
    motion_blur: crate::motion_blur::MotionBlur,
    /// the glowing balls
    orb: crate::orb::OrbPass,
    /// `--vskip count`: the output holds raw shadow-march counters, which the glare pass would overwrite
    sh_count: bool,
    time_dep: bool,
}

impl ViewPasses {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        prelude: &crate::solver::Prelude,
        solver: &Solver,
        time_dep: bool,
        #[cfg_attr(not(target_arch = "wasm32"), allow(unused_mut))] mut ref_init: RefInit,
        vskip: u32,
    ) -> Self {
        let raster = ref_init.raster.as_ref().map(|d| RasterPass::new(device, queue, d));
        // of the textures' texels the reference reads only its cache key (native)
        #[cfg(target_arch = "wasm32")]
        if let Some(r) = &mut ref_init.raster {
            r.buckets = vec![];
        }
        let gtex = |b| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let view_layout = layout(
            device,
            "view group1",
            &[
                storage_tex_entry(0, OUT_FORMAT),
                uniform_entry(2),
                storage_entry(3, false),
                gtex(5),
                gtex(6),
                gtex(7),
                storage_tex_entry(8, wgpu::TextureFormat::Rgba16Float),
                storage_entry(9, true),
                storage_entry(10, false),
            ],
        );
        let trace_layout = layout(device, "view trace group1", &[uniform_entry(2), storage_entry(3, false), gtex(5), gtex(6), gtex(7), storage_entry(11, false), storage_entry(12, false)]);
        // the direct pass: the view's bindings it uses, and its lists
        let edge_layout = layout(device, "shadow edges group1", &[uniform_entry(2), storage_entry(3, false), gtex(5), gtex(6), gtex(7), storage_entry(9, true), storage_entry(10, false)]);
        let ov_layout = layout(
            device,
            "overlay group1",
            &[storage_tex_entry(0, OUT_FORMAT), storage_entry(1, true), storage_entry(2, true), uniform_entry(3)],
        );
        // the viewer reads the mover probes (solver passes keep the identity stub)
        let p = prelude.clone();
        let view_prelude = std::sync::Arc::new(move || {
            const VSKIP0: &str = "const VSKIP: u32 = 0u;";
            let s = p.view_text();
            assert!(s.contains(VSKIP0), "VSKIP line missing from lookup.wgsl");
            const FADE0: &str = "var<private> g_fade: bool = false;";
            assert!(s.contains(FADE0), "g_fade line missing from lookup.wgsl");
            s.replace(VSKIP0, &format!("const VSKIP: u32 = {vskip}u;")).replace(FADE0, "var<private> g_fade: bool = true;")
        });
        let vp = view_prelude.clone();
        let view_src: ViewSrc = std::sync::Arc::new(move || {
            let s = format!("{}\n{}\n{}\n{}", vp(), src("hit.wgsl"), src("camera.wgsl"), src("view.wgsl"));
            assert!(s.contains(DBG0) && s.contains(PRIM0) && s.contains(REFL0) && s.contains(REFL_HALF0), "view.wgsl specialization lines missing");
            s
        });
        #[cfg(target_arch = "wasm32")]
        let start_pipe = {
            let s = view_src.clone();
            compute_pipeline_entry(device, "start view", move || s(), "start_main", &[&solver.g0_layout, &view_layout])
        };
        // the probe overlay compiles when it is first shown
        let ov_pipe = lazy_compute_pipeline(
            device,
            "overlay",
            move || format!("{}\n{}", view_prelude(), src("overlay.wgsl")),
            "main",
            &[&solver.g0_layout, &ov_layout],
        );
        let ov_uniforms = solver
            .cascades
            .iter()
            .zip(&solver.bases)
            .enumerate()
            .map(|(e, (c, &b))| uniform_init(device, "overlay params", &OvUniform { n: c.info.n, mover: 0, _p: [b, 0], col: [e as f32, 0.0, 0.0, 0.0] }))
            .collect();
        let view_u = uniform_init(device, "view params", &ViewU::zeroed());
        let ov_mover_u = uniform_init(device, "overlay movers", &OvUniform::zeroed());
        Self { #[cfg(target_arch = "wasm32")] start_pipe, edge_pipe: [None, None], edge_layout, trace_layout, near_hit_u: uniform_init(device, "near hits", &[0u32; 8]), lobe_hit_u: uniform_init(device, "reflection hits", &[0u32; 8]), view_layout, ov_layout, view_pipes: Default::default(), near_pipe: Default::default(), tile_pipe: [None, None], view_src, view_key: (0, 0, 3), view_b: false, view_ab: {
            let wg = |v: &str| std::env::var(v).ok().and_then(|s| { let (a, b) = s.split_once('x')?; Some((a.parse::<u32>().ok()?, b.parse::<u32>().ok()?)) });
            let sub = std::env::var("VIEW_AB").ok().map(|s| s.split("&&&").map(|p| { let (a, b) = p.split_once("=>").expect("VIEW_AB='from=>to'"); (a.to_string(), b.to_string()) }).collect::<Vec<_>>());
            let wb = wg("VIEW_WG_B");
            (sub.is_some() || wb.is_some() || std::env::var("VIEW_SHADOW_B").is_ok()).then(|| (sub.unwrap_or_default(), wb.or(wg("VIEW_WG")).unwrap_or((8, 8))))
        }, view_wg: std::env::var("VIEW_WG").ok().and_then(|s| { let (a, b) = s.split_once('x')?; Some((a.parse().ok()?, b.parse().ok()?)) }).unwrap_or((8, 8)), ov_pipe, ov_uniforms, mover_age: 0, ov_mover_u, mover_n: solver.movers.m, target: None, view_u, view_quick: false, frame_no: 0, raster, reference: None, ref_init, time_dep, flare: crate::flare::Flare::new(device), taa: crate::taa::Taa::new(device), motion_blur: crate::motion_blur::MotionBlur::new(device), orb: crate::orb::OrbPass::new(device), sh_count: vskip & 256 != 0 }
    }

    /// Build the reference (its BVH over every triangle, its buffers) if this frame is the first to show one of its views.
    pub fn select_reference(&mut self, device: &wgpu::Device, solver: &Solver, f: &FrameState) {
        if self.reference.is_none() && crate::reference::shown(f) {
            let i = &mut self.ref_init;
            let raster = i.raster.take();
            self.reference = Some(crate::reference::Reference::new(device, &solver.g0_layout, i.diag, i.opts, &i.scene, raster.as_ref().zip(self.raster.as_ref().map(|r| &r.base_tex))));
        }
    }

    /// This frame's shadow quality (stride, weak share, most lights marched per point): the setting's, its stride widened (to 8 at most) until the grid
    /// has at most the setting's number of points, so the march costs the same at any resolution. In the B frames of an
    /// in-process A/B, the one env VIEW_SHADOW_B names
    fn shadow_q(&self, f: &FrameState) -> (u32, f32, u32) {
        let b = self.view_b.then(|| std::env::var("VIEW_SHADOW_B").ok()).flatten();
        let (s0, weak, max, lights) = b.and_then(|v| shadow_quality(&v)).unwrap_or(f.shadow_q);
        let fits = |s: u32| f.res.x.div_ceil(s) as u64 * f.res.y.div_ceil(s) as u64 <= max as u64;
        ((s0..8).find(|&s| fits(s)).unwrap_or(8), weak, lights)
    }
    /// The screen tiles' stride (view.wgsl tile_at): where the direct pass runs only its marched pixels read the tiles,
    /// so a tile holds 8x8 of them; elsewhere the view pass marches every pixel.
    fn tile_stride(&self, f: &FrameState) -> u32 {
        if f.primary == 2 && !self.sh_count && (f.debug == 0 || f.debug == 4) { self.shadow_q(f).0.max(1) } else { 1 }
    }

    /// Per-frame view uniform (near trace + reprojection camera + primary mode); call after `set_target`.
    /// Compile (once) and select the view pipeline for this frame's debug view and primary mode.
    pub fn select_pipeline(&mut self, device: &wgpu::Device, solver: &Solver, f: &FrameState) {
        self.view_key = (f.debug, f.primary, refl_key(f.refl));
        if f.taa && f.motion_blur {
            self.motion_blur.ready();
        }
        // (compiled with the rest: a shot shouldn't wait for it)
        self.orb.ready();
        self.view_b = self.view_ab.is_some() && self.frame_no % 2 == 1;
        for b in [false, true] {
            if b && self.view_ab.is_none() {
                continue;
            }
            let key = (f.debug, f.primary, b, refl_key(f.refl));
            if self.view_pipes.contains_key(&key) {
                continue;
            }
            let t0 = bevy::platform::time::Instant::now();
            let wg = if b { self.view_ab.as_ref().unwrap().1 } else { self.view_wg };
            let (base, ab) = (self.view_src.clone(), self.view_ab.clone().filter(|_| b));
            let source = std::sync::Arc::new(move || {
                let mut s = base().replace(WG0, &format!("@compute @workgroup_size({}, {})", wg.0, wg.1));
                for (from, to) in ab.iter().flat_map(|ab| &ab.0).filter(|(from, _)| !from.is_empty()) {
                    assert!(s.contains(from.as_str()), "VIEW_AB: '{from}' not found in the view source");
                    s = s.replace(from.as_str(), to);
                }
                s.replace(DBG0, &format!("const DBG: u32 = {}u;", key.0))
                    .replace(PRIM0, &format!("const PRIMARY: u32 = {}u;", key.1))
                    .replace(REFL0, &format!("const REFL_MED: bool = {};", key.3 == 1))
                    .replace(REFL_HALF0, &format!("const REFL_HALF: bool = {};", key.3 == 2 && key.1 == 2))
            });
            let s = source.clone();
            let half = source().contains("const REFL_HALF: bool = true;");
            let pipe = compute_pipeline(device, "view", move || if half { s().replace(SPEC_TRACE0, "const SPEC_TRACE: bool = false;") } else { s() }, &[&solver.g0_layout, &self.view_layout]);
            let dl = [("direct light", "dl_main"), ("shadow marches", "dl_ray_main"), ("direct light sum", "dl_sum_main")].map(|(label, entry)| {
                let s = source.clone();
                compute_pipeline_entry(device, label, move || s(), entry, &[&solver.g0_layout, &self.edge_layout])
            });
            let s = source.clone();
            let s2 = source.clone();
            let sp = half.then(|| {
                let layouts = [&solver.g0_layout, &self.trace_layout];
                [compute_pipeline_entry(device, "reflections list", move || s2(), "spec_list_main", &layouts), compute_pipeline_entry(device, "reflections", move || s(), "spec_main", &layouts)]
            });
            let s = source.clone();
            let fill = compute_pipeline_entry(device, "direct light fill", move || s(), "dl_fill_main", &[&solver.g0_layout, &self.edge_layout]);
            let s = source.clone();
            let quick = compute_pipeline_entry(device, "view from grids", move || s(), "quick_main", &[&solver.g0_layout, &self.view_layout]);
            if self.tile_pipe[b as usize].is_none() {
                let (s, s2, s3) = (source.clone(), source.clone(), source.clone());
                self.tile_pipe[b as usize] = Some([
                    compute_pipeline_entry(device, "tile bounds", move || s(), "tile_main", &[&solver.g0_layout, &self.view_layout]),
                    compute_pipeline_entry(device, "tile lights", move || s2(), "tile_light_main", &[&solver.g0_layout, &self.view_layout]),
                    compute_pipeline_entry(device, "tile masks", move || s3(), "tile_mask_main", &[&solver.g0_layout, &self.view_layout]),
                ]);
            }
            if key.1 == 2 && self.edge_pipe[b as usize].is_none() {
                let s = source.clone();
                self.edge_pipe[b as usize] = Some(compute_pipeline_entry(device, "shadow edges", move || s(), "dl_edge_main", &[&solver.g0_layout, &self.edge_layout]));
            }
            let layouts = [&solver.g0_layout, &self.trace_layout];
            self.near_pipe.entry((key.1, b)).or_insert_with(|| {
                let (s, s2, s3) = (source.clone(), source.clone(), source.clone());
                [
                    compute_pipeline_entry(device, "near trace", move || source(), "near_main", &layouts),
                    compute_pipeline_entry(device, "near trace glow", move || s2(), "near_emit_main", &layouts),
                    compute_pipeline_entry(device, "near filter", move || s(), "near_filter_main", &layouts),
                    compute_pipeline_entry(device, "near filter full", move || s3(), "near_full_main", &layouts),
                ]
            });
            info!("view pipeline (debug {}, primary {}{}{}) compiled in {:.0} ms", key.0, key.1, ["", ", reflections medium", ", reflections quarter rate", ""][key.3 as usize], if b { ", B" } else { "" }, t0.elapsed().as_secs_f64() * 1e3);
            self.view_pipes.insert(key, (pipe, dl, sp, [fill, quick]));
        }
    }

    /// Whether the view goes over all pixels in a short pass first, which leaves to the full one those that need probes or
    /// rays of their own (view.wgsl quick_main): where it has the near trace's points and the quads' reflections to go by,
    /// and once it and the filter that gives it all of their light (near_full_main) have compiled, which no picture waits for
    fn quick(&self, f: &FrameState) -> bool {
        let wg = if self.view_b { self.view_ab.as_ref().unwrap().1 } else { self.view_wg };
        let ready = || { let (debug, primary, refl) = self.view_key; self.view_pipes.get(&(debug, primary, self.view_b, refl)).is_some_and(|p| p.3[1].get().is_some()) && self.near_pipe.get(&(primary, self.view_b)).is_some_and(|p| p[3].get().is_some()) };
        self.direct_pass(f) && f.near == 1 && f.gi && refl_key(f.refl) == 2 && wg == (8, 8) && ready()
    }
    /// Whether the direct light has passes of its own (view.wgsl DL_PASS)
    fn direct_pass(&self, f: &FrameState) -> bool {
        f.primary == 2 && !self.sh_count && (f.debug == 0 || f.debug == 4) && f.skip & 1 == 0
    }

    pub fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, uploads: &mut crate::gpu_util::Uploads, f: &FrameState, perf: &crate::perf::SharedPerf) {
        if let Some(r) = &mut self.reference {
            r.prepare(queue, f, self.time_dep, perf);
        }
        // TAA resolves the shaded view (debug views and the --vskip count statistics show the raw samples)
        let taa = f.taa && f.debug == 0 && !self.sh_count;
        // lens glare: the RC view only (the reference views and debug views stay as they are); TAA adds it, or with
        // TAA off its own composite
        // (the view's own image stands until TAA's pipeline has compiled)
        let taa = taa && self.taa.ready();
        let glare_on = f.flare && f.flare_i > 0.0 && f.view == 0 && f.debug == 0 && !self.sh_count;
        // who reads the resolved radiance: the reference views, the probe overlay's depth test, the glare's composite
        let keep = crate::reference::shown(f) || f.probes >= 0 || !taa && glare_on;
        let glare = self.flare.prepare(uploads, glare_on, f.flare_i, f.flare_blades, f.flare_fireflies, f.expo, !taa);
        // motion blur: of the image TAA resolves, in frames where something moves (the reference views stay as they are)
        let blur = taa && f.motion_blur && f.view == 0 && self.motion_blur.ready();
        self.taa.set_blur(device, self.motion_blur.fit(device, blur));
        let moves = f.primary == 2 && (f.orbs[0].is_some() || self.raster.as_ref().is_some_and(|r| r.moves(&f.scene_time())));
        let jit = self.taa.prepare(uploads, f, self.frame_no, taa, glare, keep, blur && self.motion_blur.blurs(f, moves));
        self.motion_blur.prepare(uploads, f, blur, moves, jit);
        self.orb.prepare(uploads, f, jit);
        self.view_quick = self.quick(f);
        let u = ViewU {
            near: [f.near, f.near_rays.clamp(1, 16), f.near_lv.max(1), self.view_quick as u32],
            near_dist: { let (s, g) = near_grid(f.res, f.near_detail); [f.near_dist, s, g[0] as f32, g[1] as f32] },
            jit: [jit.x, jit.y, taa as u32 as f32, 0.0],
            dl: { let q = self.shadow_q(f); [q.1, q.0 as f32, self.tile_stride(f) as f32, q.2 as f32] },
        };
        uploads.write_buffer(&self.view_u, 0, bytemuck::bytes_of(&u));
        let c = MOVER_PROBE_COLOR;
        // probe-age overlay: mover probes update every frame while movers are on and the cascades aren't frozen
        self.mover_age = if f.freeze || !f.movers { (self.mover_age + 1).min(1023) } else { 0 };
        let heat = f.probe_age as u32;
        let ou = OvUniform { n: self.mover_n, mover: 1, _p: [self.mover_age, heat], col: [c[0], c[1], c[2], f.overlay_size + 1.0] };
        uploads.write_buffer(&self.ov_mover_u, 0, bytemuck::bytes_of(&ou));
        for u in &self.ov_uniforms {
            uploads.write_buffer(u, 12, bytemuck::bytes_of(&heat)); // OvUniform._p[1]
        }
        // the hits' shading (hit_shade.wgsl HitU, its kinds as hit.wgsl's)
        let (_, g) = near_grid(f.res, f.near_detail);
        let near = [2 + g[0] * g[1] * u.near[1], 0, 0, 0, 1, 2 * f.res.x * f.res.y, near_hits(u.near[1]), 0];
        uploads.write_buffer(&self.near_hit_u, 0, bytemuck::cast_slice(&near));
        let lobe = [2 + 2 * lobe_points(f.res), 0, 0, 0, 2, spec_at(f.res) as u32, LOBE_HITS, 0];
        uploads.write_buffer(&self.lobe_hit_u, 0, bytemuck::cast_slice(&lobe));
        if let Some(t) = &self.target {
            t.list_moves.write(uploads, &list_moves(f));
        }
        self.prepare_raster(uploads, f, jit);
        self.frame_no = self.frame_no.wrapping_add(1);
    }

    /// The G-buffer pass's uniforms, visible draws and joints; `jit`: the TAA offset in pixels.
    pub fn prepare_raster(&mut self, uploads: &mut crate::gpu_util::Uploads, f: &FrameState, jit: Vec2) {
        if let Some(r) = &mut self.raster {
            let t = f.scene_time();
            r.set_joints(uploads, &t);
            r.cull(f.eye, f.rt, f.up, f.fw, f.tan_h, f.res.x as f32 / f.res.y.max(1) as f32);
            let ru = RasterU {
                eye: f.eye.extend(f.tan_h).to_array(),
                rt: f.rt.extend(0.0).to_array(),
                up: f.up.extend(0.0).to_array(),
                fw: f.fw.extend(0.0).to_array(),
                proj: [f.tan_h, f.res.x as f32 / f.res.y.max(1) as f32, 0.01, crate::raster::COPLANAR_PX * 2.0 * f.tan_h / f.res.y.max(1) as f32],
                // the TAA offset in normalized device coordinates (y up): the image moves by minus the offset, so
                // each pixel centre samples the point its view ray (through centre + offset) meets
                jit: [-2.0 * jit.x / f.res.x.max(1) as f32, 2.0 * jit.y / f.res.y.max(1) as f32, 0.0, 0.0],
                opts: [f.textures as u32 as f32, f.res.x as f32, f.res.y as f32, 0.0],
                mv: r.mover_rows(&t),
                ..Zeroable::zeroed()
            };
            r.set_uniforms(uploads, ru, f.loops);
        }
    }

    /// Whether this frame can be drawn before the renderer's own pipelines have compiled (encode_start).
    #[cfg(target_arch = "wasm32")]
    pub fn can_start(&self, f: &FrameState) -> bool {
        self.raster.is_some() && f.primary == 2 && f.view == 0 && f.debug == 0
    }

    /// Draws material `id` in the albedo `rgb` (None: as the scene has it).
    pub fn paint(&self, uploads: &mut crate::gpu_util::Uploads, id: usize, rgb: Option<[f32; 3]>) {
        if let Some(r) = &self.raster {
            r.paint(uploads, id, rgb);
        }
    }

    /// The G-buffer and the picture made from it alone (view.wgsl start_main), while the other pipelines compile.
    #[cfg(target_arch = "wasm32")]
    pub fn encode_start(&self, enc: &mut wgpu::CommandEncoder, timer: &mut crate::perf::GpuTimer, solver: &Solver) {
        let (Some(t), Some(r), Some(pipe)) = (&self.target, &self.raster, self.start_pipe.get()) else { return };
        r.encode(enc, timer, &t.gbuf);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("start view"), timestamp_writes: None });
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, &solver.g0, &[]);
        pass.set_bind_group(1, &t.bg_view, &[]);
        pass.dispatch_workgroups(t.res.x.div_ceil(8), t.res.y.div_ceil(8), 1);
    }

    pub fn set_target(&mut self, device: &wgpu::Device, solver: &Solver, id: AssetId<Image>, view: &wgpu::TextureView, f: &FrameState) {
        let res = f.res;
        self.select_reference(device, solver, f);
        let (_, g) = near_grid(res, f.near_detail);
        let lobes = lobe_points(res) as u64;
        let (rays, pts) = (f.near_rays.clamp(1, 16), g[0] as u64 * g[1] as u64);
        let hits = ((pts * near_hits(rays) as u64).max(lobes * LOBE_HITS as u64), (pts * (rays as u64 + 1)).max(lobes * 4) + 9);
        if self.target.as_ref().is_some_and(|t| t.id == id && t.res == res && t.hits.0 >= hits.0 && t.hits.1 >= hits.1) {
            if let (Some(t), Some(r)) = (&self.target, &mut self.reference) {
                r.set_target(device, view, &t._hdr, res);
            }
            return;
        }
        let npx = res.x as u64 * res.y as u64;
        let nquad = res.x.div_ceil(2) as u64 * res.y.div_ceil(2) as u64;
        // view scratch (view.wgsl): direct irradiance and highlights (npx each), NEAR (3 per grid point:
        // near_grid, at most a quad each), tiles (TILE_N per 8x8 pixels),
        // quarter-rate reflections (2 per point: spec_at; with clear coats one more per quad: spec_base_at), the marched pixels' shadow factors
        // and irradiance (dl_fac_at: 3 per grid pixel, the grid's stride at least 2) and in the room it leaves the refined
        // samples' (dl_refined_at: 2 each, room for 2x2 in every cell from stride 4 on, and for every pixel of a small image)
        let ntile = res.x.div_ceil(8) as u64 * res.y.div_ceil(8) as u64;
        let small = npx <= DL_SMALL;
        let ngrid = res.x.div_ceil(4) as u64 * res.y.div_ceil(4) as u64;
        let nfac = (3 * nquad).max(11 * ngrid).max(if small { 3 * ngrid + 128 * ntile } else { 0 });
        let scratch = (2 * npx + (3 + solver.prelude.coats as u64) * nquad + 2 * lobes + TILE_N * ntile + nfac + 1) * 16;
        // one buffer and one binding (main.rs device_limits: the adapter's buffer sizes)
        let lim = device.limits();
        let cap = lim.max_buffer_size.min(lim.max_storage_buffer_binding_size);
        if scratch > cap {
            bevy::log::error!(
                "view: {}x{} needs a {} MB view scratch; this device's buffers hold at most {} MB",
                res.x,
                res.y,
                scratch >> 20,
                cap >> 20
            );
        }
        let hist = storage_zeroed(device, "view scratch", scratch);
        let gbuf = GBuffer::new(device, if self.raster.is_some() { res } else { UVec2::ONE });
        let hdr = storage_zeroed(device, "view hdr", npx * 16);
        // the view pass's samples, with the ball drawn over them
        let raw = half_texture_for(device, "view samples", res, wgpu::TextureUsages::RENDER_ATTACHMENT);
        // LTC LUTs for rectangle-light highlights (view.wgsl ltc_lut)
        let ltc = storage_init(device, "ltc luts", &ltc_luts());
        // the direct pass's lists: 8 words, two per refined cell (at most those of a grid of stride 2), and from stride 4 on
        // a word per march: a grid pixel or refined sample asks for at most DL_MOST, and the cells have DL_REFINE_MAX samples or
        // four for each of the grid's pixels, at most view.wgsl dl_room's (where that is more than the clamp's 520,000, the
        // first term holds them), or every pixel of a small image
        let marches = DL_MOST as u64 * if small { (64 * ntile).max(131_072) } else { (4 * ngrid).clamp(131_072, 4 * SHADOW_QUALITY[0].3 as u64) };
        let edges = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shadow edges"),
            size: (8 + (2 * nquad).max(2 * ngrid + marches)) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let bg_view = bind_group_skip(
            device,
            "view",
            &self.view_layout,
            &[
                wgpu::BindingResource::TextureView(view),
                hist.as_entire_binding(), // 1: unused (skipped)
                self.view_u.as_entire_binding(),
                hist.as_entire_binding(),
                hist.as_entire_binding(), // 4: unused (skipped)
                wgpu::BindingResource::TextureView(&gbuf.views[0]),
                wgpu::BindingResource::TextureView(&gbuf.views[1]),
                wgpu::BindingResource::TextureView(&gbuf.views[2]),
                wgpu::BindingResource::TextureView(&raw),
                ltc.as_entire_binding(),
                edges.as_entire_binding(),
            ],
            &[1, 4],
        );
        let args = storage_init_usage(device, "view dispatch args", &[[0u32; 3], [0; 3], [0; 3], [0, 4, 1], [0, 4, 1]], wgpu::BufferUsages::INDIRECT);
        let edge_moves = solver.hit.words.moves(device, &edges, &args, &edge_moves());
        let bg_edge = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadow edges"),
            layout: &self.edge_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 2, resource: self.view_u.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: hist.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&gbuf.views[0]) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&gbuf.views[1]) },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&gbuf.views[2]) },
                wgpu::BindGroupEntry { binding: 9, resource: ltc.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 10, resource: edges.as_entire_binding() },
            ],
        });
        // the near trace's hits, then the reflections'
        let hit_buf = storage_zeroed(device, "view hits", hits.0 * 16);
        let lists = storage_zeroed(device, "view hit lists", hits.1 * 4);
        let list_moves = solver.hit.words.moves(device, &lists, &args, &list_moves(f));
        let bg_trace = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("view trace"),
            layout: &self.trace_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 2, resource: self.view_u.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: hist.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&gbuf.views[0]) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&gbuf.views[1]) },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&gbuf.views[2]) },
                wgpu::BindGroupEntry { binding: 11, resource: hit_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 12, resource: lists.as_entire_binding() },
            ],
        });
        let shade = |u: &wgpu::Buffer| bind_group(device, "view hits", &solver.hit.layout, &[u.as_entire_binding(), hit_buf.as_entire_binding(), hist.as_entire_binding(), lists.as_entire_binding()]);
        let (bg_near_hits, bg_lobe_hits) = (shade(&self.near_hit_u), shade(&self.lobe_hit_u));
        let bg_overlay = solver
            .cascades
            .iter()
            .zip(&self.ov_uniforms)
            .map(|(_, u)| {
                bind_group(
                    device,
                    "overlay",
                    &self.ov_layout,
                    &[wgpu::BindingResource::TextureView(view), hdr.as_entire_binding(), solver.pn_buf.as_entire_binding(), u.as_entire_binding()],
                )
            })
            .collect();
        let bg_ov_mover = bind_group(
            device,
            "overlay movers",
            &self.ov_layout,
            &[
                wgpu::BindingResource::TextureView(view),
                hdr.as_entire_binding(),
                solver.movers.link.as_entire_binding(),
                self.ov_mover_u.as_entire_binding(),
            ],
        );
        if let Some(r) = &mut self.reference {
            r.set_target(device, view, &hdr, res);
        }
        self.flare.set_target(device, &raw, &hdr, view, res);
        self.taa.set_target(device, &raw, &hdr, view, self.flare.glare().expect("flare target"), &gbuf.views[3], res);
        self.motion_blur.set_target(&raw, &gbuf.views[3], view, res);
        self.orb.set_target(device, &raw, &gbuf.views[0], &gbuf.views[3]);
        self.target = Some(Target { id, res, bg_view, bg_overlay, bg_ov_mover, bg_edge, edges, args, edge_moves, list_moves, bg_trace, bg_near_hits, bg_lobe_hits, hits, lists, gbuf, _hdr: hdr });
    }

    pub fn encode(&mut self, enc: &mut wgpu::CommandEncoder, timer: &mut crate::perf::GpuTimer, solver: &Solver, f: &FrameState) {
        let Some(t) = &self.target else { return };
        if let (Some(r), 2) = (&self.raster, f.primary) {
            r.encode(enc, timer, &t.gbuf);
            // the view pass (PRIMARY 2) reads every tile's proof
            // (the B variant's in its frames, timed as "<pass> B")
            let vb = self.view_b;
            if let Some([pb, pl, pm]) = self.tile_pipe[vb as usize].as_ref().filter(|_| f.skip & 1 == 0).map(|[a, b, c]| [a.get(), b.get(), c.get()]) {
                if let (Some(pb), Some(pl), Some(pm)) = (pb, pl, pm) {
                    let ts = self.tile_stride(f);
                    let nt = [t.res.x.div_ceil(ts).div_ceil(8), t.res.y.div_ceil(ts).div_ceil(8)];
                    let ntile = nt[0] * nt[1];
                    for (label, pipe, n) in [
                        ("tile bounds", pb, nt),
                        ("tile lights", pl, [(ntile * solver.lamps.slots()).div_ceil(64), 1]),
                        ("tile masks", pm, [ntile.div_ceil(64), 1]),
                    ] {
                        let tl = if vb { format!("{label} B") } else { label.to_string() };
                        serial_barrier(enc);
                        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes: timer.writes(&tl) });
                        pass.set_pipeline(&pipe);
                        pass.set_bind_group(0, &solver.g0, &[]);
                        pass.set_bind_group(1, &t.bg_view, &[]);
                        pass.dispatch_workgroups(n[0], n[1], 1);
                    }
                }
            }
        }
        {
            let b = self.view_b;
            let Some((pipe, dl, sp, [fill, quick])) = self.view_pipes.get(&(self.view_key.0, self.view_key.1, b, self.view_key.2)) else { return };
            let (Some(pipe), Some(fill), Some(shade), Some(sum)) = (pipe.get(), fill.get(), solver.hit.pipe.get(), solver.hit.sum.get()) else { return };
            let [Some(ask), Some(march), Some(gather)] = dl.each_ref().map(|p| p.get()) else { return };
            let Some(words) = solver.hit.words.pipe() else { return };
            // the near trace (view.wgsl near_main) at its grid's pixels of this frame's G-buffer, its hits' light, and the
            // filter of its points, which the view pass reads
            if f.near == 1 {
                let Some([near, glow, filter, full]) = self.near_pipe.get(&(f.primary, b)) else { return };
                let (Some(near), Some(glow), Some(filter)) = (near.get(), glow.get(), if self.view_quick { full } else { filter }.get()) else { return };
                let (_, g) = near_grid(t.res, f.near_detail);
                serial_barrier(enc);
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("near trace"), timestamp_writes: timer.writes(if b { "near trace B" } else { "near trace" }) });
                t.list_moves.run(&mut pass, &words, NEW_NEAR);
                pass.set_pipeline(&near);
                pass.set_bind_group(0, &solver.g0, &[]);
                pass.set_bind_group(1, &t.bg_trace, &[]);
                pass.dispatch_workgroups(g[0].div_ceil(8), g[1].div_ceil(8), 1);
                drop(pass);
                if solver.emitters {
                    serial_barrier(enc);
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("near trace glow"), timestamp_writes: timer.writes(if b { "near trace glow B" } else { "near trace glow" }) });
                    pass.set_pipeline(&glow);
                    pass.set_bind_group(0, &solver.g0, &[]);
                    pass.set_bind_group(1, &t.bg_trace, &[]);
                    pass.dispatch_workgroups(g[0].div_ceil(8), g[1].div_ceil(8), 1);
                }
                let label = if b { "near trace hits B" } else { "near trace hits" };
                solver.hit.run(enc, timer, label, &solver.g0, &t.bg_near_hits, &t.args, (&t.list_moves, TO_NEAR_HITS), &[(&shade, HITS), (&sum, HIT_POINTS)]);
                serial_barrier(enc);
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("near filter"), timestamp_writes: timer.writes(if b { "near filter B" } else { "near filter" }) });
                pass.set_pipeline(&filter);
                pass.set_bind_group(0, &solver.g0, &[]);
                pass.set_bind_group(1, &t.bg_trace, &[]);
                pass.dispatch_workgroups(g[0].div_ceil(8), g[1].div_ceil(8), 1);
                drop(pass);
            }
            // the quarter-rate reflections (view.wgsl spec_main) on the G-buffer, before the view pass reads them
            if let (2, Some((list, sp))) = (f.primary, sp.as_ref().and_then(|[l, s]| Some((l.get()?, s.get()?)))) {
                serial_barrier(enc);
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("reflections list"), timestamp_writes: timer.writes(if b { "reflections list B" } else { "reflections list" }) });
                t.list_moves.run(&mut pass, &words, NEW_LOBES);
                pass.set_pipeline(&list);
                pass.set_bind_group(0, &solver.g0, &[]);
                pass.set_bind_group(1, &t.bg_trace, &[]);
                pass.dispatch_workgroups(t.res.x.div_ceil(2).div_ceil(8), t.res.y.div_ceil(2).div_ceil(8), 1);
                drop(pass);
                serial_barrier(enc);
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("reflections"), timestamp_writes: timer.writes(if b { "reflections B" } else { "reflections" }) });
                t.list_moves.run(&mut pass, &words, TO_LOBES);
                pass.set_pipeline(&sp);
                pass.set_bind_group(0, &solver.g0, &[]);
                pass.set_bind_group(1, &t.bg_trace, &[]);
                pass.dispatch_workgroups_indirect(&t.args, LOBES);
                drop(pass);
                let label = if b { "reflections hits B" } else { "reflections hits" };
                solver.hit.run(enc, timer, label, &solver.g0, &t.bg_lobe_hits, &t.args, (&t.list_moves, TO_LOBE_HITS), &[(&shade, HITS), (&sum, HIT_POINTS)]);
            }
            // the direct pass (view.wgsl DL_PASS: shaded views on the G-buffer): the marched pixels' shadow factors (dl_main,
            // dl_ray_main, dl_sum_main), then every pixel's light through them (dl_fill_main). The pixels whose
            // marched ones can't tell it are then marched themselves, by the same passes
            if self.direct_pass(f) {
                let s = self.shadow_q(f).0.max(1);
                let marched = [t.res.x.div_ceil(s).div_ceil(8), t.res.y.div_ceil(s).div_ceil(8), 1];
                let every = [t.res.x.div_ceil(8), t.res.y.div_ceil(8), 1];
                // between them, the cells that a shadow edge crosses are refined (dl_edge_main, then the three again)
                let edge = self.edge_pipe[b as usize].as_ref().and_then(|p| p.get()).filter(|_| s > 1 && f.skip & 2 == 0);
                // what a pass goes over: n groups, or what is listed
                #[derive(Clone, Copy)]
                enum Over {
                    All([u32; 3]),
                    /// n groups, which list cells anew
                    New([u32; 3]),
                    /// the dispatch at a byte of `args`, which one of the edge_moves brings there first
                    Listed(u64, Option<usize>),
                }
                use Over::{All, Listed, New};
                let cells = Listed(CELLS, None);
                // (at strides below 4 the marches are not listed: view.wgsl dl_listed)
                let marches = |over| if s >= 4 { Listed(MARCHES, Some(TO_MARCHES)) } else { over };
                let of_listed = |[a, m, g]: [&'static str; 3]| [(a, &ask, Listed(CELLS, Some(TO_CELLS))), (m, &march, marches(cells)), (g, &gather, cells)];
                let mut passes = vec![("direct light", &ask, New(marched)), ("shadow marches", &march, marches(All(marched))), ("direct light sum", &gather, All(marched))];
                if let Some(find) = &edge {
                    passes.push(("shadow edges", find, All(marched)));
                    passes.extend(of_listed(["edge shadows", "edge marches", "edge sum"]));
                }
                passes.push(("direct light fill", &fill, New(every)));
                // the pixels it lists
                passes.extend(of_listed(["own shadows", "own marches", "own sum"]));
                passes.push(("own light", &fill, cells));
                for (label, pipe, over) in passes {
                    serial_barrier(enc);
                    let tl = if b { format!("{label} B") } else { label.to_string() };
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes: timer.writes(&tl) });
                    if let New(_) = over {
                        t.edge_moves.run(&mut pass, &words, NEW_CELLS);
                    }
                    if let Listed(_, Some(sizes)) = over {
                        t.edge_moves.run(&mut pass, &words, sizes);
                    }
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, &solver.g0, &[]);
                    pass.set_bind_group(1, &t.bg_edge, &[]);
                    match over {
                        All(n) | New(n) => pass.dispatch_workgroups(n[0], n[1], n[2]),
                        Listed(at, _) => pass.dispatch_workgroups_indirect(&t.args, at),
                    }
                }
            }
            let quick = quick.get().filter(|_| self.view_quick);
            if let Some(quick) = &quick {
                serial_barrier(enc);
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("view from grids"), timestamp_writes: timer.writes(if b { "view from grids B" } else { "view from grids" }) });
                t.edge_moves.run(&mut pass, &words, NEW_CELLS);
                pass.set_pipeline(quick);
                pass.set_bind_group(0, &solver.g0, &[]);
                pass.set_bind_group(1, &t.bg_view, &[]);
                pass.dispatch_workgroups(t.res.x.div_ceil(8), t.res.y.div_ceil(8), 1);
            }
            serial_barrier(enc);
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("view"), timestamp_writes: timer.writes(if b { "view B" } else { "view" }) });
            if quick.is_some() {
                t.edge_moves.run(&mut pass, &words, TO_CELLS);
            }
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &solver.g0, &[]);
            pass.set_bind_group(1, &t.bg_view, &[]);
            let wg = if b { self.view_ab.as_ref().unwrap().1 } else { self.view_wg };
            if quick.is_some() {
                pass.dispatch_workgroups_indirect(&t.args, CELLS);
            } else {
                pass.dispatch_workgroups(t.res.x.div_ceil(wg.0), t.res.y.div_ceil(wg.1), 1);
            }
        }
        self.orb.encode(enc, timer);
        // lens glare from the samples, before TAA, which adds it (with TAA off, the glare's composite does)
        self.flare.encode(enc, timer);
        self.taa.encode(enc, timer);
        self.motion_blur.encode(enc, timer);
        self.flare.encode_composite(enc, timer);
        if let Some(r) = &mut self.reference {
            r.encode(enc, timer, &solver.g0);
        }
        if let Some(ov_pipe) = (f.probes >= 0 && (f.probes as usize) < t.bg_overlay.len()).then(|| self.ov_pipe.get()).flatten() {
            let lvl = f.probes as usize;
            serial_barrier(enc);
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("overlay"), timestamp_writes: timer.writes("overlay") });
            pass.set_pipeline(&ov_pipe);
            pass.set_bind_group(0, &solver.g0, &[]);
            pass.set_bind_group(1, &t.bg_overlay[lvl], &[]);
            dispatch_1d(&mut pass, solver.cascades[lvl].info.n);
            if lvl == 0 && solver.movers.active {
                pass.set_bind_group(1, &t.bg_ov_mover, &[]);
                dispatch_1d(&mut pass, solver.movers.m);
            }
        }
    }
}

// ---------------------------------------------------------------- main world

/// Debug views, indexed by frame.debug.
pub const DEBUG_VIEWS: [&str; 10] = [
    "shaded",
    "irradiance (cascades only)",
    "lighting (white albedo)",
    "direct light only",
    "specular only",
    "cascade-0 probe normals",
    "valid probe count",
    "surface normals",
    "near-field occlusion (hits within d0)",
    "probe levels and cells",
];

/// Controls::sway: radians, metres
const SWAY_TURN: f32 = 0.6;
const SWAY_SLIDE: f32 = 1.0;

/// UI toggles (the checkboxes/sliders of index.html) and orbit camera.
#[derive(Resource)]
pub struct Controls {
    pub light_on: bool,
    pub bounce: bool,
    pub temporal: f32,
    pub direct: bool,
    /// the parts of direct light left out, to time them (`skip`: names of SKIP, joined by '.'): bit i is the i-th
    pub skip: u32,
    /// indirect light in the final shading (key V, `gi`): off leaves direct light only, the probes keep updating
    pub gi: bool,
    /// base-colour textures on primary pixels (`textures`): off shades them with the material's mean albedo, as the GI
    pub textures: bool,
    pub expo: f32,
    /// vertical field of view (radians): the scene camera's, or the camera preset's
    pub yfov: f32,
    /// lens glare (flare.rs): on, strength (1: a real lens at f/8; settings flare, flareI), iris blades (flareBlades;
    /// fewer than 3: round), lone bright pixels clamped to their neighbours (flareFireflies)
    pub flare: bool,
    pub flare_i: f32,
    pub flare_blades: u32,
    pub flare_fireflies: bool,
    /// temporal antialiasing (key A in orbit mode, `taa`)
    pub taa: bool,
    /// draw at the screen's own pixels (fullRes); off: at the page's (CSS) pixels, which a dense screen shows enlarged
    pub full_res: bool,
    /// motion blur, of the image that TAA resolves (`motionBlur`); off by default in scripted runs: the references
    /// they are compared with have none
    pub motion_blur: bool,
    /// shows what it did with each pixel's history (`taaShow`)
    pub taa_show: bool,
    /// the zoo's room 2.1: the LED wall that shows every hue in turn, once in RAINBOW_S, to show how fast the bounced
    /// light follows (`rainbow`; None: on, but in scripted runs off)
    pub rainbow: Option<bool>,
    /// scripted camera motion (setting `sway`): the period in s of a turn of ±SWAY_TURN and a slide of ±SWAY_SLIDE about
    /// the camera's own pose (0: still)
    pub sway: f32,
    pub probes: i32,
    /// probe overlay coloured by update age (Shift+P, `probeAge`)
    pub probe_age: bool,
    pub debug: u32,
    /// reflections (setting refl, REFL_STEPS): 0 off, 1 medium, 2 high, 3 full
    pub refl: u8,
    /// near-field mode (0 probes, 1 pixel trace, 2 SDF AO) and rays per pixel
    pub near: u32,
    pub near_rays: u32,
    /// how far the near trace's points lie apart (setting contactDetail: CONTACT_DETAIL)
    pub near_detail: f32,
    /// master temporal switch (UI: Temporal reuse, key T): off = no cascade blend, every frame from scratch
    pub history: bool,
    /// primary visibility: 0 exact (or raster for mesh scenes), 1 sdf
    pub primary_sdf: bool,
    /// camera-relative LOD (settings lod/lodPx/lodVis/lodHit)
    pub lod: bool,
    /// level i is active out to the distance where its spacing s0·2^i projects to lod_px pixels
    pub lod_px: f32,
    pub lod_hit_c0: bool,
    /// the probe updates' work per frame, in cascade texels (setting giQuality: solver.rs GI_QUALITY)
    pub gi_work: u32,
    /// the clipmap brick cache's memory cap, MB (setting clipMB; None, "auto": the scene's at its start)
    pub clip_mb: Option<f32>,
    /// direct-light shadow quality (setting shadowQuality: SHADOW_QUALITY's, or a grid stride): (stride, weak share, points, lights)
    pub shadow_q: (u32, f32, u32, u32),
    /// probes are marked as they are read and as they change, and those run first (schedule.rs)
    pub lod_vis: bool,
    pub movers: bool,
    pub mover_contact: f32,
    pub freeze: bool,
    pub hud: bool,
    /// view (reference.rs VIEWS), diff mode/scale, split divider
    pub view: u32,
    pub diff_abs: bool,
    pub diff_scale: f32,
    pub split: f32,
    split_drag: bool,
    /// animation time frozen at this value (setting freeze=<ms>, for reference accumulation)
    pub time_frozen: Option<f64>,
    // camera: orbit around `target`, or fly from `eye`; yaw/pitch give the direction from the
    // target toward the eye (the fly camera looks along its negation). Dragging in orbit mode turns the camera about
    // `pivot` (the centre of the camera preset's room, else `centre`, the scene's), see `turn`.
    fly: bool,
    /// the fly camera goes on foot (walk.rs; cam=walk): at eye height, stopped by walls
    walk: bool,
    walker: crate::walk::Walker,
    target: Vec3,
    pivot: Vec3,
    centre: Vec3,
    eye: Vec3,
    speed: f32,
    /// the page's thumbsticks, each right and down in -1..1 (setting sticks): the one that moves, the one that looks
    sticks: [f32; 4],
    /// the mouse is captured and its movement turns the walking camera, no button held: on the web the page captures it
    /// (setting mouseLook), natively `orbit` does
    mouse_look: bool,
    yaw: f32,
    pitch: f32,
    dist: f32,
    max_dist: f32,
    /// the part of the input's turn the view has still to make, about the vertical and up (`ease_turn`)
    turning: Vec2,
    /// the moving eye's velocity (`ease_move`)
    moving: Vec3,
    drag: Option<Vec2>,
    /// the glowing balls in flight, oldest first, and how many were shot
    orbs: Vec<crate::orb::Orb>,
    shots: u32,
    /// how often the camera was put elsewhere at once (FrameState::cuts)
    cuts: u32,
    last_time: f64,
    /// the command line's settings and the first camera preset are still to be applied (apply_queued)
    start: bool,
}

/// URL keys of the debug views, in the order of DEBUG_VIEWS.
/// the view pipeline's where the reflections pass traces the lobes (view.wgsl spec_half)
const SPEC_TRACE0: &str = "const SPEC_TRACE: bool = true;";

/// Direct-light shadow quality (setting shadowQuality; the first is the default): (name, grid stride, weak-light
/// share, the grid's points at most: above that the stride widens, Viewer::shadow_q; 130,000 is stride 4 at 1920x1080, the
/// most lights marched per point: DL_MOST at most from stride 4 on, where there is a list of marches, and all below).
/// The pixels on a grid of that stride march their shadow factors, every pixel takes its grid cell's marched corners'
/// on the same surface (view.wgsl dl_fill_main), and cells that a shadow edge crosses are marched per pixel
/// (dl_main); reference marches every pixel. Lights whose unshadowed share of a pixel's direct light is at most
/// the weak share over the lights' number take the probes' factors (view.wgsl dl_known). The setting also takes a
/// stride (1-8), used as it is, for the default share.
pub const SHADOW_QUALITY: [(&str, u32, f32, u32, u32); 3] =
    [("high", 4, 0.05, 130_000, DL_MOST), ("low", 8, 0.05, 130_000, DL_MOST), ("reference", 1, 0.05, u32::MAX, 32)];
/// the most pixels of an image whose shadow edges are marched at every pixel (view.wgsl DL_SMALL)
const DL_SMALL: u64 = 480_000;
/// the most lights a point marches at any setting with a list of marches
const DL_MOST: u32 = 4;
/// The setting's value v: (stride, weak share, points, lights)
fn shadow_quality(v: &str) -> Option<(u32, f32, u32, u32)> {
    let named = SHADOW_QUALITY.iter().find(|q| q.0 == v).map(|q| (q.1, q.2, q.3, q.4));
    named.or_else(|| v.parse().ok().filter(|s| (1..=8).contains(s)).map(|s| (s, SHADOW_QUALITY[0].2, u32::MAX, if s < 4 { 32 } else { DL_MOST })))
}

/// Most points per frame of the near trace at contact detail 1.
const NEAR_POINTS: f32 = 256_000.0;
/// Contact detail (setting contactDetail; the first is the default): (name, how much wider than at the first the near trace's
/// points lie apart). Fewer points widen the filter that spreads them over the pixels: softer contact shadows, at the same rays
/// per point.
pub const CONTACT_DETAIL: [(&str, f32); 2] = [("high", 1.0), ("medium", 1.5)];
/// The near trace's grid (view.wgsl near_main) at a resolution and contact detail: its stride in pixels (a sixteenth's
/// multiple), at contact detail 1 at least 2, and its columns and rows.
fn near_grid(res: UVec2, detail: f32) -> (f32, [u32; 2]) {
    let s = (((res.x as f32 * res.y as f32 / NEAR_POINTS).sqrt().max(2.0) * detail) * 16.0).ceil() / 16.0;
    (s, [(res.x as f32 / s).ceil() as u32, (res.y as f32 / s).ceil() as u32])
}

/// view.wgsl near_hits: vec4s per near-trace point for its hits
fn near_hits(rays: u32) -> u32 {
    5 * rays.div_ceil(4)
}
/// The byte in the view's lists where that of the points with hits starts, after a list of at most n hits (view.wgsl list_hits)
fn points_list(n: u32) -> u64 {
    4 * (2 + n as u64)
}
/// The byte in the view's lists of the reflections' own (view.wgsl own_list: two counters, then spec_main's dispatch)
fn own_list(lobes: u32) -> u64 {
    points_list(3 * lobes) + 8
}
/// vec4s per quarter-rate reflection point for its hits (view.wgsl spec_main)
const LOBE_HITS: u32 = 3;
/// view.wgsl spec_points: the reflections' points, one of each 2x2 pixels and three more for one quad in OWN_QUADS
fn lobe_points(res: UVec2) -> u32 {
    const OWN_QUADS: u32 = 8;
    let quads = res.x.div_ceil(2) * res.y.div_ceil(2);
    quads + 3 * (quads / OWN_QUADS)
}
/// view.wgsl spec_at's first element in the view scratch
fn spec_at(res: UVec2) -> u64 {
    let n = |d: u32| res.x.div_ceil(d) as u64 * res.y.div_ceil(d) as u64;
    2 * res.x as u64 * res.y as u64 + 3 * n(2) + TILE_N * n(8)
}

/// The parts of direct light that the setting `skip` leaves out, for timing (the picture is wrong): the tiles' proofs and
/// the direct passes (the picture keeps their last light), the refinement of shadow edges alone, the light at the
/// hits of the probes' rays, and at those of the pixels' (near trace, reflections).
/// The shaders read them from frame.direct's bits, from the second on.
pub const SKIP: [&str; 4] = ["passes", "edges", "probehits", "pixelhits"];
pub const DEBUG_KEYS: [&str; 10] = ["", "irr", "light", "direct", "spec", "pnormal", "count", "normal", "nearocc", "lod"];

/// Latest UI snapshot (JSON, see ui_snapshot), read by the web page.
pub static UI_STATE: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

/// Controls (URL names) and HUD stats as JSON for the web page.
fn ui_snapshot(c: &Controls, cfg: &ViewerConfig, p: &crate::perf::PerfData, lit: bool, res: UVec2, fps: f64, ft: f64) -> serde_json::Value {
    let mut passes: Vec<(usize, String, f64)> = p.passes.iter().map(|((i, l), ms)| (*i, l.clone(), *ms)).collect();
    passes.sort_by_key(|x| x.0);
    serde_json::json!({
        "scene": cfg.scene_key, "name": cfg.scene_name, "load": cfg.load, "lit": lit, "res": [res.x, res.y], "fps": fps, "frameMs": ft,
        "buildMs": cfg.build_ms, "raster": cfg.raster, "levels": cfg.levels,
        "cascades": cfg.cascades.iter().map(|ci| serde_json::json!({"s": ci.s, "dirs": ci.r * ci.r, "probes": ci.n,
            "rays": ci.n as u64 * (ci.r * ci.r) as u64})).collect::<Vec<_>>(),
        "passes": passes.iter().map(|(_, l, ms)| serde_json::json!([l, ms])).collect::<Vec<_>>(),
        "gpuTotal": (p.samples > 0).then_some(p.total_ms), "gpuFrame": (p.samples > 0).then_some(p.frame_ms), "cpu": &p.cpu, "timer": p.supported,
        "ref": {"spp": p.ref_samples, "res": p.ref_res, "paths": p.ref_paths, "err": p.ref_err},
        "fly": c.fly, "speed": c.speed, "eye": c.eye.to_array(), "yaw": c.yaw, "pitch": c.pitch,
        "rooms": crate::scenes::camera_presets().iter().map(|r| r.0).collect::<Vec<_>>(),
        "controls": {
            "temporal": c.temporal, "bounce": c.bounce, "light": c.light_on,
            "direct": c.direct, "skip": SKIP.iter().enumerate().filter(|(i, _)| c.skip >> i & 1 != 0).map(|(_, n)| *n).collect::<Vec<_>>().join("."), "gi": c.gi, "textures": c.textures, "refl": REFL_STEPS[c.refl as usize], "expo": c.expo, "taaShow": c.taa_show, "rainbow": c.rainbow(), "fullRes": c.full_res, "flare": c.flare, "flareI": c.flare_i, "flareBlades": c.flare_blades, "flareFireflies": c.flare_fireflies, "taa": c.taa, "motionBlur": c.motion_blur, "near": c.near, "nearRays": c.near_rays, "contactDetail": CONTACT_DETAIL.iter().find(|q| q.1 == c.near_detail).map_or("", |q| q.0), "history": c.history,
            "primary": if c.primary_sdf { "sdf" } else { "exact" }, "lod": c.lod, "lodPx": c.lod_px, "lodVis": c.lod_vis,
            "lodHit": if c.lod_hit_c0 { "c0" } else { "lod" }, "movers": c.movers,
            "clipMB": c.clip_mb.map_or("auto".into(), |x| x.to_string()),
            "giQuality": crate::solver::GI_QUALITY.iter().find(|q| q.1 == c.gi_work).map_or("high", |q| q.0),
            "shadowQuality": SHADOW_QUALITY.iter().find(|q| (q.1, q.2, q.3, q.4) == c.shadow_q).map_or(c.shadow_q.0.to_string(), |q| q.0.to_string()),
            "moverContact": c.mover_contact, "freezeCascades": c.freeze, "freeze": c.time_frozen.is_some(),
            "probes": c.probes, "probeAge": c.probe_age, "debug": DEBUG_KEYS[(c.debug as usize).min(DEBUG_KEYS.len() - 1)],
            "view": crate::reference::VIEWS[c.view as usize], "diff": if c.diff_abs { "abs" } else { "rel" },
            "diffScale": c.diff_scale, "split": c.split, "cam": if !c.fly { "orbit" } else if c.walk { "walk" } else { "fly" }, "hud": c.hud,
            "room": crate::scenes::camera_presets().get(ROOM.load(std::sync::atomic::Ordering::Relaxed)).map_or("", |r| r.0),
        },
    })
}

/// Settings queued by the web page (or anything else) for `apply_queued`.
pub static SETTINGS_QUEUE: std::sync::Mutex<Vec<(String, String)>> = std::sync::Mutex::new(Vec::new());

/// Apply one runtime setting by its URL name (index.html controls). Returns false for an unknown key/value.
pub fn apply_setting(c: &mut Controls, cfg: &ViewerConfig, key: &str, v: &str) -> bool {
    let b = || v != "0" && v != "false";
    let f = || v.parse::<f32>().ok();
    let u = || v.parse::<u32>().ok();
    match key {
        "temporal" => match f() { Some(x) => c.temporal = x.clamp(0.0, 0.99), None => return false },
        "bounce" => c.bounce = b(),
        "light" => c.light_on = b(),
        "direct" => c.direct = b(),
        "skip" => {
            let mut m = 0;
            for n in v.split('.').filter(|n| !n.is_empty()) {
                match SKIP.iter().position(|s| *s == n) { Some(i) => m |= 1 << i, None => return false }
            }
            c.skip = m;
        }
        "gi" => c.gi = b(),
        "textures" => c.textures = b(),
        // off / medium / high (1 / 0 and true / false: high / off)
        "refl" => match REFL_STEPS.iter().position(|s| *s == v) { Some(i) => c.refl = i as u8, None => c.refl = if b() { 2 } else { 0 } },
        "expo" => match f() { Some(x) => c.expo = x.max(0.01), None => return false },
        "flare" => c.flare = b(),
        "flareI" | "flare-i" => match f() { Some(x) => c.flare_i = x.clamp(0.0, 10.0), None => return false },
        "flareBlades" | "flare-blades" => match u() { Some(x) => c.flare_blades = x.min(16), None => return false },
        "flareFireflies" | "flare-fireflies" => c.flare_fireflies = b(),
        "taa" => c.taa = b(),
        "motionBlur" | "motion-blur" => c.motion_blur = b(),
        "fullRes" | "full-res" => c.full_res = b(),
        "taaShow" | "taa-show" => c.taa_show = b(),
        "rainbow" => c.rainbow = Some(b()),
        "near" => match u() { Some(x) if x <= 2 => c.near = x, _ => return false },
        "nearRays" | "near-rays" => match u() { Some(x) => c.near_rays = x.clamp(1, 16), None => return false },
        "contactDetail" | "contact-detail" => match CONTACT_DETAIL.iter().find(|q| q.0 == v) { Some(q) => c.near_detail = q.1, None => return false },
        "history" => c.history = b(),
        // furnace (scenes/furnace.rs): surface albedo (emission follows, so the exact radiance stays 2)
        "furnaceAlbedo" | "furnace-albedo" => match f() { Some(x) => crate::scenes::furnace::set_albedo(x), None => return false },
        "primary" => c.primary_sdf = v == "sdf",
        "lod" => c.lod = b(),
        "lodPx" | "lod-px" => match f() { Some(x) => c.lod_px = x.max(0.5), None => return false },
        "lodVis" | "lod-vis" => c.lod_vis = b(),
        "lodHit" | "lod-hit" => c.lod_hit_c0 = v == "c0",
        "clipMB" => match f() { Some(x) => c.clip_mb = Some(x.max(0.0)), None if v == "auto" => c.clip_mb = None, None => return false },
        "giQuality" | "gi-quality" => match crate::solver::GI_QUALITY.iter().find(|q| q.0 == v) { Some(q) => c.gi_work = q.1, None => return false },
        "shadowQuality" | "shadow-quality" => match shadow_quality(v) { Some(q) => c.shadow_q = q, None => return false },
        "movers" => c.movers = b(),
        "moverContact" | "mover-contact" => match f() { Some(x) => c.mover_contact = x.max(0.0), None => return false },
        "freezeCascades" | "freeze-cascades" => c.freeze = b(), // key F: stop updating the cascades
        // freeze=<ms>: animation time frozen at that value ("1" = now, "0"/"" = running)
        "freeze" | "freezeTime" | "freeze-time" => {
            c.time_frozen = match v {
                "" | "0" | "off" => None,
                "1" | "on" => Some(c.last_time),
                ms => Some(ms.parse().unwrap_or(c.last_time)),
            }
        }
        "mouseLook" => c.mouse_look = v == "1",
        // shoots a glowing ball along the view (orb.rs)
        "shoot" => c.shoot(cfg),
        "sticks" => {
            let s: Vec<f32> = v.split(',').filter_map(|x| x.parse().ok()).filter(|x: &f32| x.is_finite()).collect();
            match s.try_into() { Ok(s) => c.sticks = s, Err(_) => return false }
        }
        "sway" => match f() { Some(x) => c.sway = x.max(0.0), None => return false },
        "probes" => match v.parse::<i32>() { Ok(x) => c.probes = x.clamp(-1, cfg.levels as i32 - 1), Err(_) => return false },
        "probeAge" | "probe-age" => c.probe_age = matches!(v, "1" | "on" | "true"),
        "debug" => match DEBUG_KEYS.iter().position(|k| *k == v).or_else(|| v.parse::<usize>().ok().filter(|&i| i < DEBUG_VIEWS.len())) {
            Some(i) => c.debug = i as u32,
            None => return false,
        },
        "view" => match crate::reference::VIEWS.iter().position(|k| *k == v) { Some(i) => c.view = i as u32, None => return false },
        "diff" => c.diff_abs = v == "abs",
        "diffScale" | "diff-scale" => match f() { Some(x) => c.diff_scale = x.max(0.01), None => return false },
        "split" => match f() { Some(x) => c.split = x.clamp(0.0, 1.0), None => return false },
        "cam" => {
            if v != "orbit" {
                c.walk = v == "walk";
                c.walker = crate::walk::Walker::placed();
            }
            c.set_fly(v != "orbit");
        }
        // orbit=<yaw°>,<pitch°>,<scale>: turn the orbit camera about its target by these angles and scale its distance
        "orbit" => {
            let n: Vec<f32> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            let [dy, dp, s] = n[..] else { return false };
            c.set_fly(false);
            c.yaw += dy.to_radians();
            c.pitch = (c.pitch + dp.to_radians()).clamp(-1.5, 1.5);
            c.dist = (c.dist * s).clamp(0.2, c.max_dist);
            c.sync_eye();
        }
        "hud" => c.hud = b(),
        "camReset" => {
            let fly = c.fly;
            if !apply_room(c, ROOM.load(std::sync::atomic::Ordering::Relaxed)) {
                reset_camera(c, cfg);
            }
            c.set_fly(fly);
        }
        // scene camera preset by name or index (scenes::camera_presets)
        "room" => {
            let ps = crate::scenes::camera_presets();
            let i = ps.iter().position(|r| r.0 == v).or_else(|| v.parse().ok()).unwrap_or(usize::MAX);
            // (on foot, the walk goes on from there)
            let on_foot = c.fly && c.walk;
            let ok = apply_room(c, i);
            c.set_fly(on_foot);
            return ok;
        }
        _ => return false,
    }
    true
}

/// Current camera preset (scenes::camera_presets) of the running scene.
static ROOM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Orbit camera at the scene's camera preset `i`; false if the scene has no such preset.
fn apply_room(c: &mut Controls, i: usize) -> bool {
    let Some((_, k)) = crate::scenes::camera_presets().get(i) else { return false };
    let k = orbit_of(*k);
    ROOM.store(i, std::sync::atomic::Ordering::Relaxed);
    c.fly = false;
    (c.turning, c.moving) = (Vec2::ZERO, Vec3::ZERO);
    c.cuts = c.cuts.wrapping_add(1);
    c.yfov = k.yfov;
    (c.target, c.yaw, c.pitch, c.dist) = (k.target, k.yaw, k.pitch, k.dist);
    c.pivot = k.room.map_or(c.centre, |r| r.min + 0.5 * r.size);
    c.sync_eye();
    // zoom out to the preset's view, the pivot's depth, and the room's half diagonal
    let reach = k.dist.max(c.pivot_depth()).max(k.room.map_or(0.0, |r| 0.5 * r.size.length()));
    c.max_dist = k.max_dist.unwrap_or((reach * 1.05).max(0.5));
    true
}

/// Centre of the smallest preset room (scenes::camera_presets) that contains p.
fn room_centre_at(p: Vec3) -> Option<Vec3> {
    crate::scenes::camera_presets()
        .iter()
        .filter_map(|(_, k)| k.room)
        .filter(|r| p.cmpge(r.min).all() && p.cmple(r.min + r.size).all())
        .min_by(|a, b| a.size.element_product().total_cmp(&b.size.element_product()))
        .map(|r| r.min + 0.5 * r.size)
}

/// The camera with yaw, pitch and dist derived from its eye, when it has one.
fn orbit_of(mut k: CameraConfig) -> CameraConfig {
    if let Some(eye) = k.eye {
        let d = eye - k.target;
        k.dist = d.length().max(1e-3);
        k.yaw = d.x.atan2(d.z);
        k.pitch = (d.y / k.dist).clamp(-1.0, 1.0).asin();
    }
    k
}

/// Does the scene start with the walking camera? The zoo does, but in scripted runs.
fn starts_on_foot(cfg: &ViewerConfig) -> bool {
    let o = &cfg.opts;
    match o.cam.as_deref() {
        Some(c) => c == "walk",
        None => cfg.scene_key == "zoo" && o.shot.is_none() && o.bench.is_none() && !crate::render::HEADLESS.load(std::sync::atomic::Ordering::Relaxed),
    }
}

/// Camera back to the scene's initial pose.
fn reset_camera(c: &mut Controls, cfg: &ViewerConfig) {
    let k = orbit_of(cfg.camera);
    c.fly = false;
    (c.turning, c.moving) = (Vec2::ZERO, Vec3::ZERO);
    c.cuts = c.cuts.wrapping_add(1);
    c.yfov = k.yfov;
    c.pivot = k.room.map_or(c.centre, |r| r.min + 0.5 * r.size);
    c.target = k.target;
    c.yaw = k.yaw;
    c.pitch = k.pitch;
    c.dist = k.dist;
    c.sync_eye();
    if k.eye.is_some() || cfg.diag > 15.0 {
        c.set_fly(true);
    }
}

/// Settings from the command line / URL (once per scene) and from SETTINGS_QUEUE (every frame).
fn apply_queued(mut c: ResMut<Controls>, cfg: Res<ViewerConfig>) {
    if c.start {
        c.start = false;
        apply_room(&mut c, 0); // scenes with camera presets start at the first, orbiting it or on foot
        let fly = c.fly || c.walk;
        c.set_fly(fly);
        for (k, v) in &cfg.opts.settings {
            if !apply_setting(&mut c, &cfg, k, v) {
                // a command line that doesn't apply as written is fatal: scripted runs would measure the wrong thing
                #[cfg(not(target_arch = "wasm32"))]
                {
                    eprintln!("unknown argument --{k} {v}");
                    std::process::exit(2);
                }
                #[cfg(target_arch = "wasm32")]
                warn!("unknown setting {k}={v}");
            }
        }
        // every command-line argument is now applied: scripted callers check theirs against this line
        #[cfg(not(target_arch = "wasm32"))]
        {
            println!("ARGS {}", serde_json::to_string(&std::env::args().skip(1).collect::<Vec<_>>()).unwrap());
            // the sources this binary was compiled from (build.rs) and the tree it reads shaders and assets from
            println!("BUILD {} {}", env!("SOURCE_HASH"), env!("CARGO_MANIFEST_DIR"));
        }
    }
    let q = std::mem::take(&mut *SETTINGS_QUEUE.lock().unwrap());
    for (k, v) in q {
        if !apply_setting(&mut c, &cfg, &k, &v) {
            warn!("unknown setting {k}={v}");
        }
    }
}

/// Direction from the target toward the eye for orbit angles.
fn dir_of(yaw: f32, pitch: f32) -> Vec3 {
    Vec3::new(pitch.cos() * yaw.sin(), pitch.sin(), pitch.cos() * yaw.cos())
}

impl Controls {
    fn sync_eye(&mut self) {
        if !self.fly {
            self.eye = self.target + dir_of(self.yaw, self.pitch) * self.dist;
        }
    }
    /// switching to orbit orbits the point being looked at, at the current distance, and turns about the centre of
    /// the room the eye is in (when a preset's room holds it)
    fn set_fly(&mut self, fly: bool) {
        if fly == self.fly {
            return;
        }
        self.sync_eye();
        self.walker = crate::walk::Walker::placed();
        self.moving = Vec3::ZERO;
        if !fly {
            self.pivot = room_centre_at(self.eye).unwrap_or(self.pivot);
            self.dist = self.dist.clamp(0.2, self.max_dist);
            self.target = self.eye - dir_of(self.yaw, self.pitch) * self.dist;
        }
        self.fly = fly;
    }
    /// depth of the pivot along the view direction
    fn pivot_depth(&self) -> f32 {
        (self.pivot - self.eye).dot(-dir_of(self.yaw, self.pitch))
    }
    /// orbit target on the view axis at the pivot's depth (at least the closest zoom); the view stays as it is
    fn refocus(&mut self) {
        self.sync_eye();
        self.dist = self.pivot_depth().max(0.2);
        self.target = self.eye - dir_of(self.yaw, self.pitch) * self.dist;
    }
    /// orbit: eye and view turn together about the pivot (yaw about the vertical, pitch about the camera's right
    /// axis), so the pivot keeps its place on screen
    fn turn(&mut self, dyaw: f32, dpitch: f32) {
        self.refocus();
        let yaw = self.yaw + dyaw;
        let pitch = (self.pitch + dpitch).clamp(-1.5, 1.5);
        let q = Quat::from_rotation_arc(dir_of(yaw, self.pitch), dir_of(yaw, pitch)) * Quat::from_rotation_y(dyaw);
        self.target = self.pivot + q * (self.target - self.pivot);
        (self.yaw, self.pitch) = (yaw, pitch);
        self.sync_eye();
    }
    /// eye, right, up, forward
    fn basis(&mut self) -> (Vec3, Vec3, Vec3, Vec3) {
        self.sync_eye();
        let f = -dir_of(self.yaw, self.pitch);
        let r = f.cross(Vec3::Y).normalize();
        (self.eye, r, r.cross(f), f)
    }
}

#[derive(Resource)]
pub struct ViewerConfig {
    pub scene_name: String,
    /// scripted run without a window (main.rs): output at headless_res(), captures read back offscreen
    pub headless: bool,
    /// mesh scene: primary visibility from the raster G-buffer
    pub raster: bool,
    /// level-0 probe spacing (m)
    pub s0: f32,
    pub scene_bind: fn(&SceneTime) -> crate::scenes::SceneUniforms,
    pub camera: CameraConfig,
    /// the orbit camera's pivot: the centre of the scene bounds
    pub pivot: Vec3,
    pub cascades: Vec<CascadeInfo>,
    pub levels: usize,
    /// render resolution relative to the window's logical size (1.0 = like the web canvas)
    pub scale: f32,
    pub build_ms: f64,
    pub opts: CliOpts,
    pub scene_key: String,
    pub diag: f32,
    /// the scene's default exposure
    pub exposure: f32,
    /// which scene load this is (web: rc_load's number, shown in the page's state as `load`)
    pub load: u32,
}

/// Command-line overrides for the initial UI state, plus the scripted screenshot mode.
#[derive(Clone, Default)]
pub struct CliOpts {
    /// runtime settings by URL name (`--key value` not known to the CLI, URL params): applied after setup
    pub settings: Vec<(String, String)>,
    /// --vskip refl: reflections start off
    pub no_refl: bool,
    pub temporal: Option<f32>,
    pub probes: Option<i32>,
    pub debug: Option<u32>,
    pub bounce: Option<bool>,
    pub light: Option<bool>,
    pub yaw: Option<f32>,
    pub pitch: Option<f32>,
    pub dist: Option<f32>,
    /// save a screenshot after `frames` frames, print the GPU timings, and exit
    pub shot: Option<String>,
    pub frames: u32,
    /// --frames given: a scripted run that ends after `frames` frames even without --shot or --bench (printing the
    /// GPU timings)
    pub frames_set: bool,
    pub near: Option<u32>,
    pub near_rays: Option<u32>,
    pub primary_sdf: bool,
    pub lod: Option<bool>,
    pub lod_px: Option<f32>,
    pub lod_vis: Option<bool>,
    pub lod_hit_c0: bool,
    pub movers: Option<bool>,
    pub mover_contact: Option<f32>,
    /// cam=walk|fly|orbit
    pub cam: Option<String>,
    pub view: Option<u32>,
    pub diff_abs: bool,
    pub diff_scale: Option<f32>,
    pub split: Option<f32>,
    pub freeze_time: Option<f64>,
    /// ghost test (--ghost cam|light:<prefix>): step response of the picture, see ghost_test
    pub ghost: Option<String>,
    /// benchmark: run the camera path for this many seconds, print the summary and exit
    pub bench: Option<f32>,
    /// bench camera path: sweep (bench_pose), orbit (2 fast turns, distance pulsing through LOD levels), fly
    pub bench_path: String,
}

impl ViewerConfig {
    pub fn new(scene: &Scene, cascades: Vec<CascadeInfo>, scale: f32, build_ms: f64, opts: CliOpts) -> Self {
        Self {
            headless: false,
            scene_name: scene.name.to_string(),
            raster: scene.mesh.is_some(),
            s0: cascades.first().map_or(scene.probes.s0, |c| c.s),
            scene_bind: scene.bind,
            camera: scene.camera,
            pivot: scene.bounds.min + 0.5 * scene.bounds.size,
            levels: cascades.len(),
            cascades,
            scale,
            build_ms,
            opts,
            scene_key: scene.key.to_string(),
            diag: scene.bounds.size.length(),
            exposure: scene.exposure,
            load: 0,
        }
    }
}

#[derive(Component)]
struct OutputNode;
#[derive(Component)]
struct HudText;

pub struct ViewerPlugin {
    pub frame: SharedFrame,
    pub perf: SharedPerf,
}

#[derive(Resource, Clone)]
struct PerfRes(SharedPerf);

impl Plugin for ViewerPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(FrameTimeDiagnosticsPlugin::default())
            .insert_resource(self.frame.clone())
            .insert_resource(PerfRes(self.perf.clone()))
            .add_systems(Startup, setup)
            // the main world's CPU time (perf.rs)
            .add_systems(First, (|p: Res<PerfRes>| crate::perf::main_start(&p.0)).before(bevy::time::TimeSystems))
            .add_systems(Last, |p: Res<PerfRes>| crate::perf::main_end(&p.0))
            // while a scene is loaded (loader.rs installs and removes its ViewerConfig and Controls)
            .add_systems(
                Update,
                (apply_queued, keys, orbit, fly_orb, bench_frame, (resize_output, publish_state, ghost_test).chain(), hud, auto_shot)
                    .chain()
                    .run_if(resource_exists::<ViewerConfig>),
            )
            .add_systems(PostUpdate, finish_frame.after(crate::gltf_anim::AnimPoses).run_if(resource_exists::<ViewerConfig>));
    }
}

fn setup(mut commands: Commands, cfg: Res<ViewerConfig>) {
    if let Some(secs) = cfg.opts.bench {
        commands.insert_resource(Bench::new(secs, &cfg.opts.bench_path));
    }
    // it only shows the output image and text: nothing to antialias. The UI's camera by name: Bevy's own choice counts
    // the inactive cameras of an animated glTF scene (gltf_anim.rs), and a UI on one of those is never drawn
    commands.spawn((Camera2d, Msaa::Off, IsDefaultUiCamera));
    commands.spawn((
        OutputNode,
        ImageNode::default(),
        Node { position_type: PositionType::Absolute, width: percent(100), height: percent(100), ..default() },
    ));
    commands.spawn((
        HudText,
        Text::new(""),
        TextFont { font_size: 13.0.into(), ..default() },
        TextColor(Color::srgb(0.87, 0.87, 0.87)),
        BackgroundColor(Color::srgba(0.08, 0.08, 0.08, 0.85)),
        Node { position_type: PositionType::Absolute, top: px(10), left: px(10), padding: UiRect::all(px(10)), ..default() },
    ));
}

impl Controls {
    /// Primary visibility (FrameState::primary).
    fn primary(&self, cfg: &ViewerConfig) -> u32 {
        if self.primary_sdf { 1 } else if cfg.raster { 2 } else { 0 }
    }
    fn rainbow(&self) -> bool {
        self.rainbow.unwrap_or_else(|| !crate::render::HEADLESS.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// A frame's settings that choose the view's pipelines (ViewPasses::select_pipeline).
    #[cfg(target_arch = "wasm32")]
    pub fn frame_key(&self, cfg: &ViewerConfig) -> FrameState {
        FrameState { debug: self.debug, refl: self.refl, primary: self.primary(cfg), taa: self.taa, motion_blur: self.motion_blur, ..Default::default() }
    }

    /// A scene's initial controls: its camera and exposure, with the command line's overrides.
    pub fn new(cfg: &ViewerConfig) -> Self {
        ROOM.store(0, std::sync::atomic::Ordering::Relaxed);
        let mut c = cfg.camera;
        if let Some(eye) = c.eye {
            let d = eye - c.target;
            c.dist = d.length().max(1e-3);
            c.yaw = d.x.atan2(d.z);
            c.pitch = (d.y / c.dist).clamp(-1.0, 1.0).asin();
        }
        let o = &cfg.opts;
        let (yaw, pitch, dist) = (o.yaw.unwrap_or(c.yaw), o.pitch.unwrap_or(c.pitch), o.dist.unwrap_or(c.dist));
        // fly camera unless `--cam orbit`; both start from the scene's eye and direction
        let fly = o.cam.as_deref() != Some("orbit");
        Controls {
            light_on: o.light.unwrap_or(true),
            bounce: o.bounce.unwrap_or(true),
            temporal: o.temporal.unwrap_or(0.0),
            direct: true,
            skip: 0,
            gi: true,
            textures: true,
            expo: cfg.exposure,
            yfov: cfg.camera.yfov,
            flare: true,
            flare_i: 1.0,
            flare_blades: 3,
            flare_fireflies: false,
            taa: true,
            motion_blur: !crate::render::HEADLESS.load(std::sync::atomic::Ordering::Relaxed),
            full_res: false,
            taa_show: false,
            rainbow: None,
            sway: 0.0,
            probes: o.probes.unwrap_or(-1),
            probe_age: false,
            debug: o.debug.unwrap_or(0),
            refl: if o.no_refl { 0 } else { 2 },
            near: o.near.unwrap_or(1),
            near_rays: o.near_rays.unwrap_or(4),
            near_detail: CONTACT_DETAIL[0].1,
            history: true,
            primary_sdf: o.primary_sdf,
            lod: o.lod.unwrap_or(true),
            lod_px: o.lod_px.unwrap_or(PROBE_PX),
            lod_vis: o.lod_vis.unwrap_or(true),
            lod_hit_c0: o.lod_hit_c0,
            gi_work: crate::solver::GI_QUALITY[0].1,
            clip_mb: None,
            shadow_q: (SHADOW_QUALITY[0].1, SHADOW_QUALITY[0].2, SHADOW_QUALITY[0].3, SHADOW_QUALITY[0].4),
            movers: o.movers.unwrap_or(true),
            mover_contact: o.mover_contact.unwrap_or(0.0),
            freeze: false,
            hud: !cfg!(target_arch = "wasm32"), // web: the page shows its own HUD
            view: o.view.unwrap_or(0),
            diff_abs: o.diff_abs,
            diff_scale: o.diff_scale.unwrap_or(0.25),
            split: o.split.unwrap_or(0.5),
            split_drag: false,
            time_frozen: o.freeze_time,
            fly,
            walk: starts_on_foot(cfg),
            walker: crate::walk::Walker::placed(),
            target: c.target,
            pivot: cfg.pivot,
            centre: cfg.pivot,
            eye: c.target + dir_of(yaw, pitch) * dist,
            speed: (cfg.diag / 12.0).max(0.5),
            sticks: [0.0; 4],
            mouse_look: false,
            yaw,
            pitch,
            dist,
            max_dist: c.max_dist.unwrap_or((dist * 1.05).max(0.5)),
            turning: Vec2::ZERO,
            moving: Vec3::ZERO,
            drag: None,
            orbs: vec![],
            shots: 0,
            cuts: 0,
            last_time: 0.0,
            start: true,
        }
    }
}

fn keys(
    mut commands: Commands,
    kb: Res<ButtonInput<KeyCode>>,
    mut c: ResMut<Controls>,
    cfg: Res<ViewerConfig>,
    mut exit: MessageWriter<AppExit>,
) {
    // Scripted runs ignore stray keystrokes. The web page has no setting keys: its panel holds every setting, and
    // keys there only move the fly camera (orbit()).
    if cfg.opts.shot.is_some() || cfg.opts.bench.is_some() || cfg!(target_arch = "wasm32") {
        return;
    }
    if kb.just_pressed(KeyCode::KeyT) {
        c.history = !c.history;
    }
    if kb.just_pressed(KeyCode::KeyB) {
        c.bounce = !c.bounce;
    }
    if kb.just_pressed(KeyCode::KeyL) {
        c.light_on = !c.light_on;
    }
    if kb.just_pressed(KeyCode::KeyD) && !c.fly {
        c.direct = !c.direct; // in fly mode D moves right (WASD)
    }
    if kb.just_pressed(KeyCode::KeyA) && !c.fly {
        c.taa = !c.taa; // in fly mode A moves left (WASD)
    }
    if kb.just_pressed(KeyCode::KeyV) {
        c.gi = !c.gi;
    }
    if kb.just_pressed(KeyCode::KeyC) {
        let fly = !c.fly;
        c.set_fly(fly);
    }
    if kb.just_pressed(KeyCode::KeyX) {
        c.view = (c.view + 1) % crate::reference::VIEWS.len() as u32;
    }
    if kb.just_pressed(KeyCode::KeyY) {
        c.diff_abs = !c.diff_abs;
    }
    if kb.just_pressed(KeyCode::Comma) {
        c.diff_scale = (c.diff_scale - 0.05).max(0.05);
    }
    if kb.just_pressed(KeyCode::Period) {
        c.diff_scale = (c.diff_scale + 0.05).min(2.0);
    }
    if kb.just_pressed(KeyCode::KeyZ) {
        c.time_frozen = match c.time_frozen { Some(_) => None, None => Some(c.last_time.round()) };
    }
    if kb.just_pressed(KeyCode::KeyF) {
        c.freeze = !c.freeze;
    }
    if kb.just_pressed(KeyCode::KeyH) {
        c.hud = !c.hud;
    }
    if kb.just_pressed(KeyCode::KeyG) {
        c.debug = (c.debug + 1) % DEBUG_VIEWS.len() as u32;
    }
    if kb.just_pressed(KeyCode::KeyR) {
        c.refl = (c.refl.min(2) + 2) % 3;
    }
    if kb.just_pressed(KeyCode::KeyN) {
        c.near = (c.near + 1) % 3;
    }
    if kb.just_pressed(KeyCode::KeyM) {
        c.near_rays = if c.near_rays >= 16 { 1 } else { c.near_rays * 2 };
    }
    if kb.just_pressed(KeyCode::KeyK) {
        c.primary_sdf = !c.primary_sdf;
    }
    if kb.just_pressed(KeyCode::KeyU) {
        c.movers = !c.movers;
    }
    if kb.just_pressed(KeyCode::KeyO) {
        c.lod = !c.lod;
    }
    if kb.just_pressed(KeyCode::KeyI) {
        let n = crate::scenes::camera_presets().len().max(1);
        apply_room(&mut c, (ROOM.load(std::sync::atomic::Ordering::Relaxed) + 1) % n);
    }
    if kb.just_pressed(KeyCode::KeyP) {
        if kb.pressed(KeyCode::ShiftLeft) || kb.pressed(KeyCode::ShiftRight) {
            c.probe_age = !c.probe_age;
            if c.probe_age && c.probes < 0 {
                c.probes = 0;
            }
        } else {
            c.probes = if c.probes + 1 >= cfg.levels as i32 { -1 } else { c.probes + 1 };
        }
    }
    let digits = [KeyCode::Digit1, KeyCode::Digit2, KeyCode::Digit3, KeyCode::Digit4, KeyCode::Digit5, KeyCode::Digit6];
    for (i, k) in digits.iter().enumerate() {
        if kb.just_pressed(*k) && i < cfg.levels {
            c.probes = if c.probes == i as i32 { -1 } else { i as i32 };
        }
    }
    if kb.just_pressed(KeyCode::Digit0) || kb.just_pressed(KeyCode::Backquote) {
        c.probes = -1;
    }
    if kb.pressed(KeyCode::BracketRight) || kb.pressed(KeyCode::Equal) {
        c.expo = (c.expo + 0.02).min(4.0);
    }
    if kb.pressed(KeyCode::BracketLeft) || kb.pressed(KeyCode::Minus) {
        c.expo = (c.expo - 0.02).max(0.2);
    }
    if kb.just_pressed(KeyCode::F12) {
        let path = format!("shot-{}.png", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs());
        info!("saving {path}");
        commands.spawn(Screenshot::primary_window()).observe(save_to_disk(path));
    }
    if kb.just_pressed(KeyCode::Escape) {
        // the first one frees a captured mouse
        if !std::mem::take(&mut c.mouse_look) {
            exit.write(AppExit::Success);
        }
    }
}

/// The camera follows its input within a few of these times (s): the view its turns, the eye its velocity.
const TURN_EASE: f32 = 0.035;
const MOVE_EASE: f32 = 0.07;

impl Controls {
    /// Turns the view by this frame's part of what the input asked for; the last
    /// thousandth of a degree at once, so that it comes to rest.
    fn ease_turn(&mut self, dt: f32) {
        let left = self.turning * (-dt / TURN_EASE).exp();
        let left = if left.length_squared() < 4e-10 { Vec2::ZERO } else { left };
        let d = self.turning - left;
        self.turning = left;
        if d == Vec2::ZERO {
            return;
        }
        if self.fly {
            self.yaw += d.x;
            self.pitch = (self.pitch + d.y).clamp(-1.5, 1.5);
        } else {
            self.turn(d.x, d.y);
        }
    }

    /// Shoots a glowing ball along the view, in place of the oldest if there are MAX_ORBS.
    fn shoot(&mut self, cfg: &ViewerConfig) {
        let (eye, _, up, fw) = self.basis();
        self.shots = self.shots.wrapping_add(1);
        if self.orbs.len() >= crate::orb::MAX_ORBS {
            self.orbs.remove(0);
        }
        self.orbs.push(crate::orb::Orb::shoot(self.shots, eye, fw, up, cfg.exposure));
    }

    /// The eye's velocity this frame, on its way to `v`; at rest once it is a thousandth of `full`.
    fn ease_move(&mut self, v: Vec3, full: f32, dt: f32) -> Vec3 {
        let m = v + (self.moving - v) * (-dt / MOVE_EASE).exp();
        self.moving = if (m - v).length() < 1e-3 * full { v } else { m };
        self.moving
    }
}

/// The walking camera's speed (m/s), 2.5 times that with shift.
const WALK_SPEED: f32 = 1.8;
/// The captured mouse's turn (radians per pixel moved).
const MOUSE_TURN: f32 = 0.0025;

/// The glowing balls' next stretch.
fn fly_orb(mut c: ResMut<Controls>, time: Res<Time>) {
    if c.orbs.is_empty() {
        return;
    }
    // (scripted runs: a fixed frame rate)
    let dt = if crate::render::HEADLESS.load(std::sync::atomic::Ordering::Relaxed) { 1.0 / 60.0 } else { time.delta_secs().min(0.1) };
    let field = crate::walk::FIELD.lock().unwrap().clone();
    c.orbs = c.orbs.iter().filter_map(|o| o.step(field.as_deref(), dt)).collect();
}

fn orbit(
    mut c: ResMut<Controls>,
    cfg: Res<ViewerConfig>,
    buttons: Res<ButtonInput<MouseButton>>,
    kb: Res<ButtonInput<KeyCode>>,
    scroll: Res<AccumulatedMouseScroll>,
    motion: Res<AccumulatedMouseMotion>,
    touches: Res<Touches>,
    time: Res<Time>,
    mut window: Option<Single<(&Window, &mut CursorOptions)>>,
    mut could_look: Local<bool>,
) {
    if cfg.opts.shot.is_some() || cfg.opts.bench.is_some() {
        return;
    }
    // Natively the mouse is captured on starting to walk or coming back to the window, and again by a click once Escape
    // has freed it.
    if let (Some(w), false) = (&mut window, cfg!(target_arch = "wasm32")) {
        let (w, cursor) = &mut **w;
        let can = c.fly && c.walk && w.focused;
        // (the click that captures it doesn't shoot; on the page, web/app.js tells them apart)
        if can && c.mouse_look && buttons.just_pressed(MouseButton::Left) {
            c.shoot(&cfg);
        }
        c.mouse_look = can && (c.mouse_look || !*could_look || buttons.just_pressed(MouseButton::Left));
        *could_look = can;
        let grab = if c.mouse_look { CursorGrabMode::Locked } else { CursorGrabMode::None };
        if cursor.grab_mode != grab {
            cursor.grab_mode = grab;
            cursor.visible = !c.mouse_look;
        }
    }
    let looking = c.mouse_look && c.fly && c.walk;
    if looking {
        c.turning += Vec2::new(-motion.delta.x, motion.delta.y) * MOUSE_TURN;
    }
    let (cursor, win_w) = window.map_or((None, headless_res().x as f32), |w| (w.0.cursor_position(), w.0.width()));
    let mut fingers: Vec<_> = touches.iter().collect();
    fingers.sort_unstable_by_key(|t| t.id());
    // one finger drags as the mouse does
    let finger = if let [t] = fingers[..] { Some(t) } else { None };
    let (at, held, down, reach) = match finger {
        Some(t) => (Some(t.position()), true, touches.just_pressed(t.id()), 24.0),
        None => (cursor, !looking && buttons.pressed(MouseButton::Left), !looking && buttons.just_pressed(MouseButton::Left), 8.0),
    };
    // split view: drag the divider (within `reach` px of it)
    if down && c.view == 2 && at.is_some_and(|p| (p.x - c.split * win_w).abs() < reach) {
        c.split_drag = true;
    }
    if !held {
        c.split_drag = false;
    }
    if c.split_drag {
        if let Some(p) = at {
            c.split = (p.x / win_w).clamp(0.0, 1.0);
        }
        c.drag = None;
    } else if held {
        // a finger's own movement: another one may have dragged before it
        let d = finger.map(|t| t.delta()).or_else(|| Some(at? - c.drag?));
        if let Some(d) = d.filter(|d| *d != Vec2::ZERO) {
            c.turning += Vec2::new(-d.x, d.y) * 0.005;
        }
        c.drag = if finger.is_some() { None } else { at };
    } else {
        c.drag = None;
    }
    // two fingers zoom the orbit by their pinch
    if let ([a, b, ..], false) = (&fingers[..], c.fly) {
        let (was, now) = (a.previous_position().distance(b.previous_position()), a.position().distance(b.position()));
        if was > 1.0 && now > 1.0 && was != now {
            c.refocus();
            // in proportion to the distance, but near the target (the eye may start there) to the room's size
            let step = (now / was).ln() * c.dist.max(0.25 * c.max_dist);
            c.dist = (c.dist - step).clamp(0.2, c.max_dist);
        }
    }
    // the page's thumbsticks (setting sticks): the left one flies, from orbit too, the right one turns the view; both
    // finer near their centre
    let [mx, my, lx, ly] = c.sticks;
    let dt = time.delta_secs().min(0.1);
    let (go, look) = [Vec2::new(mx, my), Vec2::new(lx, ly)].map(|v| v.clamp_length_max(1.0) * v.length().min(1.0)).into();
    if go != Vec2::ZERO || look != Vec2::ZERO {
        if go != Vec2::ZERO {
            c.set_fly(true);
        }
        c.turning += look * Vec2::new(-2.4, 1.6) * dt;
    }
    c.ease_turn(dt);
    if c.fly && c.walk {
        let on = |k: KeyCode| kb.pressed(k) as i32 as f32;
        let keys = Vec2::new(on(KeyCode::KeyD) - on(KeyCode::KeyA), on(KeyCode::KeyW) - on(KeyCode::KeyS)).normalize_or_zero();
        let run = if kb.pressed(KeyCode::ShiftLeft) || kb.pressed(KeyCode::ShiftRight) { 2.5 } else { 1.0 };
        let v = (keys * run + Vec2::new(go.x, -go.y) * 1.5).clamp_length_max(2.5) * WALK_SPEED;
        // ahead and to the right, level
        let (s, k) = c.yaw.sin_cos();
        let v = Vec2::new(-s, -k) * v.y + Vec2::new(k, -s) * v.x;
        let v = c.ease_move(Vec3::new(v.x, 0.0, v.y), WALK_SPEED, dt);
        let v = Vec2::new(v.x, v.z);
        let (eye, jump) = (c.eye, kb.just_pressed(KeyCode::Space));
        let field = crate::walk::FIELD.lock().unwrap().clone();
        c.eye = match field {
            Some(f) => c.walker.step(&*f, eye, v, jump, dt),
            None => eye + Vec3::new(v.x, 0.0, v.y) * dt,
        };
        return;
    }
    // fly: WASD, Q/E (or space) down/up, shift = 4x
    if c.fly {
        const STICK: f32 = 1.5; // times the set speed at full push
        let (_, r, _, f) = c.basis();
        let mut m = Vec3::ZERO;
        if kb.pressed(KeyCode::KeyW) { m += f; }
        if kb.pressed(KeyCode::KeyS) { m -= f; }
        if kb.pressed(KeyCode::KeyD) { m += r; }
        if kb.pressed(KeyCode::KeyA) { m -= r; }
        if kb.pressed(KeyCode::KeyE) || kb.pressed(KeyCode::Space) { m.y += 1.0; }
        if kb.pressed(KeyCode::KeyQ) { m.y -= 1.0; }
        let boost = if kb.pressed(KeyCode::ShiftLeft) || kb.pressed(KeyCode::ShiftRight) { 4.0 } else { 1.0 };
        let v = (m.normalize_or_zero() * boost + (r * go.x - f * go.y) * STICK) * c.speed;
        let full = c.speed;
        let step = c.ease_move(v, full, dt) * dt;
        c.eye += step;
    }
    // zoom: dist += deltaY * 0.001 with ~100 px per wheel notch; deltaY > 0 = scroll down = move out.
    let dy = match scroll.unit {
        MouseScrollUnit::Line => scroll.delta.y * 100.0,
        MouseScrollUnit::Pixel => scroll.delta.y,
    };
    if dy != 0.0 {
        if c.fly {
            c.speed = (c.speed * (dy * 0.001).exp()).clamp(0.05, 500.0);
        } else {
            c.refocus();
            let max = c.max_dist;
            c.dist = (c.dist - dy * 0.001).clamp(0.2, max);
        }
    }
}

/// window size (logical px) of interactive runs; headless runs render at this size unless `--headless-res` set one
pub static HEADLESS_RES_SET: std::sync::OnceLock<UVec2> = std::sync::OnceLock::new();
/// Target probe footprint (px): a level is read out to the distance where its spacing projects to this many pixels
/// (the camera-distance LOD), and a ring stack's selection box reaches that distance for its base spacing.
pub const PROBE_PX: f32 = 6.0;

/// Ring selection half-extent in base cells (rings.rs): the distance, in base spacings, at which a spacing projects to
/// `px` pixels on an output of `h` pixels' height with vertical field of view `yfov`.
pub fn ring_k(px: f32, h: f32, yfov: f32) -> f32 {
    h / (px * 2.0 * (yfov * 0.5).tan())
}

pub fn headless_res() -> UVec2 {
    *HEADLESS_RES_SET.get().unwrap_or(&UVec2::new(1280, 800))
}

fn resize_output(
    window: Option<Single<&Window>>,
    cfg: Res<ViewerConfig>,
    c: Res<Controls>,
    shared: Res<SharedFrame>,
    mut images: ResMut<Assets<Image>>,
    mut node: Single<&mut ImageNode, With<OutputNode>>,
) {
    let dense = window.as_ref().map_or(1.0, |w| w.scale_factor()).max(1.0);
    let size = window.map_or(headless_res().as_vec2(), |w| Vec2::new(w.width(), w.height()));
    let density = if c.full_res { dense } else { 1.0 };
    let res = (size * cfg.scale * density).round().as_uvec2().max(UVec2::ONE);
    let mut f = shared.0.lock().unwrap();
    f.density = density;
    if f.res == res && f.image.is_some() {
        return;
    }
    let mut image = Image::new_target_texture(res.x, res.y, TextureFormat::Rgba16Float, None);
    image.asset_usage = RenderAssetUsages::RENDER_WORLD;
    image.texture_descriptor.usage = TextureUsages::COPY_DST | TextureUsages::COPY_SRC | TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING;
    let h = images.add(image);
    if let Some(old) = f.image.replace(h.clone()) {
        images.remove(&old);
    }
    f.res = res;
    node.image = h;
}

/// Once the animation has posed this update's frame (gltf_anim.rs): the scene's uniforms (lights on movers included)
/// from the frame's time and mover poses, and an animated glTF camera's view when its preset is the current one
/// (unless the benchmark path drives the camera).
fn finish_frame(cfg: Res<ViewerConfig>, shared: Res<SharedFrame>, bench: Option<Res<Bench>>, mut steps: Local<crate::state::Steps>, mut jumps: Local<u32>) {
    let mut f = shared.0.lock().unwrap();
    f.scene = (cfg.scene_bind)(&f.scene_time());
    // the animated camera's preset is the current one
    let current = crate::scenes::camera_presets().get(ROOM.load(std::sync::atomic::Ordering::Relaxed)).map(|r| r.0);
    if let Some((p, r)) = f.anim_camera.filter(|_| current.is_some() && current == crate::scenes::gltf_scene::animated_camera().as_deref()) {
        if !bench.is_some_and(|b| b.run_ms > -WARM_MS) {
            (f.eye, f.rt, f.up, f.fw) = (p, r * Vec3::X, r * Vec3::Y, r * -Vec3::Z);
            *jumps = jumps.wrapping_add(steps.jumps(p, f.loops) as u32);
        }
    }
    f.cuts = f.cuts.wrapping_add(*jumps);
    let orbs = f.orbs;
    crate::orb::light(&mut f.scene.lights, &orbs);
}

/// Seconds the rainbow wall takes for all the hues.
const RAINBOW_S: f64 = 12.0;
/// An LED wall: its dark panel's albedo, and the brightest channel of its light in units of the scene's exposure.
const RAINBOW_ALB: f32 = 0.03;
const RAINBOW_GLOW: f32 = 3.0;

/// The fully saturated colour of hue `t` (in turns, from red).
fn rainbow(t: f64) -> [f32; 3] {
    let h = t.rem_euclid(1.0) as f32 * 6.0;
    // the hue circle in sRGB, where its steps look even
    [0.0, 4.0, 2.0].map(|k| (((h + k) % 6.0 - 3.0).abs() - 1.0).clamp(0.0, 1.0).powf(2.2))
}

fn publish_state(time: Res<Time>, mut c: ResMut<Controls>, cfg: Res<ViewerConfig>, shared: Res<SharedFrame>, bench: Option<Res<Bench>>, mut frames: Local<u32>) {
    c.last_time = time.elapsed_secs_f64() * 1000.0;
    let mut time_ms = c.time_frozen.unwrap_or(c.last_time);
    if let Some(b) = &bench {
        // deterministic animation time (or the frozen time: a still scene) and camera path
        time_ms = c.time_frozen.unwrap_or(b.run_ms.max(0.0));
    }
    // a glTF scene's animated camera, when it is the current preset, takes the camera node's pose instead (finish_frame)
    let (eye, rt, up, fw) = match &bench {
        Some(b) if b.run_ms > -WARM_MS => b.basis,
        _ if c.sway > 0.0 => {
            let w = std::f32::consts::TAU * (c.last_time / 1e3 / c.sway as f64).fract() as f32;
            let (eye, r, _, _) = c.basis();
            let d = -dir_of(c.yaw + SWAY_TURN * w.sin(), c.pitch);
            let rt = d.cross(Vec3::Y).normalize();
            (eye + r * SWAY_SLIDE * (2.0 * w).sin(), rt, rt.cross(d), d)
        }
        _ => c.basis(),
    };
    let mut f = shared.0.lock().unwrap();
    f.bench = match &bench { None => 0, Some(b) if b.measuring => 2, Some(_) => 1 };
    f.time_ms = time_ms;
    // (the reference paces itself by its own)
    f.timed = c.hud || cfg.headless || c.view != 0 || crate::perf::TIMED.load(std::sync::atomic::Ordering::Relaxed);
    *frames += 1;
    let scripted = crate::render::HEADLESS.load(std::sync::atomic::Ordering::Relaxed) && !crate::render::TIMING.load(std::sync::atomic::Ordering::Relaxed);
    f.now = if scripted { *frames as f32 / 60.0 } else { (c.last_time / 1e3) as f32 };
    f.light_on = c.light_on;
    f.bounce = c.bounce;
    f.temporal = if c.history { c.temporal } else { 0.0 };
    f.direct = c.direct;
    f.skip = c.skip;
    f.gi = c.gi;
    f.textures = c.textures;
    f.expo = c.expo;
    f.flare = c.flare;
    f.flare_i = c.flare_i;
    f.flare_blades = c.flare_blades;
    f.flare_fireflies = c.flare_fireflies;
    f.taa = c.taa;
    f.motion_blur = c.motion_blur;
    f.cuts = c.cuts;
    f.orbs = std::array::from_fn(|i| c.orbs.get(i).map(|o| o.shown()));
    f.taa_show = c.taa_show;
    f.paint = crate::scenes::gltf_scene::rainbow_wall().filter(|_| c.rainbow()).map(|id| {
        let hue = rainbow(time_ms / 1e3 / RAINBOW_S);
        (id, [RAINBOW_ALB; 3], hue.map(|x| RAINBOW_GLOW / cfg.exposure * x))
    });
    f.probes = c.probes;
    f.probe_age = c.probe_age;
    f.debug = c.debug;
    f.refl = c.refl;
    f.near = c.near;
    f.near_rays = c.near_rays;
    f.near_detail = c.near_detail;
    f.near_dist = 1.0;
    f.near_lv = 1;
    f.primary = c.primary(&cfg);
    f.lod = c.lod;
    f.lod_vis = c.lod_vis;
    f.lod_hit_c0 = c.lod_hit_c0;
    f.gi_work = c.gi_work;
    f.clip_mb = c.clip_mb;
    f.shadow_q = c.shadow_q;
    f.movers = c.movers;
    f.mover_contact = c.mover_contact;
    f.freeze = c.freeze;
    f.view = if bench.is_some() { 0 } else { c.view };
    f.diff_abs = c.diff_abs;
    f.diff_scale = c.diff_scale;
    f.split = c.split;
    f.eye = eye;
    f.rt = rt;
    f.up = up;
    f.fw = fw;
    f.tan_h = (c.yfov * 0.5).tan();
    // a pixel subtends 2·tan_h / height at unit distance
    // (in the page's pixels: a dense screen's own pixels make the picture sharper, not the probes finer)
    f.lod_r = cfg.s0 * f.res.y.max(1) as f32 / f.density.max(1.0) / (c.lod_px * 2.0 * f.tan_h);
    let lvl = c.probes.clamp(0, 4) as usize;
    f.overlay_size = PROBE_SIZES[lvl] * cfg.scale;
    f.overlay_col = Vec3::from_array(PROBE_COLORS[lvl]);
}

/// seconds between updates of the HUD and of the page's snapshot (the page polls as often, web/app.js)
const HUD_S: f64 = 0.25;

fn hud(
    c: Res<Controls>,
    cfg: Res<ViewerConfig>,
    perf: Res<PerfRes>,
    shared: Res<SharedFrame>,
    slot: Res<crate::loader::SceneSlot>,
    diags: Res<DiagnosticsStore>,
    mut text: Single<(&mut Text, &mut Visibility), With<HudText>>,
    mut last: Local<Option<bevy::platform::time::Instant>>,
) {
    text.1.set_if_neq(if c.hud { Visibility::Inherited } else { Visibility::Hidden });
    // the snapshot and the text a few times a second (writing and laying out the text costs more than the rest of the
    // app's update)
    if last.is_some_and(|t| t.elapsed().as_secs_f64() < HUD_S) {
        return;
    }
    *last = Some(bevy::platform::time::Instant::now());
    {
        // UI snapshot for the web page (controls + stats)
        let fps = diags.get(&FrameTimeDiagnosticsPlugin::FPS).and_then(|d| d.smoothed()).unwrap_or(0.0);
        let ft = diags.get(&FrameTimeDiagnosticsPlugin::FRAME_TIME).and_then(|d| d.smoothed()).unwrap_or(0.0);
        let res = shared.0.lock().unwrap().res;
        let lit = crate::render::LIT.load(std::sync::atomic::Ordering::Relaxed) == slot.0.lock().unwrap().scene;
        *UI_STATE.lock().unwrap() = ui_snapshot(&c, &cfg, &perf.0.lock().unwrap(), lit, res, fps, ft).to_string();
    }
    if !c.hud {
        return;
    }
    let on = |b: bool| if b { "on " } else { "off" };
    let res = shared.0.lock().unwrap().res;
    let mut s = format!("{}  {}x{}\n", cfg.scene_name, res.x, res.y);
    if let Some(e) = crate::shaders::error() {
        s += &format!("SHADER ERROR (last good pipeline kept; details in the terminal)\n{e}\n\n");
    }
    s += &format!(
        "[T] temporal {} (blend {:.2})  [B] bounce {}\n[L] light {}  [D] direct {}  [V] GI {}  [F] freeze {}  [R] refl {}\n[N] near {}  [M] {} rays  [K] primary {}\n[O] LOD {} {:.1} px  [U] mover probes {}\n[G] view {}  [C] cam {}  [Z] time {}\n[X] {} [Y] diff {} [,/.] {:.2}\n[P/1-{}] probes {}  [ / ] expo {:.2}  [H] hud\n",
        on(c.history),
        c.temporal,
        on(c.bounce),
        on(c.light_on),
        on(c.direct),
        on(c.gi),
        on(c.freeze),
        REFL_STEPS[c.refl as usize],
        ["probes only", "pixel trace", "SDF AO"][c.near as usize],
        c.near_rays,
        if c.primary_sdf { "sdf" } else if cfg.raster { "raster" } else { "exact" },
        on(c.lod),
        c.lod_px,
        on(c.movers),
        DEBUG_VIEWS.get(c.debug as usize).copied().unwrap_or("raw"),
        if c.fly && c.walk { "walk (WASD, space jumps, shift runs)" } else if c.fly { "fly (WASD QE, wheel speed)" } else { "orbit" },
        if c.time_frozen.is_some() { "frozen" } else { "running" },
        crate::reference::VIEWS[c.view as usize],
        if c.diff_abs { "abs" } else { "rel" },
        c.diff_scale,
        cfg.levels,
        if c.probes < 0 { "none".to_string() } else { format!("c{}", c.probes) },
        c.expo
    );
    if let Some(r) = crate::scenes::camera_presets().get(ROOM.load(std::sync::atomic::Ordering::Relaxed)) {
        s += &format!("[I] room {}\n", r.0);
    }
    s += "\ncasc  spacing  dirs    probes       rays\n";
    let mut total_rays = 0u64;
    for (i, ci) in cfg.cascades.iter().enumerate() {
        let rays = ci.n as u64 * (ci.r * ci.r) as u64;
        // (a level's slots are every stack's)
        total_rays += if ci.level { rays } else { 0 };
        s += &format!("{i:>4}  {:>7.4}  {:>4}  {:>8}  {:>9}\n", ci.s, ci.r * ci.r, ci.n, rays);
    }
    s += &format!("total rays/update {total_rays}   probe build {:.0} ms\n", cfg.build_ms);
    let fps = diags.get(&FrameTimeDiagnosticsPlugin::FPS).and_then(|d| d.smoothed()).unwrap_or(0.0);
    let ft = diags.get(&FrameTimeDiagnosticsPlugin::FRAME_TIME).and_then(|d| d.smoothed()).unwrap_or(0.0);
    s += &format!("\nfps {fps:.0}  frame {ft:.2} ms (CPU-side)\n");
    let p = perf.0.lock().unwrap();
    if c.view != 0 {
        s += &format!("reference: {} spp ({}x{}, {} paths/frame)", p.ref_samples, p.ref_res[0], p.ref_res[1], p.ref_paths);
        if c.time_frozen.is_none() && c.light_on {
            s += "  (Z freezes time to converge with moving objects)";
        }
        s += "\n";
        if let Some(e) = p.ref_err {
            s += &format!("error vs reference ({} spp): relL1 {:.4}  MRE {:.4}  MAE {:.4}  RMSE {:.4}  gradL1 {:.4}  ratio {:.3}\n", e[4], e[0], e[1], e[2], e[3], e[5], e[6]);
        }
    }
    if c.fly {
        s += &format!("fly speed {:.2} m/s\n", c.speed);
    }
    if !p.supported {
        s += "GPU timestamps not supported on this adapter\n";
    } else {
        s += "GPU ms per pass:\n";
        for ((_, label), ms) in &p.passes {
            s += &format!("  {label:<12} {ms:>7.3}\n");
        }
        s += &format!("  {:<12} {:>7.3}\n", "total", p.total_ms);
    }
    text.0 .0 = s;
}

/// The perf table a scripted run prints: GPU total and per-pass ms, and the error against the reference when it runs.
/// The machine's state over the run's GPU slots, the worst of them (gpuq's grant conditions): `NOT COMPARABLE` when
/// the load was above the CPU count or the Mac ran on battery, as timings taken then don't compare with others.
fn run_conditions() -> String {
    #[cfg(not(target_arch = "wasm32"))]
    return crate::gpuq::run_conditions().map_or("unknown (no gpuq grant recorded them)".into(), |c| c.describe());
    #[cfg(target_arch = "wasm32")]
    return "unknown (browser)".into();
}

fn print_perf(cfg: &ViewerConfig, perf: &PerfRes, shared: &SharedFrame, diags: &DiagnosticsStore) {
    let res = shared.0.lock().unwrap().res;
    let fps = diags.get(&FrameTimeDiagnosticsPlugin::FPS).and_then(|d| d.smoothed()).unwrap_or(0.0);
    let p = perf.0.lock().unwrap();
    println!("PERF {} {}x{} fps {:.1} gpu_total_ms {:.3} gpu_span_ms {:.3} gpu_frame_ms {:.3}", cfg.scene_name, res.x, res.y, fps, p.total_ms, p.span_ms, p.frame_ms);
    if crate::render::TIMING.load(std::sync::atomic::Ordering::Relaxed) {
        println!("PERF pacing: live (--timing), one frame in flight");
    } else if cfg.headless {
        println!("PERF pacing: the CPU waits for each frame's GPU work (fps is CPU + GPU time in series; --timing paces as the live app)");
    }
    if crate::gpu_util::perf_serial() {
        println!("PERF mode serial: each timed pass ran alone (PERF_SERIAL)");
    } else {
        println!("PERF mode pipelined: passes that share no resource may overlap, and each one's time then includes the other's (PERF_SERIAL=1 runs them one at a time)");
    }
    println!("PERF conditions: {}", run_conditions());
    if std::env::var_os("PERF_TRACE").is_some() {
        for (l, a, b) in &p.trace {
            println!("TRACE  {l:<16} {a:>8.3} {b:>8.3}");
        }
    }
    // PERF_TRACE, --timing: every pass and CPU section over the run's second half (its first is the solution's
    // convergence), or a shot script's step (a pass occurring twice in a frame: #1)
    let stats = p.run_stats(if cfg.opts.shot.as_ref().is_some_and(|s| s.ends_with(".shots")) { 0.0 } else { 0.5 });
    if stats.is_empty() {
        for ((_, label), ms) in &p.passes {
            println!("PERF   {label:<12} {ms:>8.3} ms");
        }
        for (label, ms) in &p.cpu {
            println!("PERF cpu  {label:<12} {ms:>8.3} ms");
        }
    }
    for s in &stats {
        let l = if s.nth > 0 { format!("{} #{}", s.label, s.nth) } else { s.label.clone() };
        println!("PERF   {l:<20} mean {:>8.3} ms  p95 {:>8.3} ms  worst {:>8.3} ms  frames {}", s.mean, s.p95, s.worst, s.frames);
    }
    if let Some(e) = p.ref_err {
        println!("PERF reference {} spp ({}x{}): relL1 {:.4} MRE {:.4} MAE {:.4} RMSE {:.4} gradL1 {:.4} ratio {:.4} (at {} spp)", p.ref_samples, p.ref_res[0], p.ref_res[1], e[0], e[1], e[2], e[3], e[5], e[6], e[4]);
    } else if p.ref_samples > 0 {
        println!("PERF reference {} spp ({}x{})", p.ref_samples, p.ref_res[0], p.ref_res[1]);
    }
}

/// A shot script (`--shot <file>.shots`): one scene load, then a list of shots taken in order. Each line is
/// `<frames | seconds, as in 30s> <out.png | -> [key=value ...]`: apply the settings (runtime settings, as URL parameters; `REF_FILE=path`
/// loads another reference image, `STEP_MS=t` advances a frozen animation time by t in every frame the shots run from there on, so
/// that two runs show the same moments), run that many frames, save the output (`-`: none), and print `SHOT <out>` and the
/// perf table. Frames count from the previous shot, so a shot that changes only what is displayed (a debug view,
/// the reference) needs a few frames, and one that changes the solution (probes, bounce) needs it to reconverge.
#[derive(Default)]
pub struct ShotScript {
    /// (frames, seconds, output, settings); seconds 0: the frames count
    steps: Vec<(u32, f64, String, Vec<(String, String)>)>,
    i: usize,
    n: u32,
    /// when the step's frames began
    t0: Option<bevy::platform::time::Instant>,
    /// 0 = apply the step's settings, 1 = running its frames, 2 = waiting for its capture
    phase: u8,
    /// what each of a shot's frames adds to a frozen animation time, ms
    step_ms: f64,
}

fn shot_script(s: &mut ShotScript, file: &str, c: &mut Controls, cfg: &ViewerConfig, perf: &PerfRes, shared: &SharedFrame, diags: &DiagnosticsStore, exit: &mut MessageWriter<AppExit>) {
    if s.steps.is_empty() {
        let text = std::fs::read_to_string(file).unwrap_or_else(|e| panic!("--shot {file}: {e}"));
        for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
            let mut w = line.split_whitespace();
            let len = w.next().unwrap_or_default();
            let len = match len.strip_suffix('s') {
                Some(s) => s.parse().ok().map(|s| (1, s)),
                None => len.parse().ok().map(|n| (n, 0.0)),
            };
            let (frames, secs) = len.unwrap_or_else(|| panic!("{file}: '{line}' needs <frames> <out>"));
            let out = w.next().unwrap_or_else(|| panic!("{file}: '{line}' needs <frames> <out>")).to_string();
            let sets = w.map(|kv| kv.split_once('=').map(|(k, v)| (k.to_string(), v.to_string())).unwrap_or_else(|| panic!("{file}: '{kv}' is not key=value"))).collect();
            s.steps.push((frames, secs, out, sets));
        }
    }
    let Some((frames, secs, out, sets)) = s.steps.get(s.i) else {
        exit.write(AppExit::Success);
        return;
    };
    match s.phase {
        0 => {
            for (k, v) in sets {
                if k == "REF_FILE" {
                    // SAFETY: scripted run; the reference pass reads it on the render thread only after REF_RELOAD
                    unsafe { std::env::set_var("REF_FILE", v) };
                    crate::reference::REF_RELOAD.store(true, std::sync::atomic::Ordering::SeqCst);
                } else if k == "STEP_MS" {
                    s.step_ms = v.parse().unwrap_or_else(|_| panic!("{file}: STEP_MS={v}"));
                } else {
                    SETTINGS_QUEUE.lock().unwrap().push((k.clone(), v.clone()));
                }
            }
            // --timing: the step's own statistics
            if let Some(run) = perf.0.lock().unwrap().run.as_mut() {
                run.clear();
            }
            (s.n, s.phase, s.t0) = (0, 1, Some(bevy::platform::time::Instant::now()));
        }
        1 => {
            s.n += 1;
            if let (Some(t), true) = (&mut c.time_frozen, s.step_ms != 0.0) {
                *t += s.step_ms;
            }
            if s.n >= (*frames).max(1) && s.t0.is_none_or(|t| t.elapsed().as_secs_f64() >= *secs) {
                if out != "-" {
                    shared.0.lock().unwrap().capture = Some(out.clone());
                }
                (s.n, s.phase) = (0, 2);
            }
        }
        _ => {
            s.n += 1;
            let saved = out == "-" || shared.0.lock().unwrap().capture.is_none();
            if (saved && s.n >= 3) || s.n >= 300 {
                println!("SHOT {out}");
                print_perf(cfg, perf, shared, diags);
                (s.i, s.phase) = (s.i + 1, 0);
            }
        }
    }
}

/// `--shot`: after `frames` frames save a screenshot, then print the perf table and exit.
/// Scripted run: screenshot at `frames` (retried while the captured frame is blank, which happens when the
/// unfocused window hasn't been composited yet), then print the perf summary and exit.
fn auto_shot(
    mut commands: Commands,
    mut n: Local<u32>,
    mut cap_frame: Local<u32>,
    // 0 = not taken, 1 = pending, 2 = blank (retry), 3 = saved
    state: Local<std::sync::Arc<std::sync::atomic::AtomicU8>>,
    cfg: Res<ViewerConfig>,
    perf: Res<PerfRes>,
    shared: Res<SharedFrame>,
    diags: Res<DiagnosticsStore>,
    mut exit: MessageWriter<AppExit>,
    mut script: Local<ShotScript>,
    mut c: ResMut<Controls>,
) {
    use std::sync::atomic::Ordering::SeqCst;
    let Some(path) = &cfg.opts.shot else {
        // --frames without a shot, bench or ghost test: run that many frames, print the timings, exit
        if cfg.opts.frames_set && cfg.opts.bench.is_none() && cfg.opts.ghost.is_none() {
            *n += 1;
            if *n == cfg.opts.frames {
                print_perf(&cfg, &perf, &shared, &diags);
                exit.write(AppExit::Success);
            }
        }
        return;
    };
    if path.ends_with(".shots") {
        return shot_script(&mut script, path, &mut c, &cfg, &perf, &shared, &diags, &mut exit);
    }
    *n += 1;
    if *n == cfg.opts.frames {
        crate::reference::RC_DUMP_NOW.store(true, SeqCst);
    }
    let st = state.load(SeqCst);
    if *n == cfg.opts.frames && st == 0 && (cfg.headless || path.ends_with(".stats")) {
        state.store(4, SeqCst); // raw output means, no window screenshot
    } else if (*n == cfg.opts.frames && st == 0) || (st == 2 && *n < cfg.opts.frames + 300) {
        state.store(1, SeqCst);
        let (path, state) = (path.clone(), state.clone());
        commands.spawn(Screenshot::primary_window()).observe(move |ev: On<ScreenshotCaptured>| {
            let lit = ev.image.data.as_ref().is_some_and(|d| d.chunks(4).any(|px| px[..3].iter().any(|&c| c > 8)));
            if lit {
                save_to_disk(path.clone())(ev);
                state.store(3, SeqCst);
            } else {
                println!("screenshot blank (window not composited); saving the output image offscreen instead");
                state.store(4, SeqCst);
            }
        });
    }
    if st == 4 {
        shared.0.lock().unwrap().capture = Some(path.clone());
        state.store(5, SeqCst);
        *cap_frame = *n;
    }
    // offscreen capture: give the readback a few frames
    let done = st == 3 || (st == 5 && *n >= *cap_frame + 3 && (*n >= *cap_frame + 300 || shared.0.lock().unwrap().capture.is_none()));
    // dump runs also wait for REF_DUMP (the reference at --ref-samples) and RC_DUMP to be written
    let pending = |var: &str, done: &std::sync::atomic::AtomicBool| std::env::var_os(var).is_some() && !done.load(SeqCst);
    let ref_wait = pending("REF_DUMP", &crate::reference::REF_DUMPED) || pending("RC_DUMP", &crate::reference::RC_DUMPED);
    // the dumps come from the reference pass (--view diff or --ref-samples); without it they are never written, and
    // frames keep completing, so the watchdog (main.rs) can't end the run
    if ref_wait && *n >= cfg.opts.frames + 3000 {
        eprintln!("REF_DUMP / RC_DUMP not written 3000 frames after --frames (they need the reference pass: --view diff)");
        std::process::exit(3);
    }
    if *n >= cfg.opts.frames + 30 && (done || *n >= cfg.opts.frames + 300) && !ref_wait {
        print_perf(&cfg, &perf, &shared, &diags);
        exit.write(AppExit::Success);
    }
}

/// Ghost test (--ghost cam|light:<prefix>): animation time frozen, GHOST_N0 frames to converge, then one step:
/// `cam` turns the orbit camera by 20° (`cam=<deg>` by that much), `light` jumps animation time by 1.5 s (the lamp
/// and car move), `time=<ms>` sets it (e.g. a door opening), `toggle` switches the lights, `set=<key>=<value>,...`
/// applies runtime settings (apply_setting; the run starts from others given on the command line). Raw frames
/// (<prefix>_<k>.f16, see FrameState::capture_now) are dumped just before the step (k = pre), at k = 1, 2, 4, 8, 16,
/// 32 frames after it, and 4 times once converged again (conv_0..3, 3 frames apart: their mean is the reference,
/// their spread the noise floor).
/// tools/converge.py compares them.
/// Stability modes dump HOLD_N consecutive frames (<prefix>_01..) after the GHOST_N0 frames, with no step: `hold`
/// keeps animation time frozen (`hold=<n>`: from frame n instead, e.g. while GI settles), `step=<ms>` advances it by that much per frame (a fixed frame rate, independent of
/// how long frames take). tools/flicker.py measures their frame-to-frame change. The run ends with the perf table
/// (PERF_TRACE: means over its second half).
/// `settle` measures how GI settles from load: frames n = 15·2^j up to SETTLE_N / 2 (<prefix>_s<n>.f16), then conv_0..3
/// from SETTLE_N on, with no step; tools/settle.py finds when it comes within 2% of them.
const GHOST_N0: u32 = 400;
const SETTLE_N: u32 = 7680;
const HOLD_N: i64 = 32;
fn ghost_test(mut n: Local<u32>, mut c: ResMut<Controls>, cfg: Res<ViewerConfig>, perf: Res<PerfRes>, shared: Res<SharedFrame>, diags: Res<DiagnosticsStore>, mut exit: MessageWriter<AppExit>) {
    let Some(spec) = &cfg.opts.ghost else { return };
    let (mode, prefix) = spec.split_once(':').unwrap_or_else(|| panic!("--ghost needs cam:<prefix> or light:<prefix>"));
    *n += 1;
    if *n == 1 && c.time_frozen.is_none() {
        c.time_frozen = Some(cfg.opts.freeze_time.unwrap_or(1000.0));
    }
    let hold_at = mode.strip_prefix("hold=").map(|v| v.parse::<i64>().expect("hold=<frame>"));
    let k = *n as i64 - hold_at.unwrap_or(GHOST_N0 as i64); // frame published now relative to the step (1 = first frame after it)
    let step = mode.strip_prefix("step=").map(|v| v.parse::<f64>().expect("step=<ms>"));
    let pan = mode.strip_prefix("pan=").map(|v| v.parse::<f32>().expect("pan=<deg per frame>"));
    if mode == "settle" {
        let n = *n;
        let name = if n >= 15 && n <= SETTLE_N / 2 && (n / 15).is_power_of_two() && n % 15 == 0 {
            Some(format!("s{n}"))
        } else if n >= SETTLE_N && n <= SETTLE_N + 9 && (n - SETTLE_N) % 3 == 0 {
            Some(format!("conv_{}", (n - SETTLE_N) / 3))
        } else {
            None
        };
        if let Some(name) = name {
            shared.0.lock().unwrap().capture_now.push(format!("{prefix}_{name}.f16"));
        }
        if n > SETTLE_N + 100 && shared.0.lock().unwrap().capture_now.is_empty() {
            exit.write(AppExit::Success);
        } else if n >= SETTLE_N + 400 {
            eprintln!("ghost: captures not read back 400 frames after the last one");
            std::process::exit(3);
        }
        return;
    }
    if mode == "hold" || hold_at.is_some() || step.is_some() || pan.is_some() {
        if let Some(ms) = step {
            c.time_frozen = Some(cfg.opts.freeze_time.unwrap_or(1000.0) + *n as f64 * ms);
        }
        if let (Some(d), true) = (pan, k >= 1) {
            c.yaw += d.to_radians();
        }
        if (1..=HOLD_N).contains(&k) {
            shared.0.lock().unwrap().capture_now.push(format!("{prefix}_{k:02}.f16"));
        }
        if k > HOLD_N + 30 && shared.0.lock().unwrap().capture_now.is_empty() {
            print_perf(&cfg, &perf, &shared, &diags);
            exit.write(AppExit::Success);
        } else if k >= HOLD_N + 400 {
            eprintln!("ghost: captures not read back 400 frames after the last one");
            std::process::exit(3);
        }
        return;
    }
    let name = match k {
        0 => Some("pre".to_string()),
        1 | 2 | 4 | 8 | 16 | 32 => Some(k.to_string()),
        600 | 603 | 606 | 609 => Some(format!("conv_{}", (k - 600) / 3)),
        _ => None,
    };
    if let Some(name) = name {
        shared.0.lock().unwrap().capture_now.push(format!("{prefix}_{name}.f16"));
    }
    if k == 0 {
        match mode {
            "cam" => c.yaw += 20f32.to_radians(),
            "light" => c.time_frozen = Some(c.time_frozen.unwrap_or(1000.0) + 1500.0),
            m if m.starts_with("cam=") => c.yaw += m[4..].parse::<f32>().expect("cam=<degrees>").to_radians(),
            m if m.starts_with("time=") => c.time_frozen = Some(m[5..].parse().expect("time=<ms>")),
            "toggle" => c.light_on = !c.light_on,
            m if m.starts_with("set=") => {
                for kv in m[4..].split(',') {
                    let (key, v) = kv.split_once('=').expect("set=<key>=<value>[,<key>=<value>...]");
                    assert!(apply_setting(&mut c, &cfg, key, v), "--ghost set: unknown setting {kv}");
                }
            }
            m => panic!("--ghost mode must be cam, cam=<deg>, light, time=<ms>, toggle or set=<key>=<value>,..., not {m}"),
        }
    }
    // exit once the conv captures have been read back (readback can take tens of frames when the GPU is busy)
    if k >= 700 && shared.0.lock().unwrap().capture_now.is_empty() {
        exit.write(AppExit::Success);
    } else if k >= 1000 {
        // frames still complete, so the watchdog (main.rs) can't see a readback that never finishes
        eprintln!("ghost: captures not read back 400 frames after the last one");
        std::process::exit(3);
    }
}

// ---------------------------------------------------------------- benchmark

const WARM_MS: f64 = 1000.0;
/// warm-up also waits for this many timed GPU frames; the measured run repeats the path until MIN_FRAMES
const WARM_FRAMES: u32 = 10;
const MIN_FRAMES: usize = 60;
/// updates after the path before the summary
const DRAIN_UPDATES: u32 = 8;

/// Benchmark run: 1 s warm-up, then the camera path over `secs` with deterministic animation time; per-frame
/// per-pass GPU times are logged from the timestamp readback, summarised, appended to `bench/history.jsonl`, and
/// the app exits. The RC path only (view forced to rc).
#[derive(Resource)]
pub struct Bench {
    secs: f64,
    t0: Option<f64>,
    run_ms: f64,
    basis: (Vec3, Vec3, Vec3, Vec3),
    /// updates since the path ended, while the last measured frames' timestamps are read back
    drain: Option<u32>,
    cpu_ms: Vec<f64>,
    /// past the warm-up: frames encoded now are measured
    measuring: bool,
    /// path traversals so far (the path repeats, back and forth, until MIN_FRAMES are measured)
    laps: u32,
    /// 0 sweep, 1 orbit, 2 fly (--bench-path)
    path: u8,
}

impl Bench {
    pub fn new(secs: f32, path: &str) -> Self {
        let path = match path {
            "" | "sweep" => 0,
            "orbit" => 1,
            "fly" => 2,
            p => panic!("--bench-path must be sweep, orbit or fly, not {p}"),
        };
        Self { secs: secs.max(1.0) as f64, t0: None, run_ms: -WARM_MS, basis: (Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::NEG_Z), drain: None, cpu_ms: vec![], measuring: false, laps: 0, path }
    }
}

/// Stress paths for frame-time spikes (camera speed, disocclusion, LOD level changes; animation time runs):
/// orbit = two turns per pass with the distance pulsing 0.4–1.6× and pitch swinging; fly = a figure-eight through the
/// scene around the target (radius 1.6× the default distance), looking along the direction of travel.
fn stress_pose(cam: &CameraConfig, path: u8, u: f32) -> (Vec3, Vec3, Vec3, Vec3) {
    let w = std::f32::consts::TAU * u;
    let (eye, f) = if path == 1 {
        let (yaw, pitch, dist) = (cam.yaw + 2.0 * w, (cam.pitch + 0.25 * (3.0 * w).sin()).clamp(-0.6, 1.2), cam.dist * (1.0 + 0.6 * (5.0 * w).sin()));
        let d = dir_of(yaw, pitch);
        (cam.target + d * dist, -d)
    } else {
        let r = cam.dist * 1.6;
        let p = |w: f32| cam.target + Vec3::new(r * w.sin(), 0.3 * cam.dist * 0.25 * (2.0 * w).sin(), 0.6 * r * (2.0 * w).sin());
        let eye = p(w);
        let v = (p(w + 0.01) - eye).normalize();
        (eye, (v + Vec3::new(0.0, -0.05, 0.0)).normalize())
    };
    let r = f.cross(Vec3::Y).normalize();
    (eye, r, r.cross(f), f)
}

/// Bench camera pose at u: keyframes (smoothstep between them) or a ±50° sweep around the initial view.
fn bench_pose(cam: &CameraConfig, u: f32) -> (Vec3, Vec3, Vec3, Vec3) {
    let kf = cam.bench;
    let (eye, f) = if kf.len() > 1 {
        let x = u * (kf.len() - 1) as f32;
        let i = (x.floor() as usize).min(kf.len() - 2);
        let t = x - i as f32;
        let s = t * t * (3.0 - 2.0 * t);
        let (a, b) = (kf[i], kf[i + 1]);
        let eye = Vec3::from_array(a.0).lerp(Vec3::from_array(b.0), s);
        let tg = Vec3::from_array(a.1).lerp(Vec3::from_array(b.1), s);
        (eye, (tg - eye).normalize())
    } else {
        let (mut yaw, mut pitch, mut dist) = (cam.yaw, cam.pitch, cam.dist);
        if let Some(e) = cam.eye {
            let d = e - cam.target;
            dist = d.length().max(1e-3);
            yaw = d.x.atan2(d.z);
            pitch = (d.y / dist).clamp(-1.0, 1.0).asin();
        }
        let w = std::f32::consts::TAU * u;
        let (yaw, pitch, dist) = (yaw + 0.87 * w.sin(), pitch + 0.12 * (2.0 * w).sin(), dist * (0.85 + 0.15 * w.cos()));
        let d = dir_of(yaw, pitch);
        (cam.target + d * dist, -d)
    };
    let r = f.cross(Vec3::Y).normalize();
    (eye, r, r.cross(f), f)
}

fn stat(v: &mut [f64]) -> (f64, f64, f64, f64) {
    if v.is_empty() {
        return (0.0, 0.0, 0.0, 0.0);
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let q = |p: f64| v[((v.len() - 1) as f64 * p).round() as usize];
    (v.iter().sum::<f64>() / v.len() as f64, q(0.5), q(0.95), v[v.len() - 1])
}

fn bench_frame(
    time: Res<Time>,
    bench: Option<ResMut<Bench>>,
    cfg: Res<ViewerConfig>,
    perf: Res<PerfRes>,
    shared: Res<SharedFrame>,
    mut exit: MessageWriter<AppExit>,
) {
    let Some(mut b) = bench else { return };
    let now = time.elapsed_secs_f64() * 1000.0;
    let t0 = *b.t0.get_or_insert(now);
    let total = b.secs * 1000.0;
    if let Some(n) = b.drain.as_mut() {
        // path done: the last measured frame's timestamps are resolved by the frame after it and read back once that
        // one is done, a few updates later (rendering runs an update behind, one frame stays in flight)
        *n += 1;
        if *n < DRAIN_UPDATES {
            return;
        }
        let log = perf.0.lock().unwrap().log.take().unwrap_or_default();
        finish_bench(&b, &cfg, &log, shared.0.lock().unwrap().res);
        exit.write(AppExit::Success);
        return;
    }
    let mut p = perf.0.lock().unwrap();
    if !b.measuring {
        // warm-up: at least WARM_MS and WARM_FRAMES timed GPU frames (shader compiles, first-use stalls)
        if now - t0 >= WARM_MS && p.warm_samples >= WARM_FRAMES {
            b.measuring = true;
            b.t0 = Some(now);
            p.log = Some(vec![]);
        }
        b.run_ms = -1.0;
        b.basis = bench_pose(&cfg.camera, 0.0);
        return;
    }
    b.cpu_ms.push(time.delta_secs_f64() * 1000.0);
    let run = now - t0;
    let measured = p.log.as_ref().map_or(0, |l| l.len());
    drop(p);
    if run >= total * (b.laps + 1) as f64 {
        b.laps += 1;
        if measured >= MIN_FRAMES {
            b.measuring = false;
            b.drain = Some(0);
            return;
        }
    }
    b.run_ms = run;
    // the path, then back along it (and so on) while too few frames were measured
    let k = run / total;
    let u = if (k.floor() as u32) % 2 == 0 { k.fract() } else { 1.0 - k.fract() };
    b.basis = if b.path == 0 { bench_pose(&cfg.camera, u as f32) } else { stress_pose(&cfg.camera, b.path, k as f32) };
}

fn finish_bench(b: &Bench, cfg: &ViewerConfig, log: &[Vec<(String, f64)>], res: UVec2) {
    let mut labels: Vec<String> = vec![];
    for f in log {
        for (l, _) in f {
            if !labels.contains(l) {
                labels.push(l.clone());
            }
        }
    }
    println!("BENCH {} ({}) {}x{} {:.0} s path x{} ({} measured GPU frames, warm-up excluded)", cfg.scene_key, cfg.scene_name, res.x, res.y, b.secs, b.laps, log.len());
    println!("BENCH conditions: {}", run_conditions());
    println!("BENCH   {:<18} {:>8} {:>8} {:>8} {:>8}", "pass (ms)", "avg", "p50", "p95", "max");
    let mut passes = serde_json::Map::new();
    for l in &labels {
        // a pass that runs more than once a frame: its sum, over the frames it runs in
        let mut v: Vec<f64> = log.iter().filter(|f| f.iter().any(|(k, _)| k == l)).map(|f| f.iter().filter(|(k, _)| k == l).map(|x| x.1).sum()).collect();
        let (avg, p50, p95, max) = stat(&mut v);
        println!("BENCH   {l:<18} {avg:>8.3} {p50:>8.3} {p95:>8.3} {max:>8.3}");
        passes.insert(l.clone(), serde_json::json!({ "avg": avg, "p50": p50, "p95": p95, "max": max }));
    }
    // spikes: the slowest GPU frames with their passes, and frames over the 60 fps budget
    let tot_of = |f: &Vec<(String, f64)>| f.iter().find(|(k, _)| k == "total").map_or(0.0, |x| x.1);
    let mut idx: Vec<usize> = (0..log.len()).collect();
    idx.sort_by(|&a, &c| tot_of(&log[c]).total_cmp(&tot_of(&log[a])));
    let over = log.iter().filter(|f| tot_of(f) > 16.7).count();
    println!("BENCH   GPU frames over 16.7 ms: {over} of {}", log.len());
    for &i in idx.iter().take(3) {
        let parts: Vec<String> = log[i].iter().filter(|(k, v)| k != "total" && k != "frame" && *v > 0.3).map(|(k, v)| format!("{k} {v:.1}")).collect();
        println!("BENCH   slow frame #{i}: {:.2} ms = {}", tot_of(&log[i]), parts.join(", "));
    }
    // BENCH_FRAMES=<file>: every measured frame, for frame-time charts: per GPU frame its passes (summed over a frame's
    // runs) and CPU sections, and the main world's frame intervals
    if let Some(path) = std::env::var_os("BENCH_FRAMES") {
        let frames = serde_json::json!({ "gpu": log.iter().map(|f| {
            // a pass that runs more than once a frame: its sum
            let mut m = std::collections::BTreeMap::<&str, f64>::new();
            for (k, v) in f {
                *m.entry(k).or_default() += v;
            }
            m
        }).collect::<Vec<_>>(), "interval": b.cpu_ms });
        let _ = std::fs::write(path, frames.to_string());
    }
    let mut cpu = b.cpu_ms.clone();
    let (cavg, c50, c95, cmax) = stat(&mut cpu);
    // presented frames: a frame interval over 1.5 vsync periods (25 ms at 60 Hz) is a dropped frame
    let dropped = b.cpu_ms.iter().filter(|&&x| x > 25.0).count();
    println!("BENCH   dropped frames (interval > 25 ms): {dropped} of {}", b.cpu_ms.len());
    println!("BENCH   {:<18} {cavg:>8.3} {c50:>8.3} {c95:>8.3} {cmax:>8.3}", "frame (CPU)");
    let tot = passes.get("total").cloned().unwrap_or_default();
    println!("BENCH-SUMMARY {} gpu_avg {:.3} gpu_p95 {:.3} frame_avg {:.3}", cfg.scene_key, tot["avg"].as_f64().unwrap_or(0.0), tot["p95"].as_f64().unwrap_or(0.0), cavg);
    let o = &cfg.opts;
    let result = serde_json::json!({
        "scene": cfg.scene_key, "sceneName": cfg.scene_name,
        "date": std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
        "resolution": [res.x, res.y], "seconds": b.secs, "frames": log.len(),
        "settings": { "temporal": o.temporal, "near": o.near, "nearRays": o.near_rays, "lod": o.lod,
                      "lodPx": o.lod_px, "movers": o.movers, "scale": cfg.scale },
        "cascades": cfg.cascades.iter().map(|c| serde_json::json!({ "s": c.s, "N": c.n, "dirs": c.r * c.r, "rays": c.n as u64 * (c.r * c.r) as u64 })).collect::<Vec<_>>(),
        "probeBuildMs": cfg.build_ms,
        "passes": passes,
        "frame": { "avg": cavg, "p50": c50, "p95": c95, "max": cmax },
    });
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("bench");
    let _ = std::fs::create_dir_all(&dir);
    use std::io::Write;
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("history.jsonl")) {
        let _ = writeln!(f, "{result}");
    }
}
