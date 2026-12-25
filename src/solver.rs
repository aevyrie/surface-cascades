//! Solver: traces and merges the cascades top-down, then integrates irradiance
//! per cascade-0 probe. Also owns the cascade-0 lookup data (group 0) every other pass binds.
//!
//! Data layout (storage buffers), all level entries (rings.rs: stack · levels + level) concatenated:
//! - `index`: window cell -> global probe index per entry (offset `lvx.b[lv].w`, toroidal: entries.wgsl cell_off),
//!   -1 = none.
//! - `pos`/`nrm`: `vec4f` per global probe (entry base `lvx.a[lv].z` + slot). Every stack's level 0 comes first.
//! - `rad`: rgba16f per (probe, direction) at `lvx.a[lv].y + k*r*r + y*r + x` over an r×r octahedral map; its alpha
//!   bits hold the seam code (cascade.wgsl).
//! - parents: `ParentLink` per global probe (8 slots of its entry's parent entry + 8 trilinear weights).
//! - probe data: 5 `vec4f` per global probe (cosine irradiance, ΣL dω, ΣL d dω = L1 SH); read (previous frame)
//!   by the cascade passes for bounce light.

use crate::gpu_util::*;
use crate::linker::ParentLink;
use crate::perf::GpuTimer;
use crate::scenes::{Scene, MAX_LIGHTS, MAX_RECTS, N_SLOTS};
use crate::sdf::SdfProvider;
use crate::snapper::Level;
use bevy::prelude::Resource;
use bytemuck::{Pod, Zeroable};

/// The shader prelude every GI pass builds on: common + fields + scene_lib + the scene's WGSL + the SDF provider +
/// mover_common + lookup (with the VIS_CACHE decision, the rect-light tier and the LIGHT_CUT override). It depends on
/// the scene only through the scene's WGSL, which every glTF scene shares, and its rect lights rounded up to 4, so
/// scenes with as many share their pipelines; what differs between them is data (scene uniforms,
/// Solver::static_lights in the frame uniform, fields.wgsl's SdfU).
#[derive(Clone)]
pub struct Prelude {
    pub scene: &'static str,
    /// SDF provider file (shaders/sdf_*.wgsl)
    pub sdf: &'static str,
    /// the SDF provider's static distance never changes with the camera (SdfProvider::fixed)
    pub fixed: bool,
    /// the scene's rect lights (Scene::rects)
    pub rects: usize,
    /// the clipmap holds the mesh movers (sdf_clip.wgsl clip_mv; not with `--sdf-movers direct`)
    pub movers_in_clip: bool,
}

impl Prelude {
    /// The scene's static SDF reads the frame (animation): its static distance changes with time.
    fn static_animated(&self) -> bool {
        self.reads_frame("fn scene_static")
    }
    /// The scene's dynamic SDF (scene_dynamic, besides the movers) reads the frame: it changes with time.
    fn dynamic_animated(&self) -> bool {
        self.reads_frame("fn scene_dynamic")
    }
    /// The body of the scene function `decl` reads the frame uniform.
    fn reads_frame(&self, decl: &str) -> bool {
        // the function's body: from its opening brace to the matching closing one
        let body = self.scene.split_once(decl).and_then(|(_, r)| {
            let r = &r[r.find('{')?..];
            let mut depth = 0;
            let end = r.char_indices().find(|&(_, c)| {
                depth += (c == '{') as i32 - (c == '}') as i32;
                depth == 0
            })?;
            Some(&r[..end.0])
        });
        body.is_some_and(|b| b.contains("frame."))
    }
    /// The static distance never changes: not with a clipmap whose levels follow the camera, nor where the scene's
    /// static SDF is animated.
    fn static_fixed(&self) -> bool {
        self.fixed && !self.static_animated()
    }
    /// The light visibility cache (lookup.wgsl, light_vis.wgsl) holds where the static geometry never changes: every
    /// scene but one whose static SDF is animated. A clipmap's windows following the camera change which level answers
    /// a point, not the geometry, so an entry proved on any level stays true.
    pub fn vis_cache(&self) -> bool {
        // VIS_CACHE=0 turns it off (A/B)
        !self.static_animated() && std::env::var("VIS_CACHE").map_or(true, |v| v != "0")
    }
    /// The cascade's seam codes (cascade.wgsl) are cached where the static distance never changes.
    pub fn seam_cache(&self) -> bool {
        // SEAM_CACHE=0 turns it off (A/B)
        self.static_fixed() && std::env::var("SEAM_CACHE").map_or(true, |v| v != "0")
    }
    pub fn text(&self) -> String {
        let s = [&*src("common.wgsl"), &src("entries.wgsl"), &src("fields.wgsl"), &src("scene_lib.wgsl"), self.scene, &src(self.sdf), &src("mover_common.wgsl"), &src("lookup.wgsl")].join("\n");
        let s = s.replace("const MOVERS_IN_CLIP: bool = false;", &format!("const MOVERS_IN_CLIP: bool = {};", self.movers_in_clip));
        let s = s.replace("const VIS_CACHE: bool = true;", &format!("const VIS_CACHE: bool = {};", self.vis_cache()));
        // the passes' per-slot arrays hold the scene's slots only (common.wgsl SCENE_RECTS): its rect lights rounded up to 4
        let tier = (self.rects.div_ceil(4) * 4).clamp(4, MAX_RECTS);
        let s = s.replace("const SCENE_RECTS: u32 = MAX_RECTS;", &format!("const SCENE_RECTS: u32 = {tier}u;"));
        // LIGHT_CUT=x overrides the negligible-light cutoff (lookup.wgsl; 0 = every light, A/B)
        match std::env::var("LIGHT_CUT").ok().and_then(|v| v.parse::<f32>().ok()) {
            Some(c) => s.replace("const LIGHT_CUT: f32 = .004;", &format!("const LIGHT_CUT: f32 = {c:?};")),
            None => s,
        }
    }
}

/// ring reset list (ring_reset.wgsl): the slot took back the cell it last held, with the same probe (rings.rs alloc)
const RESET_KEEP: u32 = 1 << 31;
/// words per probe for the light visibility cache (common.wgsl VIS_WORDS): 4 stamps, the light slots' factors, the
/// static-only bits, the bits of the static-only factors kept and those factors, the direct light from them (2)
pub(crate) const VIS_WORDS: i32 = 8 + 2 * crate::scenes::SLOT_WORDS as i32;
/// words for the movers' read stamps (common.wgsl mv_mark_at): 2 per mover
pub(crate) const MV_MARK_WORDS: i32 = 2 * crate::movers::MAXM as i32;
/// a light is dynamic while it moved within this many frames: probes cache its direct light apart from the static
/// lights', refreshed every frame (light_vis.wgsl)
const DYN_HOLD: u32 = 8;

/// Description of one cascade, also shown in the HUD table.
#[derive(Clone, Debug)]
pub struct CascadeInfo {
    pub n: u32,
    pub s: f32,
    /// octahedral map resolution (r*r directions)
    pub r: u32,
    pub start: f32,
    pub end: f32,
}

/// CPU-side data handed to the render world once.
#[derive(Resource)]
pub struct SolverInit {
    pub prelude: Prelude,
    pub info: Vec<CascadeInfo>,
    pub pos: Vec<Vec<[f32; 4]>>,
    pub nrm: Vec<Vec<[f32; 4]>>,
    pub links: Vec<Vec<ParentLink>>,
    /// levels per stack (level entry e = stack · nls + level), each entry's window origin and toroidal offset
    pub nls: usize,
    /// the camera the windows were placed around
    pub cam: [f32; 3],
    pub mins: Vec<[f32; 3]>,
    pub torus: Vec<[i32; 3]>,
    /// the stacks' probe windows (moved with the camera in Solver::prepare), taken by the solver
    pub ring_set: std::sync::Mutex<Option<crate::rings::RingSet>>,
    /// CPU geometry for snapping the cells a moving window takes in, taken by the solver
    pub cpu_sdf: std::sync::Mutex<Option<crate::snapper::Geometry>>,
    /// per level entry: cell -> slot (-1 = none), window dims
    pub index: Vec<Vec<i32>>,
    pub dims: Vec<[i32; 3]>,
    /// scene bounds (min, max): traces starting outside them count as hits
    pub bounds: ([f32; 3], [f32; 3]),
    pub grid_min: [f32; 3],
    pub s0: f32,
    /// mesh material table
    pub mesh_mats: Vec<[f32; 8]>,
    /// the material ids that are direct lights (Scene::direct_ids)
    pub direct_ids: Vec<usize>,
    /// mesh scenes: raster G-buffer data for the viewer
    pub raster: Option<crate::raster::RasterData>,
    /// mover probes placed in their local frames (movers.rs)
    pub movers: Option<crate::movers::MoverInit>,
    /// per-mesh fields (clipmap mode / mesh movers)
    pub fields: std::sync::Mutex<Option<crate::clipmap::FieldsInit>>,
    /// finest SDF voxel (normal offset)
    pub voxel: Option<f32>,
    /// path-traced reference (reference.rs): options, scene animates through time, bounds diagonal
    pub ref_opts: crate::reference::RefOpts,
    pub ref_scene: crate::reference::RefScene,
    pub time_dep: bool,
    /// view-pass profiling switches (`--vskip`): VSKIP bits in lookup.wgsl
    pub vskip: u32,
    pub diag: f32,
}

/// Per level entry (stack j = e / nls, level i = e % nls): stack j is the cascade scaled by 2^j (its base spacing
/// and interval lengths), so every stack has the angular resolutions of the plain cascade (r = 4·2^i). A stack's top
/// level merges into the next stack's top (rings::parent_entry); the last stack's top traces to the scene diagonal.
pub fn cascade_info(scene: &Scene, levels: &[Level], nls: usize) -> Vec<CascadeInfo> {
    let max_ray = scene.probes.max_ray.unwrap_or(scene.bounds.size.length());
    let nl = levels.len();
    levels
        .iter()
        .enumerate()
        .map(|(e, lv)| {
            let (j, i) = (e / nls, e % nls);
            let l0 = scene.probes.l0.unwrap_or(levels[0].s * 1.92) * 2f32.powi(j as i32);
            let p = 2f32.powi(i as i32);
            CascadeInfo {
                n: lv.n() as u32,
                s: lv.s,
                r: 4 * (1 << i),
                start: l0 * (p - 1.0),
                end: if e == nl - 1 { max_ray } else { l0 * (2.0 * p - 1.0) },
            }
        })
        .collect()
}

pub fn build_init(scene: &Scene, sdf: SdfProvider, rings: crate::rings::RingSet) -> SolverInit {
    let prelude = Prelude { scene: scene.wgsl, sdf: sdf.wgsl, fixed: sdf.fixed, rects: scene.rects, movers_in_clip: sdf.fields.as_ref().and_then(|f| f.clip.as_ref()).is_some_and(|c| c.movers_in_clip) };
    let v4 = |v: &bevy::math::Vec3, w: f32| [v.x, v.y, v.z, w];
    let levels: Vec<Level> = (0..rings.entries.len()).map(|e| rings.level(e)).collect();
    let levels = &levels;
    let nls = rings.nls;
    SolverInit {
        prelude,
        info: cascade_info(scene, levels, nls),
        nls,
        cam: scene.camera.eye.unwrap_or(scene.camera.target).to_array(),
        mins: levels.iter().map(|l| l.min.to_array()).collect(),
        torus: rings.entries.iter().map(|e| e.torus().to_array()).collect(),
        links: rings.entries.iter().map(|e| e.links.clone()).collect(),
        pos: levels.iter().map(|l| l.pos.iter().map(|p| v4(p, 1.0)).collect()).collect(),
        nrm: levels.iter().map(|l| l.nrm.iter().map(|n| v4(n, 0.0)).collect()).collect(),
        index: levels.iter().map(|l| l.index.clone()).collect(),
        dims: levels.iter().map(|l| l.dims.map(|d| d as i32)).collect(),
        bounds: (scene.bounds.min.to_array(), (scene.bounds.min + scene.bounds.size).to_array()),
        grid_min: scene.bounds.min.to_array(),
        s0: levels[0].s,
        mesh_mats: sdf.mesh_mats,
        direct_ids: scene.direct_ids.clone(),
        raster: sdf.raster,
        movers: Some(crate::movers::place(scene, &sdf.mover_sdfs, nls)).filter(|m| m.probes() > 0),
        fields: std::sync::Mutex::new(sdf.fields),
        voxel: sdf.voxel,
        ring_set: std::sync::Mutex::new(Some(rings)),
        cpu_sdf: std::sync::Mutex::new(Some(sdf.sdf)),
        ref_opts: Default::default(),
        ref_scene: crate::reference::RefScene::new(scene),
        time_dep: scene.wgsl.contains("frame.time") || !scene.movers.is_empty(),
        vskip: 0,
        diag: scene.bounds.size.length(),
    }
}

/// Bytes of the storage bindings whose size follows the probe rings' slots and windows (Solver::new): radiance (rgba16f,
/// r² texels per slot), the near-field tiles (every slot above level 0) and the need stamps with the cell index
/// (common.wgsl g_need). Each must fit one storage binding of the device (main.rs sizes the rings to it).
pub fn ring_binding_bytes(rings: &crate::rings::RingSet) -> [(&'static str, u64); 3] {
    let (mut rad, mut near, mut need) = (0u64, 0u64, MV_MARK_WORDS as u64);
    for (e, en) in rings.entries.iter().enumerate() {
        let (n, r) = (en.cap() as u64, 4u32 << (e % rings.nls));
        rad += n * (r * r) as u64 * 8;
        if e % rings.nls != 0 {
            near += n * 64 * 16;
        }
        need += (4 + VIS_WORDS as u64) * n + 4 * n * crate::lod::units_per_probe(r) as u64 + en.slot_of.len() as u64;
    }
    [("probe radiance", rad), ("near field", near), ("probe need + cell index", 4 * need)]
}

/// most level entries (entries.wgsl `Entries`)
pub const MAXLV: usize = 64;
/// GPU time per frame for the probe updates (cascade waves, irradiance, near field) at each GI quality (setting
/// giQuality; the first is the default): the LOD scheduler lists as many cascade texels as fit it at the measured cost
/// per texel (lod.rs schedule). Less time updates fewer probe slices a frame: light converges and follows changes more
/// slowly, to the same result.
pub const GI_QUALITY_MS: [(&str, f32); 3] = [("high", 6.0), ("medium", 4.0), ("low", 3.0)];
/// cascade texels per ms of the update budget without GPU timings (scripted runs, an in-process A/B, the frames before
/// the first timings): a nominal cost per texel, so the budget follows the quality setting and not the machine's load.
/// 2^17 texels in the high setting's 6 ms: about what the cascade passes take on the development GPU (gallery 4 ms,
/// gi-showcase's leak 6, city 14).
/// With timings the budget is the measured cost's, held between BUDGET_FLOOR of the nominal one and MAX_TEXELS: the
/// passes' time is a fixed part (up to 20 dispatches with barriers between them, and the wake lists' irradiance and
/// near fields) plus a cost per texel, so it settles where the texels' share fills what the fixed part leaves.
const TEXELS_PER_MS: f64 = (1 << 17) as f64 / 6.0;
/// The least share of its nominal texels a GPU time keeps. At the high setting's 2^16 texels they cost about what the
/// passes' fixed part does (NVIDIA RTX 4070, zoo: 2.5-3 ms fixed, 5.5 ms per 2^17 texels): fewer save little of the
/// frame's time and leave light unconverged for thousands of frames, slice by slice, which shows as blocks at the
/// probes' spacing. So where the fixed part alone takes the time given (a slow GPU, or one clocked down because the
/// frame leaves it idle), the updates run over it.
const BUDGET_FLOOR: f64 = 0.5;
/// the least texels given to what fresh probes leave of a frame's budget
const MIN_TEXELS: u64 = 1 << 12;
const MAX_TEXELS: u64 = 1 << 24;
/// the most texels the movers' probes trace per frame (movers.rs schedule), out of the budget: a 16th of its nominal
pub fn mover_texels(gi_ms: f64) -> u64 {
    (gi_ms * TEXELS_PER_MS / 16.0) as u64
}
const MAXST: usize = crate::rings::MAX_STACKS;

/// common.wgsl `Levels` (binding 9): counts and bounds. Its layout is part of the reference tracer's cache key, so it
/// keeps 8 level rows; only a[0] is read, as the probes with light visibility words (vis_at): (r, every mover probe, 0, every
/// world probe).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LevelsUniform {
    a: [[i32; 4]; 8],
    b: [[i32; 4]; 8],
    c: [[f32; 4]; 8],
    /// x = number of level entries, y = total probes, z = mover cells start in g_index, w = g_index start in g_need
    num: [i32; 4],
    bmin: [f32; 4],
    bmax: [f32; 4],
}

/// entries.wgsl `Entries` (binding 8): per level entry and per ring stack.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EntriesUniform {
    /// (r, radiance base texel, global probe base, slots)
    a: [[i32; 4]; MAXLV],
    /// (window nx, ny, nz, index offset)
    b: [[i32; 4]; MAXLV],
    /// (spacing, start, end, first slice)
    c: [[f32; 4]; MAXLV],
    /// window origin
    d: [[f32; 4]; MAXLV],
    /// window offset into the toroidal cell index
    o: [[i32; 4]; MAXLV],
    /// the entry's lattice over the scene bounds in window cells: first and last
    lo: [[i32; 4]; MAXLV],
    hi: [[i32; 4]; MAXLV],
    /// x = levels per stack, y = stacks, z = base probes
    st: [i32; 4],
    /// per stack: selection box faces (open faces ±1e9), w = crossfade band
    ring_lo: [[f32; 4]; MAXST],
    ring_hi: [[f32; 4]; MAXST],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CascUniform {
    lv: i32,
    ulv: i32,
    has_upper: u32,
    /// first workgroup of the entry in its wave's dispatch
    wg0: u32,
    /// LOD work list: offset, count, use list, texels per entry (0: a slice's)
    list: [u32; 4],
}

/// One cascade dispatch pair (cascade.wgsl `Wave`): the level entries of one dependency wave, each over its own whole
/// workgroups, as two segments with LOD (its slices, its sub-units), or one entry's wake list; and the dispatch's
/// workgroups of them.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct WaveUniform {
    /// segments, then the wake lists' layout in `work` (start, words per slot of lists, words per slot of counters)
    n: [u32; 4],
    /// the dispatch's first workgroup in the wave, its most workgroups, its scratch's first word in `work`
    ch: [u32; 4],
    seg: [CascUniform; 2 * MAXST],
}

/// Most workgroups of a cascade work-list dispatch, and of an entry's wake list: a dispatch's trace-and-merge and its
/// shade kernel share a scratch of SCR_WORDS words per texel (cascade.wgsl). The work lists of a wave run in chunks
/// of CHUNK_GROUPS, one scratch after the other; the wake lists of a wave's entries run side by side, each in its own
/// scratch of WAKE_GROUPS (at most WAKE_GROUPS workgroups' slices run from a wake list in a frame).
const CHUNK_GROUPS: u32 = 8192;
const WAKE_GROUPS: u32 = 2048;
const SCR_WORDS: u32 = 8;

/// irradiance pass: (offset, count, use list, near mode), (near base, -, -, -)
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct IrrUniform {
    list: [u32; 4],
    near: [u32; 4],
}

/// The light visibility cache's passes (light_vis.wgsl): the list of probes with work this frame, and per entry point
/// its pipeline and list binding.
struct VisPasses {
    list: wgpu::Buffer,
    scan: (Pipe<wgpu::ComputePipeline>, wgpu::BindGroup),
    march: (Pipe<wgpu::ComputePipeline>, wgpu::BindGroup),
}

/// What this frame's update does (decided in `prepare`).
enum Plan {
    /// every probe of every level, then the near field of every coarse probe (`near_all` of them)
    Full { near_all: u32 },
    /// `wake`: the wake slot run this frame (None: no change marks, contribution scheduling off)
    Lod { seg: Vec<(u32, u32)>, irr: (u32, u32), near: (u32, u32), wake: Option<u32> },
}

/// wake lists (cascade.wgsl): slots, one run per frame (lod.rs LATENCY + 1: a slot is never filled while it runs)
const WAKE_SLOTS: u32 = crate::lod::LATENCY + 1;

/// wake_args.wgsl WakeArgsU: the slot's first counter and the level entries; per entry its slices per workgroup and
/// the most slices its wake list runs this frame
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct WakeArgsUniform {
    h: [u32; 4],
    ipw: [[u32; 4]; 16],
    cap: [[u32; 4]; 16],
}

/// The wake lists' layout in words, in the LOD work buffer after the work list (from `at`; one buffer, as the cascade
/// pass's storage bindings are at the limit): per slot `hdr` counters (one per level entry, the irradiance and
/// near-field probes), then from `at + lists` per slot `stride` words of lists (the slices from each entry's first
/// slice, `n_units` in all, then the irradiance and the near-field probes, `n_total` each).
#[derive(Clone, Copy)]
struct WakeLayout {
    at: u32,
    hdr: u32,
    lists: u32,
    stride: u32,
    n_units: u32,
    n_total: u32,
    nl: u32,
}

impl WakeLayout {
    fn counter(&self, slot: u32, i: u32) -> u32 {
        self.at + slot * self.hdr + i
    }
    fn list(&self, slot: u32) -> u32 {
        self.at + self.lists + slot * self.stride
    }
    /// words in all, from `at`
    fn len(&self) -> u32 {
        self.lists + WAKE_SLOTS * self.stride
    }
}

/// LOD settings for one frame (settings lod/lodR/lodRR/lodRate/lodHit + camera position).
pub struct LodParams {
    pub on: bool,
    pub cam: [f32; 3],
    pub r: f32,
    pub rr: u32,
    pub rate: f32,
    pub hit_c0: bool,
    /// probes reaching no visible pixel update this many times slower (0 = every active probe at full rate)
    pub vis: u32,
    /// record which probes update (probe-age overlay)
    pub track_age: bool,
    /// GPU ms of the probe update passes (cascades, irradiance, near field; smoothed), when timestamps are available
    pub update_ms: Option<f64>,
    /// the GPU ms per frame the probe updates are given (GI_QUALITY_MS)
    pub budget_ms: f64,
}

/// The frame's CPU budget for the work a camera move brings in, when the caller budgets it (the viewer, benchmarks):
/// nominal ms on one thread, times the worker threads, shared by the probe rings' snaps (first) and the clipmap's
/// dense-sample refinement (the rest). Counted in work (cells, bricks) at nominal costs, so the same camera path does
/// the same work on a machine whatever its timing.
pub const FRAME_CPU_MS: f64 = 4.0;

pub struct CascadeGpu {
    pub info: CascadeInfo,
    /// this level's probe positions (overlay)
    pub pos: wgpu::Buffer,
    u: CascUniform,
}

pub struct Solver {
    /// shader prelude; every pass builds on it
    pub prelude: Prelude,
    /// frame.static_lights (common.wgsl): 1 if a static surface can be a direct light (`static_lights`)
    pub static_lights: u32,
    pub cascades: Vec<CascadeGpu>,
    /// dependency waves (their level entries), top-down, and this frame's work-list chunks (wave, workgroups)
    waves: Vec<Vec<usize>>,
    chunks: Vec<(usize, u32)>,
    /// the cascade dispatches' tables (cascade.wgsl `Wave`), `wave_stride` bytes apart, a dynamic offset of `wave_bg`:
    /// per level entry its wake list's, then this frame's chunks', at most `wave_max` of them
    wave_ub: wgpu::Buffer,
    wave_bg: wgpu::BindGroup,
    wave_stride: u64,
    wave_max: usize,
    /// the cascade dispatches' scratch: its first word in `work`
    scr0: u32,
    /// per level entry its dispatch of this frame's wake list (cascade.wgsl) is record `e` of `wave_ub`, run in its
    /// wave after the work list's
    wake_lay: WakeLayout,
    wake_args: wgpu::Buffer,
    wake_args_pipe: Pipe<wgpu::ComputePipeline>,
    wake_args_bg: wgpu::BindGroup,
    wake_args_u: wgpu::Buffer,
    irr_bg_wake: wgpu::BindGroup,
    irr_u_wake: wgpu::Buffer,
    irr_bg_wake_near: wgpu::BindGroup,
    irr_u_wake_near: wgpu::Buffer,
    near_bg_wake: wgpu::BindGroup,
    near_u_wake: wgpu::Buffer,
    /// parent links per global probe (a moving window rewrites its entry's)
    par: wgpu::Buffer,
    pub frame: wgpu::Buffer,
    pub g0_layout: wgpu::BindGroupLayout,
    /// group 0 with everything real (viewer)
    pub g0: wgpu::BindGroup,
    /// cascade passes: radiance is bound read-write in group 1, so group 0 gets a dummy there
    g0_casc: wgpu::BindGroup,
    /// irradiance passes (world and mover): probe data is the output, so group 0 gets a dummy there
    g0_irr: wgpu::BindGroup,
    /// the cascade's trace-and-merge (cascade.wgsl main) and shade (shade) kernels
    casc_pipe: (Pipe<wgpu::ComputePipeline>, Pipe<wgpu::ComputePipeline>),
    /// in-process A/B (env CASC_AB='from=>to', several joined by '&&&', substituted in the composed cascade source):
    /// odd frames run this one, timed as "cascade wave <w> B"; the texel budget stays fixed (prepare)
    casc_pipe_b: Option<(Pipe<wgpu::ComputePipeline>, Pipe<wgpu::ComputePipeline>)>,
    irr_pipe: Pipe<wgpu::ComputePipeline>,
    /// light visibility cache (light_vis.wgsl), when the prelude has one
    vis: Option<VisPasses>,
    /// frame number, and per light slot its last centre/radius (direction) and the frame that changed
    vis_frame: u32,
    vis_last: [[f32; 12]; N_SLOTS],
    vis_moved: [u32; N_SLOTS],
    vis_dyn_since: [u32; N_SLOTS],
    /// the frame the moving geometry last changed (light_vis.wgsl), the frame time it was last checked against, whether
    /// scene_dynamic reads the time, and whether motion goes untracked (MOVED_NOW=0: every frame counts as a change)
    vis_geo: u32,
    vis_time: f32,
    vis_dyn_time: bool,
    vis_untracked: bool,
    /// the light slots the scene uses this frame (common.wgsl n_slots)
    pub n_slots: u32,
    irr_bg: wgpu::BindGroup,
    pub movers: crate::movers::MoverGpu,
    /// per-mesh fields, mesh movers and clipmaps (group 0, bindings 15-17; binding 5 = clipmap in clipmap mode)
    pub fields: crate::clipmap::FieldGpu,
    irr_bg_near: wgpu::BindGroup,
    irr_u: wgpu::Buffer,
    irr_u_near: wgpu::Buffer,
    near_pipe: Pipe<wgpu::ComputePipeline>,
    near_bg: wgpu::BindGroup,
    near_u: wgpu::Buffer,
    work: wgpu::Buffer,
    /// per-probe contribution stamps (group 0 binding 18), their words before the cell index, and their readback
    need: wgpu::Buffer,
    need_len: i32,
    need_rb: crate::lod::NeedReadback,
    /// probe rings: slots that took in a new cell, reset on the GPU before the frame's passes (ring_reset.wgsl):
    /// the list (global index << 1 | base probe) not yet run, its upload, and whether encode ran it
    reset_pipe: Pipe<wgpu::ComputePipeline>,
    reset_bg: wgpu::BindGroup,
    reset_list: wgpu::Buffer,
    reset_u: wgpu::Buffer,
    reset_pending: Vec<u32>,
    n_reset: u32,
    reset_ran: std::sync::atomic::AtomicBool,
    /// probe-age overlay (debug): per probe the frame of its last update, and the state uploaded for the overlay
    /// (bits 0-9 frames since the update, 10 active, 11 far)
    pub age: wgpu::Buffer,
    age_last: Vec<u32>,
    age_frame: u32,
    lod: crate::lod::Lod,
    /// global index of each level's first probe
    pub bases: Vec<u32>,
    plan: Plan,
    /// (bounce, light_on) of the last full update with LOD wanted; None = LOD was off
    full_key: Option<(bool, bool)>,
    /// cascade texels listed per frame, smoothed as the pass timings are (perf.rs), and the budget for the next frame
    texel_ema: f64,
    pub texel_budget: u64,
    /// the last ring follow's CPU ms: the rings' move and the new cells' snapping (rings.rs `follow`), its uploads
    pub ring_ms: (f64, f64),
    /// texels of the probes the last budgeted ring follow snapped: their first update, taken from the frame's budget
    fresh_texels: u64,
    /// frame-uniform LOD fields for this frame: (camera, R), (on, band, hit c0, -)
    pub lod_u: [[f32; 4]; 2],
    /// per level (total, active, updated) of the last update (HUD)
    pub lod_stats: Vec<[u32; 3]>,
    n_total: u32,
    pub grid: ([i32; 3], [f32; 3], f32),
    /// primary-hit normal offset into the GI field, and primary ray length
    pub bias: f32,
    pub t_max: f32,
    /// probe rings (rings.rs): windows follow the camera; the CPU distance snaps the cells they take in
    rings: crate::rings::RingSet,
    cpu_sdf: Option<crate::snapper::Geometry>,
    lx: EntriesUniform,
    entries_u: wgpu::Buffer,
    pn_buf: wgpu::Buffer,
    /// g_need offsets: the cell index, and the light visibility words
    index_at: u32,
    /// first global probe above the base levels (every stack's level 0 comes first)
    near_base: u32,
    /// camera of the last ring update
    rings_cam: Option<[f32; 3]>,
    rings_view: Option<crate::rings::View>,
}

impl Solver {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, init: &SolverInit) -> Self {
        let ids = static_lights(&init.direct_ids, init.mesh_mats.len());
        let static_lights = ids.iter().any(|&l| l) as u32;
        let prelude = init.prelude.clone();
        let frame = uniform_init(device, "frame", &FrameUniform::zeroed());
        let g0_layout = layout(
            device,
            "gi group0",
            &[
                uniform_entry(0),
                storage_entry(2, true),
                storage_entry(4, true),
                tex3d_entry(5, wgpu::TextureSampleType::Float { filterable: true }),
                tex3d_entry(6, wgpu::TextureSampleType::Uint),
                sampler_entry(7),
                uniform_entry(8),
                uniform_entry(9),
                storage_entry(10, true),
                uniform_entry(11),
                tex3d_entry(12, wgpu::TextureSampleType::Float { filterable: true }),
                uniform_entry(15),
                tex3d_entry(16, wgpu::TextureSampleType::Float { filterable: true }),
                storage_entry(17, true),
                storage_entry(18, false),
            ],
        );
        let sdf_samp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("sdf"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let fields = crate::clipmap::FieldGpu::new(device, queue, init.fields.lock().unwrap().take(), &sdf_samp, &ids);
        // the clipmap's brick pool, page table and dense samples (1×1×1 dummies without one: analytic scenes)
        let (sdf_vol_view, sdf_mat_view, sdf_dense_view) = fields.clip_views().unwrap_or_else(|| {
            let dummy = |label, format| device.create_texture(&tex3d_one(label, format)).create_view(&Default::default());
            (dummy("sdf vol", wgpu::TextureFormat::R16Float), dummy("sdf mat", wgpu::TextureFormat::R32Uint), dummy("sdf dense", wgpu::TextureFormat::R16Float))
        });
        let wave_size = std::num::NonZeroU64::new(std::mem::size_of::<WaveUniform>() as u64);
        let casc_layout = layout(
            device,
            "cascade group1",
            &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: wave_size },
                    count: None,
                },
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, false),
            ],
        );
        let irr_layout =
            layout(device, "irr group1", &[storage_entry(0, false), uniform_entry(1), storage_entry(2, true), storage_entry(3, true)]);
        let near_layout = layout(device, "near group1", &[uniform_entry(0), storage_entry(1, true), storage_entry(2, false)]);
        let dummy = storage_zeroed(device, "dummy", 64);

        // All level entries concatenated: global probe index = base[e] + slot, every stack's level 0 first (the base
        // probes: light visibility, irradiance), then the other entries; radiance texel = rad_base[e] + k*r*r + y*r + x.
        let nl = init.info.len();
        let nls = init.nls;
        assert!(nl <= MAXLV, "at most {MAXLV} level entries");
        let rings: crate::rings::RingSet = init.ring_set.lock().unwrap().take().expect("solver built once per init");
        let mut lu = LevelsUniform::zeroed();
        let mut lx = EntriesUniform::zeroed();
        let order: Vec<usize> = (0..nl).filter(|e| e % nls == 0).chain((0..nl).filter(|e| e % nls != 0)).collect();
        let (mut base, mut rad_base, mut idx_off, mut ubase) = (0i32, 0i64, 0i32, 0u32);
        let mut n_base = 0i32;
        let mut index_all: Vec<i32> = Vec::new();
        let mut pos_all: Vec<[f32; 4]> = Vec::new();
        let mut nrm_all: Vec<[f32; 4]> = Vec::new();
        for &i in &order {
            let c = &init.info[i];
            lx.a[i] = [c.r as i32, rad_base as i32, base, c.n as i32];
            pos_all.extend_from_slice(&init.pos[i]);
            nrm_all.extend_from_slice(&init.nrm[i]);
            base += c.n as i32;
            rad_base += c.n as i64 * (c.r * c.r) as i64;
            if i % nls == 0 {
                n_base = base;
            }
        }
        for (i, c) in init.info.iter().enumerate() {
            let d = init.dims[i];
            lx.b[i] = [d[0], d[1], d[2], idx_off];
            lx.c[i] = [c.s, c.start, c.end, ubase as f32];
            lx.d[i] = [init.mins[i][0], init.mins[i][1], init.mins[i][2], 0.0];
            lx.o[i] = [init.torus[i][0], init.torus[i][1], init.torus[i][2], 0];
            ubase += c.n * crate::lod::units_per_probe(c.r);
            index_all.extend(init.index[i].iter().map(|&k| if k < 0 { -1 } else { k + lx.a[i][2] }));
            idx_off += init.index[i].len() as i32;
        }
        for e in 0..nl {
            let (lo, hi) = rings.lattice(e);
            lx.lo[e] = [lo.x, lo.y, lo.z, 0];
            lx.hi[e] = [hi.x, hi.y, hi.z, 0];
        }
        lx.st = [nls as i32, rings.stacks() as i32, n_base, 0];
        let ring_box = ring_edges(&rings, bevy::math::Vec3::from_array(init.cam));
        lx.ring_lo = ring_box.0;
        lx.ring_hi = ring_box.1;
        let max_bind = device.limits().max_storage_buffer_binding_size as u64;
        let mb = |t: i64| (t as f64 * 8.0 / 1048576.0 * 10.0).round() / 10.0;
        let ring_bytes = ring_binding_bytes(&rings);
        println!(
            "probe memory: radiance {} MB, near field {} MB, need + cell index {} MB; radiance per level entry (MB): {:?}",
            mb(rad_base),
            mb((base - n_base) as i64 * 64 * 2),
            mb(ring_bytes[2].1 as i64 / 8),
            init.info.iter().map(|c| mb(c.n as i64 * (c.r * c.r) as i64)).collect::<Vec<_>>()
        );
        for (name, b) in ring_bytes {
            assert!(b <= max_bind, "{name} {} MB over one storage binding ({} MB)", mb(b as i64 / 8), mb(max_bind as i64 / 8));
        }
        lu.a[0] = [init.info[0].r as i32, 0, 0, base];
        let n_total = base as u32;
        // mover cells (mover_lookup.wgsl) follow the level index in g_index, from lvl.num.z: one storage binding fewer
        let mover_cells_at = index_all.len() as i32;
        if let Some(m) = init.movers.as_ref() {
            index_all.extend_from_slice(&m.cells);
        }
        // need stamps (4 per probe, read back by lod.rs, then 4 per probe slice, cascade.wgsl), the light visibility cache's words
        // per world and mover probe (common.wgsl vis_at), the movers' read stamps (mv_mark_at) and the cell index in one buffer
        // (common.wgsl g_need): one storage binding fewer, so the cascade pass stays within WebGPU's 10 storage
        // buffers per stage
        let n_units = ubase;
        let n_mv = init.movers.as_ref().map_or(0, |m| m.probes());
        lu.a[0][1] = n_mv as i32;
        let vis_at = 4 * base + 4 * n_units as i32;
        let need_len = vis_at + VIS_WORDS * (base + n_mv as i32) + MV_MARK_WORDS;
        lu.num = [nl as i32, base, mover_cells_at, need_len];
        lu.bmin = [init.bounds.0[0], init.bounds.0[1], init.bounds.0[2], 0.0];
        lu.bmax = [init.bounds.1[0], init.bounds.1[1], init.bounds.1[2], 0.0];
        let levels_u = uniform_init(device, "levels", &lu);
        let entries_u = uniform_init(device, "level entries", &lx);
        // positions, normals, mesh materials in one buffer (common.wgsl g_pn)
        let mut pn_all = pos_all;
        pn_all.extend_from_slice(&nrm_all);
        pn_all.extend(init.mesh_mats.iter().flat_map(|m| [[m[0], m[1], m[2], m[3]], [m[4], m[5], m[6], m[7]]]));
        // mover probes follow in g_pn (local pos / normal) and g_irr (irradiance, every level): see movers.rs
        let mover_pn_at = pn_all.len() as u32;
        if let Some(m) = init.movers.as_ref() {
            pn_all.extend_from_slice(&m.loc);
        }
        let pos = storage_init(device, "pos+nrm+mats", &pn_all);
        let irr = storage_zeroed(device, "probe data", (n_total + n_mv) as u64 * 5 * 16);
        // radiance: rgba16f (common.wgsl rad_pack)
        let rad = storage_zeroed(device, "rad all", rad_base as u64 * 8);
        // LOD: per-frame work list (slices, then sub-units of slices not due, then irradiance and near-field entries),
        // then the wake lists and counters (cascade.wgsl), then the cascade dispatches' scratch: a work-list chunk's, or
        // side by side the wake lists' of a wave's entries (a wave holds at most one entry per ring stack)
        let wake_lay = {
            let at = (n_units as u64 + rad_base as u64 / crate::lod::SUB_TEXELS as u64 + 2 * n_total as u64 + 16) as u32;
            let hdr = nl as u32 + 2;
            let stride = n_units + 2 * n_total;
            WakeLayout { at, hdr, lists: WAKE_SLOTS * hdr, stride, n_units, n_total, nl: nl as u32 }
        };
        let scr0 = wake_lay.at as u64 + wake_lay.len() as u64;
        let scr_groups = CHUNK_GROUPS.max(nl.div_ceil(nls.max(1)) as u32 * WAKE_GROUPS) as u64;
        let work = storage_zeroed(device, "lod work", (scr0 + scr_groups * 64 * SCR_WORDS as u64) * 4);
        let scr0 = u32::try_from(scr0).expect("LOD work list beyond 2^32 words");
        let need = {
            let mut v = vec![0u32; need_len as usize];
            v.extend(index_all.iter().map(|&k| k as u32));
            storage_init_usage(device, "probe need + cell index", &v, wgpu::BufferUsages::COPY_SRC)
        };
        // the stamps, then the wake counters of the slot run in the frame copied (lod.rs apply_marks: wake demand), then
        // the movers' read stamps (movers.rs apply_marks)
        let need_rb = crate::lod::NeedReadback::new(device, 4 * n_total, nl as u32 + MV_MARK_WORDS as u32);
        // the indirect dispatch sizes of the wake slot run each frame
        let wake_args = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wake dispatch sizes"),
            size: (3 * (nl as u64 + 3) * 4).max(16),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let reset_layout = layout(device, "ring reset", &[storage_entry(0, false), storage_entry(1, true), uniform_entry(2)]);
        let reset_list = storage_zeroed(device, "ring reset list", n_total as u64 * 4 + 64);
        let reset_u = uniform_init(device, "ring reset", &[0u32, vis_at as u32, 0, 0]);
        let reset_bg = bind_group(device, "ring reset", &reset_layout, &[need.as_entire_binding(), reset_list.as_entire_binding(), reset_u.as_entire_binding()]);
        let reset_pipe = compute_pipeline(
            device,
            "ring reset",
            || format!("const VIS_WORDS: i32 = {VIS_WORDS};\n{}", src("ring_reset.wgsl")),
            &[&reset_layout],
        );
        let bases: Vec<u32> = (0..nl).map(|i| lx.a[i][2] as u32).collect();
        let near_base = n_base as u32;
        let near_buf = storage_zeroed(device, "near field", ((n_total - near_base) as u64 * 64 * 16).max(64));

        // parent links per global probe (an entry without a parent entry leaves its own zeroed)
        let mut links_all = vec![ParentLink { idx: [-1; 8], w: [0.0; 8] }; n_total as usize];
        for i in 0..nl {
            if let Some(l) = init.links.get(i).filter(|l| !l.is_empty()) {
                assert!(l.len() <= init.info[i].n as usize, "entry {i}: more parent links than probe slots");
                let b = lx.a[i][2] as usize;
                links_all[b..b + l.len()].copy_from_slice(l);
            }
        }
        let par = storage_init(device, "parent links", &links_all);
        let cascades: Vec<CascadeGpu> = (0..nl)
            .map(|i| {
                let upper = crate::rings::parent_entry(i, nls, nl);
                let u = CascUniform { lv: i as i32, ulv: upper.unwrap_or(i) as i32, has_upper: upper.is_some() as u32, wg0: 0, list: [0; 4] };
                CascadeGpu { info: init.info[i].clone(), pos: storage_init(device, &format!("pos{i}"), &init.pos[i]), u }
            })
            .collect();
        // dependency waves: an entry's wave is the length of its chain of parent entries, so its parent ran in an
        // earlier wave; entries of a wave (at most one per stack) share one dispatch
        let depth = |mut e: usize| {
            let mut d = 0;
            while let Some(u) = crate::rings::parent_entry(e, nls, nl) {
                d += 1;
                e = u;
            }
            d
        };
        let n_waves = (0..nl).map(depth).max().unwrap_or(0) + 1;
        let waves: Vec<Vec<usize>> = (0..n_waves)
            .map(|w| {
                let entries: Vec<usize> = (0..nl).filter(|&i| depth(i) == w).collect();
                assert!(entries.len() <= MAXST, "wave {w}: more than {MAXST} level entries");
                entries
            })
            .collect();
        // dispatch tables: per entry its wake list's (one entry, its slices of the slot run this frame, cascade.wgsl
        // picking the slot from the frame's stamp, at most the slices the schedule grants it: list.y, written each
        // frame; its scratch beside those of its wave's other entries), then the work-list chunks'. A frame lists each
        // texel at most once (a full update every texel), each entry's two segments over whole workgroups, and each
        // wave ends in at most one partial chunk.
        let full_groups: u64 = init.info.iter().map(|c| (c.n as u64 * (c.r * c.r) as u64).div_ceil(64) + 2).sum();
        let wave_max = full_groups.div_ceil(CHUNK_GROUPS as u64) as usize + n_waves;
        let align = device.limits().min_uniform_buffer_offset_alignment as u64;
        let wave_stride = (std::mem::size_of::<WaveUniform>() as u64).div_ceil(align) * align;
        let wave_ub = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cascade dispatches"),
            size: wave_stride * (nl + wave_max) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        for wv in &waves {
            for (j, &i) in wv.iter().enumerate() {
                let c = &cascades[i];
                let cap = c.info.n * crate::lod::units_per_probe(c.info.r);
                let mut u = WaveUniform::zeroed();
                u.n = [1, wake_lay.at, wake_lay.stride, wake_lay.hdr];
                u.ch = [0, WAKE_GROUPS, scr0 + j as u32 * WAKE_GROUPS * 64 * SCR_WORDS, 0];
                u.seg[0] = CascUniform { wg0: 0, list: [0, cap, 2, 0], ..c.u };
                queue.write_buffer(&wave_ub, i as u64 * wave_stride, bytemuck::bytes_of(&u));
            }
        }
        let wave_bg = bind_group(
            device,
            "cascade",
            &casc_layout,
            &[
                wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &wave_ub, offset: 0, size: wave_size }),
                par.as_entire_binding(),
                rad.as_entire_binding(),
                work.as_entire_binding(),
            ],
        );
        let wake_args_layout = layout(device, "wake args", &[storage_entry(0, true), storage_entry(1, false), uniform_entry(2)]);
        let wake_args_u = uniform_init(device, "wake args", &WakeArgsUniform::zeroed());
        let wake_args_bg = bind_group(
            device,
            "wake args",
            &wake_args_layout,
            &[work.as_entire_binding(), wake_args.as_entire_binding(), wake_args_u.as_entire_binding()],
        );
        let wake_args_pipe = compute_pipeline(device, "wake args", || src("wake_args.wgsl").to_string(), &[&wake_args_layout]);

        let r0 = init.info[0].r;
        let mut movers = crate::movers::MoverGpu::new(device, init.movers.as_ref(), r0, mover_pn_at, n_total);
        let mk_g0 = |label: &str, irr_b: &wgpu::Buffer, rad_b: &wgpu::Buffer| {
            bind_group_skip(
                device,
                label,
                &g0_layout,
                &[
                    frame.as_entire_binding(),
                    pos.as_entire_binding(), // binding 1: unused (skipped)
                    pos.as_entire_binding(),
                    pos.as_entire_binding(), // binding 3: unused (skipped)
                    irr_b.as_entire_binding(),
                    wgpu::BindingResource::TextureView(&sdf_vol_view),
                    wgpu::BindingResource::TextureView(&sdf_mat_view),
                    wgpu::BindingResource::Sampler(&sdf_samp),
                    entries_u.as_entire_binding(),
                    levels_u.as_entire_binding(),
                    rad_b.as_entire_binding(),
                    movers.u.as_entire_binding(),
                    wgpu::BindingResource::TextureView(&sdf_dense_view),
                    pos.as_entire_binding(), // binding 13: unused (skipped)
                    pos.as_entire_binding(), // binding 14: unused (skipped)
                    fields.u.as_entire_binding(),
                    wgpu::BindingResource::TextureView(&fields.pool_view),
                    fields.data.as_entire_binding(),
                    need.as_entire_binding(),
                ],
                &[1, 3, 13, 14],
            )
        };
        let g0 = mk_g0("g0", &irr, &rad);
        let g0_casc = mk_g0("g0 casc", &irr, &dummy);
        let g0_irr = mk_g0("g0 irr", &dummy, &rad);
        let irr_u = uniform_init(device, "irr u", &IrrUniform::zeroed());
        let irr_u_near = uniform_init(device, "irr u near", &IrrUniform::zeroed());
        let irr_bg = bind_group(
            device,
            "irr",
            &irr_layout,
            &[irr.as_entire_binding(), irr_u.as_entire_binding(), work.as_entire_binding(), near_buf.as_entire_binding()],
        );
        let irr_bg_near = bind_group(
            device,
            "irr near",
            &irr_layout,
            &[irr.as_entire_binding(), irr_u_near.as_entire_binding(), work.as_entire_binding(), near_buf.as_entire_binding()],
        );
        let near_u = uniform_init(device, "near u", &[0u32; 4]);
        let near_bg = bind_group(
            device,
            "near",
            &near_layout,
            &[near_u.as_entire_binding(), work.as_entire_binding(), near_buf.as_entire_binding()],
        );
        // the wake lists' irradiance, near field and near irradiance read their lists and counts from the work buffer
        let irr_u_wake = uniform_init(device, "irr u wake", &IrrUniform::zeroed());
        let irr_bg_wake = bind_group(
            device,
            "irr wake",
            &irr_layout,
            &[irr.as_entire_binding(), irr_u_wake.as_entire_binding(), work.as_entire_binding(), near_buf.as_entire_binding()],
        );
        let irr_u_wake_near = uniform_init(device, "irr u wake near", &IrrUniform::zeroed());
        let irr_bg_wake_near = bind_group(
            device,
            "irr wake near",
            &irr_layout,
            &[irr.as_entire_binding(), irr_u_wake_near.as_entire_binding(), work.as_entire_binding(), near_buf.as_entire_binding()],
        );
        let near_u_wake = uniform_init(device, "near u wake", &[0u32; 4]);
        let near_bg_wake = bind_group(
            device,
            "near wake",
            &near_layout,
            &[near_u_wake.as_entire_binding(), work.as_entire_binding(), near_buf.as_entire_binding()],
        );
        let lod = {
            let lv: Vec<(f32, &[[f32; 4]], [usize; 3], u32)> = (0..nl)
                .map(|i| (init.info[i].s, init.pos[i].as_slice(), init.dims[i].map(|d| d.max(1) as usize), crate::lod::units_per_probe(init.info[i].r)))
                .collect();
            let par: Vec<Option<Vec<i32>>> = (0..nl)
                .map(|i| init.links.get(i).filter(|l| !l.is_empty()).map(|l| l.iter().flat_map(|p| p.idx).collect()))
                .collect();
            let mut lod = crate::lod::Lod::new(&lv, &par, &init.mins, &vec![None; nl], nls);
            for e in nls..nl {
                lod.set_inner(e, Some(inner_box(&lx, e, nls)));
            }
            lod.set_shells(&init.info.iter().map(|c| (c.start, c.end, c.r)).collect::<Vec<_>>());
            lod
        };

        // ray hits on a mover take its irradiance from the mover's own probes (as the viewer does), not from world
        // probes, which see the mover itself: a bright mover would light itself (gi-showcase reflector card: red 2x)
        let casc_src = {
            let p = prelude.clone();
            move || {
                let text = p.text().replace(crate::movers::MOVER_STUB, &src("mover_lookup.wgsl"));
                format!("{}\n{}\n{}", text, src("hit.wgsl"), src("cascade.wgsl"))
                    .replace("const CONE_K: f32 = 0.;", &format!("const CONE_K: f32 = {:?};", std::env::var("CASC_CONE").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0)))
                    .replace("const SEAM_CACHE: bool = true;", &format!("const SEAM_CACHE: bool = {};", p.seam_cache()))
            }
        };
        let casc_pipe_b = std::env::var("CASC_AB").ok().map(|ab| {
            let base = casc_src.clone();
            let src = move || {
                let mut t = base();
                for sub in ab.split("&&&") {
                    let (a, b) = sub.split_once("=>").expect("CASC_AB='from=>to'");
                    assert!(t.contains(a), "CASC_AB: '{a}' not found in the cascade source");
                    t = t.replace(a, b);
                }
                t
            };
            (
                compute_pipeline_entry(device, "cascade B", src.clone(), "main", &[&g0_layout, &casc_layout]),
                compute_pipeline_entry(device, "cascade shade B", src, "shade", &[&g0_layout, &casc_layout]),
            )
        });
        let casc_pipe = (
            compute_pipeline_entry(device, "cascade", casc_src.clone(), "main", &[&g0_layout, &casc_layout]),
            compute_pipeline_entry(device, "cascade shade", casc_src, "shade", &[&g0_layout, &casc_layout]),
        );
        let p = prelude.clone();
        let vis = prelude.vis_cache().then(|| {
            // the probes with work: [workgroups, 1, 1, count, indices..], written by the scan, read by the marches and
            // as their dispatch size
            let list = storage_init_usage(device, "light vis list", &{ let mut v = vec![0u32; 4 + (n_total + n_mv) as usize]; (v[1], v[2]) = (1, 1); v }, wgpu::BufferUsages::INDIRECT);
            let src = std::sync::Arc::new(move || format!("{}\n{}", p.text(), src("light_vis.wgsl")));
            let [scan, march] = [("light vis scan", "scan", 0u32), ("light vis", "main", 1)].map(|(label, entry, b)| {
                let l = layout(device, label, &[storage_entry(b, b == 1)]);
                let bg = bind_group_skip(device, label, &l, &[list.as_entire_binding(), list.as_entire_binding()], &[1 - b]);
                let s = src.clone();
                (compute_pipeline_entry(device, label, move || s(), entry, &[&g0_layout, &l]), bg)
            });
            VisPasses { list, scan, march }
        });
        let p = prelude.clone();
        let irr_pipe = compute_pipeline(device, "irradiance", move || format!("{}\n{}", p.text(), src("irradiance.wgsl")), &[&g0_layout, &irr_layout]);
        let p = prelude.clone();
        let near_pipe = compute_pipeline(
            device,
            "near field",
            move || format!("{}\n{}\n{}", p.text().replace(crate::movers::MOVER_STUB, &src("mover_lookup.wgsl")), src("hit.wgsl"), src("near_field.wgsl")),
            &[&g0_layout, &near_layout],
        );
        movers.build_passes(device, &prelude, &g0_layout, &irr);
        let diag = (0..3).map(|a| (init.bounds.1[a] - init.bounds.0[a]).powi(2)).sum::<f32>().sqrt();
        let bias = match init.voxel {
            Some(h) => (0.5 * h).max(0.005),
            None => 0.005,
        };

        Self {
            prelude,
            cascades,
            waves,
            chunks: Vec::new(),
            wave_ub,
            wave_bg,
            wave_stride,
            wave_max,
            scr0,
            wake_lay,
            wake_args,
            wake_args_pipe,
            wake_args_bg,
            wake_args_u,
            irr_bg_wake,
            irr_u_wake,
            irr_bg_wake_near,
            irr_u_wake_near,
            near_bg_wake,
            near_u_wake,
            par,
            frame,
            g0_layout,
            g0,
            g0_casc,
            g0_irr,
            casc_pipe,
            casc_pipe_b,
            irr_pipe,
            vis,
            vis_frame: 0,
            vis_last: [[0.0; 12]; N_SLOTS],
            vis_moved: [0; N_SLOTS],
            vis_dyn_since: [0; N_SLOTS],
            vis_geo: 0,
            vis_time: f32::NAN,
            vis_dyn_time: init.prelude.dynamic_animated(),
            vis_untracked: std::env::var("MOVED_NOW").is_ok_and(|v| v == "0"),
            n_slots: 9,
            irr_bg,
            movers,
            fields,
            irr_bg_near,
            irr_u,
            irr_u_near,
            near_pipe,
            near_bg,
            near_u,
            work,
            need,
            need_len,
            need_rb,
            reset_pipe,
            reset_bg,
            reset_list,
            reset_u,
            reset_pending: vec![],
            n_reset: 0,
            reset_ran: std::sync::atomic::AtomicBool::new(false),
            age: storage_zeroed(device, "probe age", (n_total as u64 * 4).max(16)),
            age_last: vec![0; n_total as usize],
            age_frame: 1,
            lod,
            bases,
            plan: Plan::Full { near_all: 0 },
            full_key: None,
            texel_ema: 0.0,
            texel_budget: 0,
            ring_ms: (0.0, 0.0),
            fresh_texels: 0,
            lod_u: [[0.0; 4]; 2],
            lod_stats: Vec::new(),
            n_total,
            grid: (init.dims[0], init.grid_min, init.s0),
            static_lights,
            bias,
            t_max: (diag * 1.5).max(30.0),
            rings,
            cpu_sdf: init.cpu_sdf.lock().unwrap().take(),
            lx,
            entries_u,
            pn_buf: pos,
            index_at: need_len as u32,
            near_base,
            rings_cam: None,
            rings_view: None,
        }
    }

    /// Probe rings: move the stacks' windows with the camera (rings.rs) and upload what changed: the moved entries'
    /// slots (positions, normals), cell index, parent links and window origin, and the selection boxes.
    /// `us`: the nominal CPU µs the rings' snaps may take this frame (None: every cell they took in); the probes they
    /// give take their texels from the frame's cascade budget first, the coarsest levels' first (rings.rs `follow`).
    /// Returns the nominal µs taken.
    pub fn follow_rings(&mut self, queue: &wgpu::Queue, cam: [f32; 3], view: Option<crate::rings::View>, us: Option<f64>) -> f64 {
        self.ring_ms = (0.0, 0.0);
        self.fresh_texels = 0;
        self.rings.snapped = (0.0, 0);
        // the resets encode ran are done; ones it did not run (pipelines not ready) stay listed
        if self.reset_ran.swap(false, std::sync::atomic::Ordering::Relaxed) {
            self.reset_pending.clear();
        }
        self.n_reset = self.reset_pending.len() as u32;
        if self.rings.single || (self.rings_cam == Some(cam) && self.rings_view == view && !self.rings.pending()) {
            return 0.0;
        }
        self.rings_cam = Some(cam);
        self.rings_view = view;
        let c = bevy::math::Vec3::from_array(cam);
        let t0 = bevy::platform::time::Instant::now();
        let probe_texels: Vec<u64> = self.cascades.iter().map(|c| c.info.r as u64 * c.info.r as u64).collect();
        let budget = us.map(|us| crate::rings::SnapBudget { us, texels: self.texel_budget.max(MIN_TEXELS), probe_texels: &probe_texels });
        let (moved, relinked) = match &self.cpu_sdf {
            Some(geo) => self.rings.follow(geo, c, view, budget),
            None => (vec![], vec![]),
        };
        if us.is_some() {
            self.fresh_texels = self.rings.snapped.1;
        }
        let t1 = bevy::platform::time::Instant::now();
        let n = self.n_total as u64;
        let nls = self.rings.nls;
        for (e, fresh) in &moved {
            let e = *e;
            let gb = self.bases[e];
            let (slots, cells) = self.rings.entries[e].take_dirty();
            let kept = self.rings.entries[e].take_kept();
            let en = &self.rings.entries[e];
            let v4 = |v: &bevy::math::Vec3, w: f32| [v.x, v.y, v.z, w];
            // only what changed: runs of slots (positions, normals) and of index cells, merged across gaps of up to
            // 4 KB (the CPU copy is current, so a gap rewrites what the GPU holds; fewer, larger writes)
            for (k0, len) in runs_gap(&slots, 256) {
                let r = k0 as usize..k0 as usize + len;
                let pos: Vec<[f32; 4]> = en.pos[r.clone()].iter().map(|p| v4(p, 1.0)).collect();
                let nrm: Vec<[f32; 4]> = en.nrm[r].iter().map(|p| v4(p, 0.0)).collect();
                queue.write_buffer(&self.pn_buf, (gb + k0) as u64 * 16, bytemuck::cast_slice(&pos));
                queue.write_buffer(&self.pn_buf, (n + (gb + k0) as u64) * 16, bytemuck::cast_slice(&nrm));
                queue.write_buffer(&self.cascades[e].pos, k0 as u64 * 16, bytemuck::cast_slice(&pos));
            }
            let ib = (self.index_at + self.lx.b[e][3] as u32) as u64;
            for (t0, len) in runs_gap(&cells, 1024) {
                let idx: Vec<i32> =
                    en.slot_of[t0 as usize..t0 as usize + len].iter().map(|&k| if k < 0 { -1 } else { k + gb as i32 }).collect();
                queue.write_buffer(&self.need, (ib + t0 as u64) * 4, bytemuck::cast_slice(&idx));
            }
            let m = self.rings.min(e);
            let t = en.torus();
            self.lx.d[e] = [m.x, m.y, m.z, 0.0];
            self.lx.o[e] = [t.x, t.y, t.z, 0];
            let (lo, hi) = self.rings.lattice(e);
            self.lx.lo[e] = [lo.x, lo.y, lo.z, 0];
            self.lx.hi[e] = [hi.x, hi.y, hi.z, 0];
            self.lod.reset_entry(e, &en.pos, m.to_array(), fresh);
            // a slot that took in a new cell starts over on the GPU too (ring_reset.wgsl, before the frame's passes);
            // one that took back the cell it last held keeps its light visibility words (RESET_KEEP)
            self.reset_pending.extend(fresh.iter().map(|&k| gb + k | if kept.binary_search(&k).is_ok() { RESET_KEEP } else { 0 }));
        }
        if self.reset_pending.len() as u32 != self.n_reset {
            // a slot listed twice (resets not yet run) is reset once, in full if either listing is: the list never
            // outgrows the probes
            if self.reset_pending.len() > self.n_total as usize {
                self.reset_pending.sort_unstable_by_key(|&v| (v & !RESET_KEEP, v & RESET_KEEP));
                self.reset_pending.dedup_by_key(|v| *v & !RESET_KEEP);
            }
            self.n_reset = self.reset_pending.len() as u32;
            queue.write_buffer(&self.reset_list, 0, bytemuck::cast_slice(&self.reset_pending));
            queue.write_buffer(&self.reset_u, 0, bytemuck::bytes_of(&self.n_reset));
        }
        for &e in &relinked {
            let changed = self.rings.entries[e].take_dirty_links();
            let en = &self.rings.entries[e];
            if !en.links.is_empty() && !changed.is_empty() {
                // parent indices are the parent entry's slots (cascade.wgsl adds its base); only the changed links
                for (k0, len) in runs_gap(&changed, 64) {
                    let r = k0 as usize..k0 as usize + len;
                    let at = (self.bases[e] + k0) as u64 * std::mem::size_of::<ParentLink>() as u64;
                    queue.write_buffer(&self.par, at, bytemuck::cast_slice(&en.links[r]));
                }
                self.lod.update_parents(e, &changed, &en.links);
            }
        }
        let (lo, hi) = ring_edges(&self.rings, c);
        self.lx.ring_lo = lo;
        self.lx.ring_hi = hi;
        for e in nls..self.cascades.len() {
            self.lod.set_inner(e, Some(inner_box(&self.lx, e, nls)));
        }
        queue.write_buffer(&self.entries_u, 0, bytemuck::bytes_of(&self.lx));
        self.ring_ms = ((t1 - t0).as_secs_f64() * 1e3, t1.elapsed().as_secs_f64() * 1e3);
        self.rings.snapped.0
    }

    /// Decide this frame's update: a full update when LOD is off, on the first LOD frame and
    /// whenever bounce/lightOn change; otherwise only the active, scheduled probes. A full update ends with the near
    /// field of every coarse probe: a coarse probe's irradiance covers [0, start) only through it (near_field.wgsl),
    /// and lookups read coarse levels with LOD off too (the irradiance fallback). Uploads the work list and per-pass
    /// uniforms.
    pub fn prepare(&mut self, queue: &wgpu::Queue, bounce: bool, light_on: bool, lp: &LodParams) {
        let nl = self.cascades.len();
        let want = lp.on && nl > 1;
        let key = (bounce, light_on);
        let near_base = self.near_base;
        let full = |s: &Self| s.cascades.iter().map(|c| [c.info.n, c.info.n, c.info.n]).collect::<Vec<_>>();
        if !want || self.full_key != Some(key) {
            let near_all = self.n_total - near_base;
            // with LOD off every frame is full: the list and its uniforms stay from the last one
            let listed = matches!(self.plan, Plan::Full { near_all: n } if n == near_all);
            if near_all > 0 && !listed {
                let list: Vec<u32> = (near_base..self.n_total).map(|g| g << 1).collect();
                queue.write_buffer(&self.work, 0, bytemuck::cast_slice(&list));
                queue.write_buffer(&self.near_u, 0, bytemuck::cast_slice(&[0u32, near_all, near_base, 0]));
                let iu = IrrUniform { list: [0, near_all, 1, 1], near: [near_base, 0, 0, 0] };
                queue.write_buffer(&self.irr_u_near, 0, bytemuck::bytes_of(&iu));
            }
            for c in &mut self.cascades {
                c.u.list = [0; 4];
            }
            self.write_waves(queue, None);
            queue.write_buffer(&self.irr_u, 0, bytemuck::bytes_of(&IrrUniform::zeroed()));
            self.plan = Plan::Full { near_all };
            self.full_key = if want { Some(key) } else { None };
            if !want {
                self.lod.reset();
            }
            self.lod_u = [[0.0; 4]; 2];
            self.lod_stats = full(self);
            // a full update's texels, so the cost per texel the budget takes from the smoothed timings counts them
            let t: u64 = self.cascades.iter().map(|c| c.info.n as u64 * (c.info.r * c.info.r) as u64).sum();
            self.texel_ema += (t as f64 - self.texel_ema) * if self.texel_ema == 0.0 { 1.0 } else { 0.05 };
            if lp.track_age {
                self.age_last.fill(self.age_frame);
            }
            return;
        }
        let r = lp.r.max(0.25);
        self.lod.update_active(lp.cam, r);
        if let Some(st) = self.need_rb.take() {
            if std::env::var_os("LOD_DEBUG").is_some() {
                let pr = &st[..4 * self.n_total as usize];
                let mx = pr.chunks(4).map(|p| p[0].max(p[1]).max(p[2])).max().unwrap_or(0);
                let rec = |c: usize| pr.iter().skip(c).step_by(4).filter(|&&x| x + 16 > mx).count();
                eprintln!("NEED max {mx} recent direct {} bounce {} changed {}", rec(0), rec(1), rec(2));
            }
            self.lod.apply_marks(&st, &self.bases, self.n_total);
            self.movers.apply_marks(&st[4 * self.n_total as usize + self.wake_lay.nl as usize..], self.lod.ref_stamp);
        }
        // the probes a moving object came within reach of update now (the fields were posed for this frame first)
        self.lod.mark_moved(&self.fields.moved);
        // the texel budget: budget_ms of GPU time at the measured cost per texel (the passes' smoothed ms over the texels
        // listed, smoothed alike), taken only while enough texels run that the passes' fixed costs don't count as the
        // texels' (half the floor: a budget at the floor lists a little less than it and must still be able to rise);
        // without timings, at the nominal cost (TEXELS_PER_MS). An in-process A/B (CASC_AB) keeps the nominal
        // one: its two sides alternate frames, and a budget measured over both would list each side's texels at the
        // other's cost.
        let nominal = (lp.budget_ms * TEXELS_PER_MS) as u64;
        let floor = nominal as f64 * BUDGET_FLOOR;
        match lp.update_ms.filter(|&m| m > 0.0 && self.texel_ema >= 0.5 * floor) {
            Some(ms) if self.casc_pipe_b.is_none() => {
                self.texel_budget = (lp.budget_ms * self.texel_ema / ms).clamp(floor, MAX_TEXELS as f64) as u64;
            }
            _ if self.texel_budget == 0 || lp.update_ms.is_none() || self.casc_pipe_b.is_some() => self.texel_budget = nominal,
            _ => {}
        }
        // the probes the rings snapped this frame were given their texels first (follow_rings), and the movers' theirs
        let first = self.fresh_texels + self.movers.due;
        let w = self.lod.schedule(lp.rr, lp.rate.max(1.0), lp.vis, &self.bases, Some(if first > 0 { self.texel_budget.saturating_sub(first).max(MIN_TEXELS) } else { self.texel_budget }));
        self.texel_ema += ((w.texels + self.movers.due) as f64 - self.texel_ema) * if self.texel_ema == 0.0 { 1.0 } else { 0.05 };
        queue.write_buffer(&self.work, 0, bytemuck::cast_slice(&w.list));
        for (i, c) in self.cascades.iter_mut().enumerate() {
            c.u.list = [w.seg[i].0, w.seg[i].1, 1, 0];
        }
        self.write_waves(queue, Some((&w.seg, &w.sub)));
        let iu = IrrUniform { list: [w.irr.0, w.irr.1, 1, 0], near: [near_base, 0, 0, 0] };
        queue.write_buffer(&self.irr_u, 0, bytemuck::bytes_of(&iu));
        let iu = IrrUniform { list: [w.near.0, w.near.1, 1, 1], near: [near_base, 0, 0, 0] };
        queue.write_buffer(&self.irr_u_near, 0, bytemuck::bytes_of(&iu));
        queue.write_buffer(&self.near_u, 0, bytemuck::cast_slice(&[w.near.0, w.near.1, near_base, 0]));
        let cam = self.lod.last_cam.unwrap_or(lp.cam);
        // w: the stamp shaders write into `need` this frame (0 = don't mark)
        let stamp = if lp.vis > 0 { w.stamp as f32 } else { 0.0 };
        self.lod_u = [[cam[0], cam[1], cam[2], r], [1.0, 0.25, lp.hit_c0 as u32 as f32, stamp]];
        // the wake slot this frame runs (cascade.wgsl: stamp % WAKE_SLOTS), its lists and counters for the passes
        // that read them
        let wake = (lp.vis > 0).then(|| w.stamp % WAKE_SLOTS);
        if let Some(slot) = wake {
            let wl = self.wake_lay;
            let (lists, nl) = (wl.list(slot), wl.nl);
            let iu = IrrUniform { list: [lists + wl.n_units, wl.n_total, 1, 0], near: [near_base, wl.counter(slot, nl) + 1, 0, 0] };
            queue.write_buffer(&self.irr_u_wake, 0, bytemuck::bytes_of(&iu));
            let near_at = lists + wl.n_units + wl.n_total;
            let iu = IrrUniform { list: [near_at, wl.n_total, 1, 1], near: [near_base, wl.counter(slot, nl + 1) + 1, 0, 0] };
            queue.write_buffer(&self.irr_u_wake_near, 0, bytemuck::bytes_of(&iu));
            queue.write_buffer(&self.near_u_wake, 0, bytemuck::cast_slice(&[near_at, wl.n_total, near_base, wl.counter(slot, nl + 1) + 1]));
            let mut au = WakeArgsUniform { h: [wl.counter(slot, 0), nl, 0, 0], ..WakeArgsUniform::zeroed() };
            // each entry's wake list runs at most the slices the schedule granted it (cascade.wgsl: list.y)
            let list_y = std::mem::offset_of!(WaveUniform, seg) + std::mem::offset_of!(CascUniform, list) + 4;
            // (and at most the slices of its scratch's WAKE_GROUPS workgroups)
            for (i, c) in self.cascades.iter().enumerate() {
                let ipw = 64 / crate::lod::unit_texels(c.info.r);
                let grant = w.wake[i].min(c.info.n * crate::lod::units_per_probe(c.info.r)).min(WAKE_GROUPS * ipw);
                au.ipw[i / 4][i % 4] = ipw;
                au.cap[i / 4][i % 4] = grant;
                queue.write_buffer(&self.wave_ub, i as u64 * self.wave_stride + list_y as u64, bytemuck::bytes_of(&grant));
            }
            queue.write_buffer(&self.wake_args_u, 0, bytemuck::bytes_of(&au));
        }
        self.need_rb.want = lp.vis > 0;
        self.lod_stats = (0..nl).map(|i| [self.cascades[i].info.n, self.lod.grids[i].n_act as u32, w.seg[i].1]).collect();
        if std::env::var_os("LOD_DEBUG").is_some() {
            eprintln!("LOD texels {} budget {} wake {:?} cam {:?} R {r} stats {:?} sub {:?} need {:?} irr {:?} near {:?}", w.texels, self.texel_budget, w.wake, cam, self.lod_stats, w.sub.iter().map(|s| s.1).collect::<Vec<_>>(), self.lod.grids.iter().map(|g| (g.n_direct, g.n_need)).collect::<Vec<_>>(), w.irr, w.near);
        }
        if lp.track_age {
            for (i, &(o, n)) in w.seg.iter().enumerate() {
                for &e in &w.list[o as usize..(o + n) as usize] {
                    self.age_last[(self.bases[i] + (e >> 2) / crate::lod::units_per_probe(self.cascades[i].info.r)) as usize] = self.age_frame;
                }
            }
        }
        self.plan = Plan::Lod { seg: w.seg, irr: w.irr, near: w.near, wake };
    }

    /// The waves' entry tables for this frame: each entry over whole workgroups, as many invocations as its texels
    /// (`seg`: the LOD work list's per-entry (offset, slices) and (offset, sub-units), each list a segment of its own;
    /// None: every probe).
    /// Each wave's work lists run in chunks of at most CHUNK_GROUPS workgroups, a table each (`chunks`, `wave_ub`
    /// after the wake lists' tables).
    fn write_waves(&mut self, queue: &wgpu::Queue, seg: Option<(&[(u32, u32)], &[(u32, u32)])>) {
        let st = crate::lod::SUB_TEXELS;
        let stride = self.wave_stride as usize;
        let mut recs: Vec<u8> = Vec::new();
        self.chunks.clear();
        for (w, wv) in self.waves.iter().enumerate() {
            let mut u = WaveUniform::zeroed();
            let (mut groups, mut n) = (0u32, 0usize);
            for &i in wv {
                let c = &self.cascades[i];
                let parts = match seg {
                    Some((seg, sub)) => [(seg[i].1 * crate::lod::unit_texels(c.info.r), c.u.list), (sub[i].1 * st, [sub[i].0, sub[i].1, 1, st])],
                    None => [(c.info.n * c.info.r * c.info.r, c.u.list), (0, [0; 4])],
                };
                for (count, list) in parts {
                    if count == 0 {
                        continue;
                    }
                    u.seg[n] = CascUniform { wg0: groups, list, ..c.u };
                    n += 1;
                    groups += count.div_ceil(64);
                }
            }
            u.n = [n as u32, self.wake_lay.at, self.wake_lay.stride, self.wake_lay.hdr];
            let mut g = 0;
            while g < groups {
                let c = (groups - g).min(CHUNK_GROUPS);
                u.ch = [g, c, self.scr0, 0];
                let at = self.chunks.len() * stride;
                assert!(self.chunks.len() < self.wave_max, "cascade chunks beyond {}", self.wave_max);
                recs.resize(at + stride, 0);
                recs[at..at + std::mem::size_of::<WaveUniform>()].copy_from_slice(bytemuck::bytes_of(&u));
                self.chunks.push((w, c));
                g += c;
            }
        }
        if !recs.is_empty() {
            queue.write_buffer(&self.wave_ub, self.cascades.len() as u64 * self.wave_stride, &recs);
        }
    }

    /// Probe-age overlay: upload each probe's frames since its last update and its LOD state (call once per frame
    /// after `prepare`, also while the cascades are frozen).
    pub fn upload_age(&mut self, queue: &wgpu::Queue) {
        const ACTIVE: u32 = 1 << 10;
        const FAR: u32 = 1 << 11;
        let now = self.age_frame;
        let mut st: Vec<u32> = self.age_last.iter().map(|&l| (now - l).min(1023)).collect();
        match self.plan {
            Plan::Full { .. } => st.iter_mut().for_each(|s| *s |= ACTIVE),
            Plan::Lod { .. } => {
                for (i, &b) in self.bases.iter().enumerate() {
                    for (k, far) in self.lod.active(i) {
                        st[(b + k) as usize] |= ACTIVE | if far { FAR } else { 0 };
                    }
                }
            }
        }
        queue.write_buffer(&self.age, 0, bytemuck::cast_slice(&st));
        self.age_frame += 1;
    }

    /// Frame number and light-move stamps for the light visibility cache (common.wgsl Frame: sun_col.w = this frame,
    /// the frame each light last moved in light_col[i].w, sun_dir.w and rects[4i + 3].w), and the split of the lights
    /// into static and dynamic (num_rects.y: the dynamic lights' bits; z, w: the frame since which a cached static or
    /// dynamic shadow factor is current), and the frame the moving geometry last changed (static_lights.y),
    /// and whether it changes other than as the mesh movers list (z).
    pub fn vis_stamps(&mut self, u: &mut crate::gpu_util::FrameUniform) {
        self.vis_frame += 1;
        let mut cur = [[0.0f32; 12]; N_SLOTS];
        for i in 0..(u.num_lights as usize).min(MAX_LIGHTS) {
            cur[i][..4].copy_from_slice(&u.light_pos_r[i]);
        }
        let on = (u.sun_col[0] + u.sun_col[1] + u.sun_col[2] > 0.0) as u32 as f32;
        cur[8][..5].copy_from_slice(&[u.sun_dir[0], u.sun_dir[1], u.sun_dir[2], on, u.sun_ext[0]]);
        let nr = (u.num_rects[0] as usize).min(MAX_RECTS);
        self.n_slots = 9 + nr as u32;
        for i in 0..nr {
            for j in 0..3 {
                cur[9 + i][4 * j..4 * j + 3].copy_from_slice(&u.rects[4 * i + j][..3]);
            }
        }
        let f = self.vis_frame;
        for i in 0..N_SLOTS {
            if cur[i] != self.vis_last[i] {
                if f - self.vis_moved[i] >= DYN_HOLD {
                    self.vis_dyn_since[i] = f;
                }
                self.vis_last[i] = cur[i];
                self.vis_moved[i] = f;
            }
        }
        // A cached sum is current once it postdates every change of its set of lights (a light turns dynamic when it
        // moves, static DYN_HOLD frames after its last move) and every move of a light in it.
        let (mut mask, mut since_s, mut since_d) = (0u32, 1u32, 1u32);
        for i in 0..N_SLOTS {
            let m = self.vis_moved[i];
            if f - m < DYN_HOLD {
                mask |= 1 << i;
                since_s = since_s.max(self.vis_dyn_since[i]);
                since_d = since_d.max(m);
            } else {
                since_s = since_s.max(m + DYN_HOLD);
                since_d = since_d.max(m + DYN_HOLD);
            }
        }
        u.num_rects[1] = mask;
        u.num_rects[2] = since_s;
        u.num_rects[3] = since_d;
        for i in 0..MAX_LIGHTS {
            u.light_col[i][3] = self.vis_moved[i] as f32;
        }
        u.sun_dir[3] = self.vis_moved[8] as f32;
        for i in 0..MAX_RECTS {
            u.rects[4 * i + 3][3] = self.vis_moved[9 + i] as f32;
        }
        u.sun_col[3] = self.vis_frame as f32;
        // a mover moved, turned on or off (the fields' list, posed earlier this frame), or the time changed where
        // scene_dynamic reads it
        let t_moved = self.vis_dyn_time && u.time != self.vis_time;
        self.vis_time = u.time;
        if t_moved || !self.fields.moved.is_empty() || self.vis_untracked {
            self.vis_geo = f;
        }
        u.static_lights[1] = self.vis_geo;
        u.static_lights[2] = (self.vis_dyn_time || self.vis_untracked) as u32;
    }

    /// Call after the frame's command buffers were submitted (maps the contribution-mark readback).
    pub fn after_submit(&mut self) {
        self.need_rb.after_submit();
    }

    /// Encode one solver update: cascades top-down, then probe integration (and, with LOD, the near field of the
    /// coarse probes).
    pub fn encode(&self, enc: &mut wgpu::CommandEncoder, timer: &mut GpuTimer) {
        let (Some(casc_pipe), Some(casc_shade), Some(irr_pipe), Some(near_pipe), Some(reset_pipe)) =
            (self.casc_pipe.0.get(), self.casc_pipe.1.get(), self.irr_pipe.get(), self.near_pipe.get(), self.reset_pipe.get())
        else {
            return;
        };
        let lod = match &self.plan {
            Plan::Lod { seg, irr, near, .. } => Some((seg, *irr, *near)),
            Plan::Full { .. } => None,
        };
        // this frame's wake slot, with its dispatch sizes pass
        let wake = match self.plan {
            Plan::Lod { wake: Some(slot), .. } => self.wake_args_pipe.get().map(|p| (slot, p)),
            _ => None,
        };
        let wake_args = |enc: &mut wgpu::CommandEncoder, timer: &mut GpuTimer, label: &str| {
            if let Some((_, p)) = &wake {
                serial_barrier(enc);
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes: timer.writes(label) });
                pass.set_pipeline(p);
                pass.set_bind_group(0, &self.wake_args_bg, &[]);
                pass.dispatch_workgroups((self.wake_lay.nl + 3).div_ceil(64), 1, 1);
            }
        };
        if self.n_reset > 0 {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("ring reset"), timestamp_writes: None });
            pass.set_pipeline(&reset_pipe);
            pass.set_bind_group(0, &self.reset_bg, &[]);
            dispatch_1d(&mut pass, self.n_reset);
            self.reset_ran.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        // last frame's marks (view and cascades); this frame's wake counters follow them (below)
        let rb = if lod.is_some() { self.need_rb.copy(enc, &self.need) } else { None };
        if let Some(rb) = rb {
            let n = 4 * MV_MARK_WORDS as u64;
            self.need_rb.copy_extra(enc, rb, &self.need, 4 * self.need_len as u64 - n, 4 * self.wake_lay.nl as u64, n);
        }
        let irr_count = match lod {
            Some((_, irr, _)) => irr.1,
            None => self.n_total,
        };
        if let Some((v, scan, march)) = self.vis.as_ref().and_then(|v| Some((v, v.scan.0.get()?, v.march.0.get()?))) {
            enc.clear_buffer(&v.list, 0, Some(4));
            enc.clear_buffer(&v.list, 12, Some(4));
            serial_barrier(enc);
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("light vis"), timestamp_writes: timer.writes("light vis") });
            // which of the world and mover probes have work, then those (light_vis.wgsl: blocked bits for the base
            // probes, shadow factors for all)
            pass.set_pipeline(&scan);
            pass.set_bind_group(0, &self.g0, &[]);
            pass.set_bind_group(1, &v.scan.1, &[]);
            dispatch_1d(&mut pass, self.n_total + self.movers.probes());
            pass.set_pipeline(&march);
            pass.set_bind_group(1, &v.march.1, &[]);
            pass.dispatch_workgroups_indirect(&v.list, 0);
        }
        wake_args(enc, timer, "wake sizes");
        // top-down: each wave's entries read their parent entries, written by earlier waves; per wave its work-list
        // chunks, then its entries' wake lists of this frame (their slices that already ran from the work list skip),
        // each as the trace and merge, then the shading of its hits, which reads that dispatch's scratch
        let casc_b = self.casc_pipe_b.as_ref().filter(|_| self.vis_frame % 2 == 1).and_then(|(a, s)| Some((a.get()?, s.get()?)));
        let b = if casc_b.is_some() { " B" } else { "" };
        let (casc_pipe, casc_shade) = casc_b.unwrap_or((casc_pipe, casc_shade));
        let nl = self.cascades.len();
        for (w, wv) in self.waves.iter().enumerate() {
            let chunks: Vec<(usize, u32)> = self.chunks.iter().enumerate().filter(|c| c.1 .0 == w).map(|(d, c)| (nl + d, c.1)).collect();
            let wakes = if wake.is_some() { wv.as_slice() } else { &[] };
            // per pass: (table, workgroups or None for the wake list's indirect size, at entry i's args)
            let mut runs: Vec<Vec<(usize, Option<u32>)>> = chunks.iter().map(|&(t, g)| vec![(t, Some(g))]).collect();
            if !wakes.is_empty() {
                runs.push(wakes.iter().map(|&i| (i, None)).collect());
            }
            for run in runs {
                for (pipe, label) in [(&casc_pipe, format!("cascade wave {w}{b}")), (&casc_shade, format!("cascade shade {w}{b}"))] {
                    serial_barrier(enc);
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some(&label),
                        timestamp_writes: timer.writes(&label),
                    });
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, &self.g0_casc, &[]);
                    for &(t, groups) in &run {
                        pass.set_bind_group(1, &self.wave_bg, &[(t as u64 * self.wave_stride) as u32]);
                        match groups {
                            Some(g) => dispatch_1d(&mut pass, g * 64),
                            None => pass.dispatch_workgroups_indirect(&self.wake_args, 12 * t as u64),
                        }
                    }
                }
            }
        }
        if irr_count > 0 {
            serial_barrier(enc);
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("irradiance"),
                timestamp_writes: timer.writes("irradiance"),
            });
            pass.set_pipeline(&irr_pipe);
            pass.set_bind_group(0, &self.g0_irr, &[]);
            pass.set_bind_group(1, &self.irr_bg, &[]);
            dispatch_1d(&mut pass, irr_count);
        }
        let near = match (&self.plan, lod) {
            (_, Some((_, _, near))) => near.1,
            (Plan::Full { near_all }, None) => *near_all,
            _ => 0,
        };
        if near > 0 {
            {
                serial_barrier(enc);
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("near field"),
                    timestamp_writes: timer.writes("near field"),
                });
                pass.set_pipeline(&near_pipe);
                pass.set_bind_group(0, &self.g0, &[]);
                pass.set_bind_group(1, &self.near_bg, &[]);
                dispatch_1d(&mut pass, near * 64);
            }
            serial_barrier(enc);
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("near irradiance"),
                timestamp_writes: timer.writes("near irradiance"),
            });
            pass.set_pipeline(&irr_pipe);
            pass.set_bind_group(0, &self.g0_irr, &[]);
            pass.set_bind_group(1, &self.irr_bg_near, &[]);
            dispatch_1d(&mut pass, near);
        }
        // the wake lists' level-0 irradiance and coarse near fields, sized now that the cascades queued them; then the
        // slot's counters start over for its next turn
        if let Some((slot, _)) = wake {
            wake_args(enc, timer, "wake sizes 2");
            let nl = self.wake_lay.nl as u64;
            serial_barrier(enc);
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("wake irradiance"), timestamp_writes: timer.writes("wake irradiance") });
            pass.set_pipeline(&irr_pipe);
            pass.set_bind_group(0, &self.g0_irr, &[]);
            pass.set_bind_group(1, &self.irr_bg_wake, &[]);
            pass.dispatch_workgroups_indirect(&self.wake_args, 12 * nl);
            pass.set_pipeline(&near_pipe);
            pass.set_bind_group(0, &self.g0, &[]);
            pass.set_bind_group(1, &self.near_bg_wake, &[]);
            pass.dispatch_workgroups_indirect(&self.wake_args, 12 * (nl + 1));
            pass.set_pipeline(&irr_pipe);
            pass.set_bind_group(0, &self.g0_irr, &[]);
            pass.set_bind_group(1, &self.irr_bg_wake_near, &[]);
            pass.dispatch_workgroups_indirect(&self.wake_args, 12 * (nl + 2));
            drop(pass);
            let (h, c0) = (self.wake_lay.hdr as u64, self.wake_lay.counter(slot, 0) as u64);
            if let Some(rb) = rb {
                self.need_rb.copy_extra(enc, rb, &self.work, 4 * c0, 0, 4 * nl);
            }
            enc.clear_buffer(&self.work, 4 * c0, Some(4 * h));
        }
        self.movers.encode(enc, timer, &self.g0, &self.g0_irr);
    }
}

/// Per ring stack: the selection box faces (open faces ±1e9), w = the crossfade band.
fn ring_edges(rings: &crate::rings::RingSet, cam: bevy::math::Vec3) -> ([[f32; 4]; MAXST], [[f32; 4]; MAXST]) {
    let (mut lo, mut hi) = ([[0.0; 4]; MAXST], [[0.0; 4]; MAXST]);
    for j in 0..rings.stacks() {
        let (l, h, band) = rings.sel_box(j, cam);
        lo[j] = [l.x, l.y, l.z, band];
        hi[j] = [h.x, h.y, h.z, band];
    }
    (lo, hi)
}

/// Entry e (stack j > 0): the box deep inside stack j-1's selection box (past its band and two of e's cells), whose
/// probes no lookup reads; they update only as linker parents.
fn inner_box(lx: &EntriesUniform, e: usize, nls: usize) -> ([f32; 3], [f32; 3]) {
    let j = e / nls;
    let (lo, hi) = (lx.ring_lo[j - 1], lx.ring_hi[j - 1]);
    let m = lo[3] + 2.0 * lx.c[e][0];
    ([lo[0] + m, lo[1] + m, lo[2] + m], [hi[0] - m, hi[1] - m, hi[2] - m])
}

/// Runs (start, length) covering the sorted values in `v`, merging runs less than `gap` apart (fewer, larger writes).
fn runs_gap(v: &[u32], gap: u32) -> Vec<(u32, usize)> {
    let mut out: Vec<(u32, usize)> = vec![];
    for &k in v {
        match out.last_mut() {
            Some((s, n)) if k < *s + *n as u32 + gap => *n = (k - *s) as usize + 1,
            _ => out.push((k, 1)),
        }
    }
    out
}

/// Which static ids are direct lights (frame.static_lights, lookup.wgsl static_lights(): can a static surface be
/// one? soft_shadow looks up the static material id only if so): of the scene's
/// direct-light ids, the static ones (mesh scenes: the material indices; analytic scenes: 0..999, dynamic ids start at
/// 1000).
fn static_lights(direct_ids: &[usize], n_mesh_mats: usize) -> Vec<bool> {
    let n = if n_mesh_mats > 0 { n_mesh_mats } else { 1000 };
    let ids: Vec<bool> = (0..n).map(|i| direct_ids.contains(&i)).collect();
    let any = ids.iter().any(|&l| l);
    println!("static direct lights: {} ({} static ids checked)", if any { "yes (soft shadows look up static ids)" } else { "none (soft shadows skip id lookups)" }, n);
    ids
}

/// A 1×1×1 3D texture (an unused binding).
fn tex3d_one(label: &str, format: wgpu::TextureFormat) -> wgpu::TextureDescriptor<'_> {
    wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    }
}

#[cfg(test)]
mod tests {
    use super::Prelude;

    /// The light visibility cache is on wherever the static geometry never changes: not for a static SDF that reads
    /// frame.params; a clipmap whose levels follow the camera keeps it.
    #[test]
    fn vis_cache_unless_the_static_sdf_is_animated() {
        let fixed = "fn scene_static(p: vec3f) -> vec2f { return sdf_baked(p); }";
        let moving = "fn scene_static(p: vec3f) -> vec2f { return vec2f(length(p - frame.params[0].xyz) - 1., 0.); }";
        let p = |scene, sdf, fixed| Prelude { scene, sdf, fixed, rects: 0, movers_in_clip: false }.vis_cache();
        assert!(p(fixed, "sdf_analytic.wgsl", true));
        assert!(!p(moving, "sdf_analytic.wgsl", true));
        assert!(p(fixed, "sdf_clip.wgsl", true));
        assert!(p(fixed, "sdf_clip.wgsl", false));
        assert!(!p(moving, "sdf_clip.wgsl", false));
    }

    /// Light visibility proofs are held across frames only while scene_dynamic doesn't read the time (vis_stamps).
    #[test]
    fn dynamic_sdf_reading_the_frame_counts_as_moving() {
        let still = "fn scene_static(p: vec3f) -> vec2f { return vec2f(frame.time, 0.); }\nfn scene_dynamic(p: vec3f) -> vec2f { return vec2f(1e9, -1.); }";
        let moving = "fn scene_static(p: vec3f) -> vec2f { return vec2f(1., 0.); }\nfn scene_dynamic(p: vec3f) -> vec2f { return vec2f(length(p - frame.params[0].xyz) - 1., 0.); }";
        let p = |scene| Prelude { scene, sdf: "sdf_analytic.wgsl", fixed: true, rects: 0, movers_in_clip: false }.dynamic_animated();
        assert!(!p(still));
        assert!(p(moving));
    }

    /// The need buffer's per-probe visibility words match the shaders' layout (common.wgsl vis_at).
    #[test]
    fn wake_slots_match_the_shader() {
        let src = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/shaders/cascade.wgsl")).unwrap();
        assert!(src.contains(&format!("const LATENCY: u32 = {}u;", crate::lod::LATENCY)));
        assert!(src.contains(&format!("const WAKE_SLOTS: u32 = {}u;", super::WAKE_SLOTS)));
    }

}
