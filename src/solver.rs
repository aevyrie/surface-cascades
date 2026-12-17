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
use crate::scenes::Scene;
use crate::sdf::SdfProvider;
use crate::snapper::Level;
use bevy::prelude::Resource;
use bytemuck::{Pod, Zeroable};

/// The shader prelude every GI pass builds on: common + fields + scene_lib + the scene's WGSL + the SDF provider +
/// mover_common + lookup, specialized for this scene (STATIC_LIGHTS, SKIN, and the LIGHT_CUT override).
#[derive(Clone)]
pub struct Prelude {
    pub scene: &'static str,
    /// SDF provider file (shaders/sdf_*.wgsl)
    pub sdf: &'static str,
    /// STATIC_LIGHTS (lookup.wgsl), decided by `static_lights`
    pub static_lights: bool,
    /// SKIN (fields.wgsl): the scene has skinned meshes (skin segments among its mesh movers)
    pub skin: bool,
    /// LIGHT_VOX (sdf_baked.wgsl): the box of baked voxels that can hold a direct light's id (`light_voxels`)
    pub light_vox: [[i32; 3]; 2],
    /// LIGHT_CELLS (sdf_baked.wgsl): the material texture flags the cells next to a direct light's id (`light_cells`)
    pub light_cells: bool,
}

impl Prelude {
    /// The static distance never changes: not with clipmaps (their levels move with the camera) nor where the scene's
    /// static SDF reads the frame (animation).
    fn static_fixed(&self) -> bool {
        let anim = self.scene.split("fn scene_static").nth(1).and_then(|s| s.split("\n}").next()).is_some_and(|b| b.contains("frame."));
        self.sdf != "sdf_clip.wgsl" && !anim
    }
    /// The light visibility cache (lookup.wgsl, light_vis.wgsl) holds where the static distance never changes.
    pub fn vis_cache(&self) -> bool {
        // VIS_CACHE=0 turns it off (A/B)
        self.static_fixed() && std::env::var("VIS_CACHE").map_or(true, |v| v != "0")
    }
    /// The cascade's seam codes (cascade.wgsl) are cached where the static distance never changes and trace()
    /// marches the static part of map() (sdf_hybrid's trace marches another static distance).
    pub fn seam_cache(&self) -> bool {
        // SEAM_CACHE=0 turns it off (A/B)
        self.static_fixed() && self.sdf != "sdf_hybrid.wgsl" && std::env::var("SEAM_CACHE").map_or(true, |v| v != "0")
    }
    pub fn text(&self) -> String {
        const SL: &str = "const STATIC_LIGHTS: bool = true;";
        let s = [&*src("common.wgsl"), &src("entries.wgsl"), &src("fields.wgsl"), &src("scene_lib.wgsl"), self.scene, &src(self.sdf), &src("mover_common.wgsl"), &src("lookup.wgsl")].join("\n");
        assert!(s.contains(SL), "STATIC_LIGHTS line missing from lookup.wgsl");
        let s = s.replace(SL, &format!("const STATIC_LIGHTS: bool = {};", self.static_lights));
        let [lo, hi] = self.light_vox;
        let s = s.replace("const LIGHT_CELLS: bool = false;", &format!("const LIGHT_CELLS: bool = {};", self.light_cells));
        let s = s.replace(LIGHT_VOX_ALL, &format!("const LIGHT_VOX: array<vec3i, 2> = array<vec3i, 2>(vec3i({}, {}, {}), vec3i({}, {}, {}));", lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]));
        let s = s.replace("const VIS_CACHE: bool = true;", &format!("const VIS_CACHE: bool = {};", self.vis_cache()));
        let s = s.replace("const SKIN: bool = false;", &format!("const SKIN: bool = {};", self.skin));
        // LIGHT_CUT=x overrides the negligible-light cutoff (lookup.wgsl; 0 = every light, A/B)
        match std::env::var("LIGHT_CUT").ok().and_then(|v| v.parse::<f32>().ok()) {
            Some(c) => s.replace("const LIGHT_CUT: f32 = .004;", &format!("const LIGHT_CUT: f32 = {c:?};")),
            None => s,
        }
    }
}

/// sdf_baked.wgsl's LIGHT_VOX line as written: every voxel may hold a direct light's id
const LIGHT_VOX_ALL: &str = "const LIGHT_VOX: array<vec3i, 2> = array<vec3i, 2>(vec3i(0), vec3i(1073741824));";
/// LIGHT_VOX: every voxel
const VOX_ALL: [[i32; 3]; 2] = [[0; 3], [1 << 30; 3]];

/// ring reset list (ring_reset.wgsl): the slot took back the cell it last held, with the same probe (rings.rs alloc)
const RESET_KEEP: u32 = 1 << 31;
/// words per probe for the light visibility cache (common.wgsl VIS_WORDS)
const VIS_WORDS: i32 = 9;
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
    /// baked SDF volume (mesh scenes) and mesh material table
    pub baked: Option<crate::sdf::BakedGpu>,
    pub mesh_mats: Vec<[f32; 8]>,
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
    let prelude = Prelude { scene: scene.wgsl, sdf: sdf.wgsl, static_lights: true, skin: scene.movers.iter().any(|m| m.skin), light_vox: VOX_ALL, light_cells: false };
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
        baked: sdf.baked,
        mesh_mats: sdf.mesh_mats,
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
    let (mut rad, mut near, mut need) = (0u64, 0u64, 4u64);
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
const MAXST: usize = crate::rings::MAX_STACKS;

/// common.wgsl `Levels` (binding 9): counts and bounds. Its layout is part of the reference tracer's cache key, so it
/// keeps 8 level rows; only a[0] is read, as the probes with light visibility words (vis_at): (r, 0, 0, every probe).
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
    /// LOD work list: offset, count, use list, -
    list: [u32; 4],
}

/// One cascade dispatch (cascade.wgsl `Wave`): the level entries of one dependency wave, each over its own whole
/// workgroups.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct WaveUniform {
    /// x = entries
    n: [u32; 4],
    seg: [CascUniform; MAXST],
}

/// A dependency wave's dispatch: its entries (each after the entry it merges into, which ran in an earlier wave),
/// uniform, bind group and this frame's workgroups.
struct WaveGpu {
    entries: Vec<usize>,
    ub: wgpu::Buffer,
    bg: wgpu::BindGroup,
    groups: u32,
}

/// irradiance pass: (offset, count, use list, near mode), (near base, -, -, -)
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct IrrUniform {
    list: [u32; 4],
    near: [u32; 4],
}

/// What this frame's update does (decided in `prepare`).
enum Plan {
    /// every probe of every level; `near_all` = then the LOD near field for every coarse probe
    Full { near_all: u32 },
    Lod { seg: Vec<(u32, u32)>, irr: (u32, u32), near: (u32, u32) },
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
    /// the camera's view frustum (view-limited ring entries)
    pub view: Option<crate::rings::View>,
}

pub struct CascadeGpu {
    pub info: CascadeInfo,
    /// this level's probe positions (overlay)
    pub pos: wgpu::Buffer,
    u: CascUniform,
}

pub struct Solver {
    /// shader prelude, specialized (STATIC_LIGHTS) for this scene; every pass builds on it
    pub prelude: Prelude,
    pub cascades: Vec<CascadeGpu>,
    /// cascade dispatches, top-down
    waves: Vec<WaveGpu>,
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
    casc_pipe: Pipe<wgpu::ComputePipeline>,
    /// in-process A/B (env CASC_AB='from=>to', several joined by '&&&', substituted in the composed cascade source):
    /// odd frames run this one, timed as "cascade wave <w> B"
    casc_pipe_b: Option<Pipe<wgpu::ComputePipeline>>,
    irr_pipe: Pipe<wgpu::ComputePipeline>,
    /// light visibility cache (light_vis.wgsl), when the prelude has one
    vis_pipe: Option<Pipe<wgpu::ComputePipeline>>,
    /// frame number, and per light (sun = 8) its last centre/radius (direction) and the frame that changed
    vis_frame: u32,
    vis_last: [[f32; 12]; 13],
    vis_moved: [u32; 13],
    vis_dyn_since: [u32; 13],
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
    /// per-probe contribution stamps (group 0 binding 18) and their readback
    need: wgpu::Buffer,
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
    /// frame-uniform LOD fields for this frame: (camera, R), (on, band, hit c0, -)
    pub lod_u: [[f32; 4]; 2],
    /// per level (total, active, updated) of the last update (HUD)
    pub lod_stats: Vec<[u32; 3]>,
    n_total: u32,
    pub grid: ([i32; 3], [f32; 3], f32),
    /// (sdf_min.xyz + h, sdf_ext) for the frame uniform
    pub sdf_params: ([f32; 4], [f32; 4]),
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
        let ids = static_lights(device, queue, &init.prelude, init.mesh_mats.len());
        let cells = light_cells(init.baked.as_ref(), &ids);
        let prelude = Prelude { static_lights: ids.iter().any(|&l| l), light_vox: light_voxels(init.baked.as_ref(), &ids), light_cells: cells.is_some(), ..init.prelude.clone() };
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
                uniform_entry(15),
                tex3d_entry(16, wgpu::TextureSampleType::Float { filterable: true }),
                storage_entry(17, true),
                storage_entry(18, false),
                tex3d_entry(19, wgpu::TextureSampleType::Float { filterable: true }),
            ],
        );
        let (sdf_vol, sdf_mat, sdf_params) = baked_textures(device, queue, init.baked.as_ref(), cells.as_deref());
        let sdf_vol_view = sdf_vol.create_view(&Default::default());
        let sdf_mat_view = sdf_mat.create_view(&Default::default());
        let sdf_samp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("sdf"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            // x/y repeat: the clipmap texture is toroidal in x/y (the baked volume clamps its coordinates itself)
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            ..Default::default()
        });
        let fields = crate::clipmap::FieldGpu::new(device, queue, init.fields.lock().unwrap().take(), &sdf_samp);
        let sdf_vol_view = fields.clip_view.clone().unwrap_or(sdf_vol_view);
        let casc_layout = layout(
            device,
            "cascade group1",
            &[uniform_entry(0), storage_entry(1, true), storage_entry(2, false), storage_entry(3, true)],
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
        // need stamps (4 per probe, then 4 per probe slice; read back by lod.rs), the light visibility cache's words
        // per probe (common.wgsl vis_at) and the cell index in one buffer
        // (common.wgsl g_need): one storage binding fewer, so the cascade pass stays within WebGPU's 10 storage
        // buffers per stage
        let n_units = ubase;
        let need_len = 4 * base + 4 * n_units as i32 + VIS_WORDS * base + 4;
        lu.num = [nl as i32, base, mover_cells_at, need_len];
        lu.bmin = [init.bounds.0[0], init.bounds.0[1], init.bounds.0[2], 0.0];
        lu.bmax = [init.bounds.1[0], init.bounds.1[1], init.bounds.1[2], 0.0];
        let levels_u = uniform_init(device, "levels", &lu);
        let entries_u = uniform_init(device, "level entries", &lx);
        // positions, normals, mesh materials in one buffer (common.wgsl g_pn)
        let mut pn_all = pos_all;
        pn_all.extend_from_slice(&nrm_all);
        pn_all.extend(init.mesh_mats.iter().flat_map(|m| [[m[0], m[1], m[2], m[3]], [m[4], m[5], m[6], m[7]]]));
        // mover probes follow in g_pn (local pos / normal) and g_irr (level-0 irradiance): see movers.rs
        let mover_pn_at = pn_all.len() as u32;
        let mover_irr_n = init.movers.as_ref().map_or(0, |m| {
            pn_all.extend_from_slice(&m.loc);
            m.probes0()
        });
        let pos = storage_init(device, "pos+nrm+mats", &pn_all);
        let irr = storage_zeroed(device, "probe data", (n_total + mover_irr_n) as u64 * 5 * 16);
        // radiance: rgba16f (common.wgsl rad_pack)
        let rad = storage_zeroed(device, "rad all", rad_base as u64 * 8);
        // LOD: per-frame work list, and RN×RN near-field tiles for every probe of level >= 1
        let work = storage_zeroed(device, "lod work", (n_units as u64 + 2 * n_total as u64 + 16) * 4);
        let need = {
            let mut v = vec![0u32; need_len as usize];
            v.extend(index_all.iter().map(|&k| k as u32));
            storage_init_usage(device, "probe need + cell index", &v, wgpu::BufferUsages::COPY_SRC)
        };
        let need_rb = crate::lod::NeedReadback::new(device, 4 * n_total + 4 * n_units);
        let reset_layout = layout(device, "ring reset", &[storage_entry(0, false), storage_entry(1, true), uniform_entry(2)]);
        let reset_list = storage_zeroed(device, "ring reset list", n_total as u64 * 4 + 64);
        let reset_u = uniform_init(device, "ring reset", &[0u32, (need_len - 4 - VIS_WORDS * base) as u32, 0, 0]);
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
        let waves: Vec<WaveGpu> = (0..n_waves)
            .map(|w| {
                let entries: Vec<usize> = (0..nl).filter(|&i| depth(i) == w).collect();
                assert!(entries.len() <= MAXST, "wave {w}: more than {MAXST} level entries");
                let ub = uniform_init(device, &format!("cascade wave {w}"), &WaveUniform::zeroed());
                let bg = bind_group(
                    device,
                    &format!("cascade wave {w}"),
                    &casc_layout,
                    &[ub.as_entire_binding(), par.as_entire_binding(), rad.as_entire_binding(), work.as_entire_binding()],
                );
                WaveGpu { entries, ub, bg, groups: 0 }
            })
            .collect();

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
                    pos.as_entire_binding(), // binding 12: unused (skipped)
                    pos.as_entire_binding(), // binding 13: unused (skipped)
                    pos.as_entire_binding(), // binding 14: unused (skipped)
                    fields.u.as_entire_binding(),
                    wgpu::BindingResource::TextureView(&fields.pool_view),
                    fields.data.as_entire_binding(),
                    need.as_entire_binding(),
                    wgpu::BindingResource::TextureView(&fields.skin_view),
                ],
                &[1, 3, 12, 13, 14],
            )
        };
        if let Some(b) = init.baked.as_ref().filter(|b| b.dist.is_empty()) {
            // the bake writes the baked volumes, so group 0 must not bind them: use 1×1×1 dummies there
            let (dv, dm, _) = baked_textures(device, queue, None, None);
            let (dvv, dmv) = (dv.create_view(&Default::default()), dm.create_view(&Default::default()));
            let g0_dummy = bind_group_skip(
                device,
                "g0 bake",
                &g0_layout,
                &[
                    frame.as_entire_binding(),
                    pos.as_entire_binding(), // binding 1: unused (skipped)
                    pos.as_entire_binding(),
                    pos.as_entire_binding(), // binding 3: unused (skipped)
                    irr.as_entire_binding(),
                    wgpu::BindingResource::TextureView(&dvv),
                    wgpu::BindingResource::TextureView(&dmv),
                    wgpu::BindingResource::Sampler(&sdf_samp),
                    entries_u.as_entire_binding(),
                    levels_u.as_entire_binding(),
                    rad.as_entire_binding(),
                    movers.u.as_entire_binding(),
                    pos.as_entire_binding(), // binding 12: unused (skipped)
                    pos.as_entire_binding(), // binding 13: unused (skipped)
                    pos.as_entire_binding(), // binding 14: unused (skipped)
                    fields.u.as_entire_binding(),
                    wgpu::BindingResource::TextureView(&fields.pool_view),
                    fields.data.as_entire_binding(),
                    need.as_entire_binding(),
                    wgpu::BindingResource::TextureView(&fields.skin_view),
                ],
                &[1, 3, 12, 13, 14],
            );
            bake_static(device, queue, &prelude, &g0_layout, &g0_dummy, b, &sdf_vol, &sdf_mat);
        }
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
            for (e, c) in init.info.iter().enumerate() {
                lod.set_shell(e, c.start, c.end, c.r);
            }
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
            compute_pipeline(
                device,
                "cascade B",
                move || {
                    let mut t = base();
                    for sub in ab.split("&&&") {
                        let (a, b) = sub.split_once("=>").expect("CASC_AB='from=>to'");
                        assert!(t.contains(a), "CASC_AB: '{a}' not found in the cascade source");
                        t = t.replace(a, b);
                    }
                    t
                },
                &[&g0_layout, &casc_layout],
            )
        });
        let casc_pipe = compute_pipeline(device, "cascade", casc_src, &[&g0_layout, &casc_layout]);
        let p = prelude.clone();
        let vis_pipe = prelude.vis_cache().then(|| compute_pipeline(device, "light vis", move || format!("{}\n{}", p.text(), src("light_vis.wgsl")), &[&g0_layout]));
        let p = prelude.clone();
        let irr_pipe = compute_pipeline(device, "irradiance", move || format!("{}\n{}", p.text(), src("irradiance.wgsl")), &[&g0_layout, &irr_layout]);
        let p = prelude.clone();
        let near_pipe = compute_pipeline(
            device,
            "near field",
            move || format!("{}\n{}\n{}", p.text(), src("hit.wgsl"), src("near_field.wgsl")),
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
            par,
            frame,
            g0_layout,
            g0,
            g0_casc,
            g0_irr,
            casc_pipe,
            casc_pipe_b,
            irr_pipe,
            vis_pipe,
            vis_frame: 0,
            vis_last: [[0.0; 12]; 13],
            vis_moved: [0; 13],
            vis_dyn_since: [0; 13],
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
            lod_u: [[0.0; 4]; 2],
            lod_stats: Vec::new(),
            n_total,
            grid: (init.dims[0], init.grid_min, init.s0),
            sdf_params,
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
    fn follow_rings(&mut self, queue: &wgpu::Queue, cam: [f32; 3], view: Option<crate::rings::View>) {
        // the resets encode ran are done; ones it did not run (pipelines not ready) stay listed
        if self.reset_ran.swap(false, std::sync::atomic::Ordering::Relaxed) {
            self.reset_pending.clear();
        }
        self.n_reset = self.reset_pending.len() as u32;
        if self.rings.single || (self.rings_cam == Some(cam) && self.rings_view == view) {
            return;
        }
        self.rings_cam = Some(cam);
        self.rings_view = view;
        let c = bevy::math::Vec3::from_array(cam);
        let (moved, relinked) = match &self.cpu_sdf {
            Some(geo) => self.rings.follow(geo, c, view),
            None => (vec![], vec![]),
        };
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
    }

    /// Decide this frame's update: a full update when LOD is off, on the first LOD frame and
    /// whenever bounce/lightOn change (then the near field for every coarse probe, so out-of-range probes hold
    /// sensible values); otherwise only the active, scheduled probes. Uploads the work list and per-pass uniforms.
    pub fn prepare(&mut self, queue: &wgpu::Queue, bounce: bool, light_on: bool, lp: &LodParams) {
        self.follow_rings(queue, lp.cam, lp.view);
        let nl = self.cascades.len();
        let want = lp.on && nl > 1;
        let key = (bounce, light_on);
        let near_base = self.near_base;
        let full = |s: &Self| s.cascades.iter().map(|c| [c.info.n, c.info.n, c.info.n]).collect::<Vec<_>>();
        if !want || self.full_key != Some(key) {
            let near_all = if want { self.n_total - near_base } else { 0 };
            if near_all > 0 {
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
        }
        // the probes a moving object came within reach of update now (the fields were posed for this frame first)
        self.lod.mark_moved(&self.fields.moved);
        let w = self.lod.schedule(lp.rr, lp.rate.max(1.0), lp.vis, &self.bases);
        queue.write_buffer(&self.work, 0, bytemuck::cast_slice(&w.list));
        for (i, c) in self.cascades.iter_mut().enumerate() {
            c.u.list = [w.seg[i].0, w.seg[i].1, 1, 0];
        }
        self.write_waves(queue, Some(&w.seg));
        let iu = IrrUniform { list: [w.irr.0, w.irr.1, 1, 0], near: [near_base, 0, 0, 0] };
        queue.write_buffer(&self.irr_u, 0, bytemuck::bytes_of(&iu));
        let iu = IrrUniform { list: [w.near.0, w.near.1, 1, 1], near: [near_base, 0, 0, 0] };
        queue.write_buffer(&self.irr_u_near, 0, bytemuck::bytes_of(&iu));
        queue.write_buffer(&self.near_u, 0, bytemuck::cast_slice(&[w.near.0, w.near.1, near_base, 0]));
        let cam = self.lod.last_cam.unwrap_or(lp.cam);
        // w: the stamp shaders write into `need` this frame (0 = don't mark)
        let stamp = if lp.vis > 0 { w.stamp as f32 } else { 0.0 };
        self.lod_u = [[cam[0], cam[1], cam[2], r], [1.0, 0.25, lp.hit_c0 as u32 as f32, stamp]];
        self.need_rb.want = lp.vis > 0;
        self.lod_stats = (0..nl).map(|i| [self.cascades[i].info.n, self.lod.grids[i].n_act as u32, w.seg[i].1]).collect();
        if std::env::var_os("LOD_DEBUG").is_some() {
            eprintln!("LOD cam {:?} R {r} changed {:?} stats {:?} need {:?} irr {:?} near {:?}", cam, self.lod.grids.iter().map(|g| (g.n_changed, g.n_woken)).collect::<Vec<_>>(), self.lod_stats, self.lod.grids.iter().map(|g| (g.n_direct, g.n_need)).collect::<Vec<_>>(), w.irr, w.near);
        }
        if lp.track_age {
            for (i, &(o, n)) in w.seg.iter().enumerate() {
                for &e in &w.list[o as usize..(o + n) as usize] {
                    self.age_last[(self.bases[i] + (e >> 2) / crate::lod::units_per_probe(self.cascades[i].info.r)) as usize] = self.age_frame;
                }
            }
        }
        self.plan = Plan::Lod { seg: w.seg, irr: w.irr, near: w.near };
    }

    /// The waves' entry tables for this frame: each entry over whole workgroups, as many invocations as its texels
    /// (`seg`: the LOD work list's per-entry (offset, slices); None: every probe).
    fn write_waves(&mut self, queue: &wgpu::Queue, seg: Option<&[(u32, u32)]>) {
        for wv in &mut self.waves {
            let mut u = WaveUniform::zeroed();
            let (mut groups, mut n) = (0u32, 0usize);
            for &i in &wv.entries {
                let c = &self.cascades[i];
                let count = match seg {
                    Some(seg) => seg[i].1 * crate::lod::unit_texels(c.info.r),
                    None => c.info.n * c.info.r * c.info.r,
                };
                if count == 0 {
                    continue;
                }
                u.seg[n] = CascUniform { wg0: groups, ..c.u };
                n += 1;
                groups += count.div_ceil(64);
            }
            u.n = [n as u32, 0, 0, 0];
            wv.groups = groups;
            queue.write_buffer(&wv.ub, 0, bytemuck::bytes_of(&u));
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
    /// dynamic shadow factor is current).
    pub fn vis_stamps(&mut self, u: &mut crate::gpu_util::FrameUniform) {
        self.vis_frame += 1;
        let mut cur = [[0.0f32; 12]; 13];
        for i in 0..(u.num_lights as usize).min(8) {
            cur[i][..4].copy_from_slice(&u.light_pos_r[i]);
        }
        let on = (u.sun_col[0] + u.sun_col[1] + u.sun_col[2] > 0.0) as u32 as f32;
        cur[8][..5].copy_from_slice(&[u.sun_dir[0], u.sun_dir[1], u.sun_dir[2], on, u.sun_ext[0]]);
        for i in 0..(u.num_rects[0] as usize).min(4) {
            for j in 0..3 {
                cur[9 + i][4 * j..4 * j + 3].copy_from_slice(&u.rects[4 * i + j][..3]);
            }
        }
        let f = self.vis_frame;
        for i in 0..13 {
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
        for i in 0..13 {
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
        for i in 0..8 {
            u.light_col[i][3] = self.vis_moved[i] as f32;
        }
        u.sun_dir[3] = self.vis_moved[8] as f32;
        for i in 0..4 {
            u.rects[4 * i + 3][3] = self.vis_moved[9 + i] as f32;
        }
        u.sun_col[3] = self.vis_frame as f32;
    }

    /// Call after the frame's command buffers were submitted (maps the contribution-mark readback).
    pub fn after_submit(&mut self) {
        self.need_rb.after_submit();
    }

    /// Encode one solver update: cascades top-down, then probe integration (and, with LOD, the near field of the
    /// coarse probes).
    pub fn encode(&self, enc: &mut wgpu::CommandEncoder, timer: &mut GpuTimer) {
        let (Some(casc_pipe), Some(irr_pipe), Some(near_pipe), Some(reset_pipe)) =
            (self.casc_pipe.get(), self.irr_pipe.get(), self.near_pipe.get(), self.reset_pipe.get())
        else {
            return;
        };
        let lod = match &self.plan {
            Plan::Lod { seg, irr, near } => Some((seg, *irr, *near)),
            Plan::Full { .. } => None,
        };
        if self.n_reset > 0 {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("ring reset"), timestamp_writes: None });
            pass.set_pipeline(&reset_pipe);
            pass.set_bind_group(0, &self.reset_bg, &[]);
            dispatch_1d(&mut pass, self.n_reset);
            self.reset_ran.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        if lod.is_some() {
            self.need_rb.copy(enc, &self.need);   // last frame's marks (view and cascades)
        }
        let irr_count = match lod {
            Some((_, irr, _)) => irr.1,
            None => self.n_total,
        };
        if let Some(vis) = self.vis_pipe.as_ref().and_then(|p| p.get()) {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("light vis"),
                timestamp_writes: timer.writes("light vis"),
            });
            pass.set_pipeline(&vis);
            pass.set_bind_group(0, &self.g0, &[]);
            // every probe (light_vis.wgsl: blocked bits for the base probes, shadow factors for all)
            dispatch_1d(&mut pass, self.n_total);
        }
        // top-down: each wave's entries read their parent entries, written by earlier waves
        let casc_b = self.casc_pipe_b.as_ref().filter(|_| self.vis_frame % 2 == 1).and_then(|p| p.get());
        let casc_pipe = casc_b.clone().unwrap_or(casc_pipe);
        for (w, wv) in self.waves.iter().enumerate() {
            if wv.groups == 0 {
                continue;
            }
            let label = format!("cascade wave {w}{}", if casc_b.is_some() { " B" } else { "" });
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(&label),
                timestamp_writes: timer.writes(&label),
            });
            pass.set_pipeline(&casc_pipe);
            pass.set_bind_group(0, &self.g0_casc, &[]);
            pass.set_bind_group(1, &wv.bg, &[]);
            dispatch_1d(&mut pass, wv.groups * 64);
        }
        if irr_count > 0 {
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
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("near field"),
                    timestamp_writes: timer.writes("near field"),
                });
                pass.set_pipeline(&near_pipe);
                pass.set_bind_group(0, &self.g0, &[]);
                pass.set_bind_group(1, &self.near_bg, &[]);
                dispatch_1d(&mut pass, near * 64);
            }
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("near irradiance"),
                timestamp_writes: timer.writes("near irradiance"),
            });
            pass.set_pipeline(&irr_pipe);
            pass.set_bind_group(0, &self.g0_irr, &[]);
            pass.set_bind_group(1, &self.irr_bg_near, &[]);
            dispatch_1d(&mut pass, near);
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

/// 3D textures for the baked field (1×1×1 dummies without one): distance R16Float, material R32Uint. When the
/// provider has no voxel data (analytic scenes) they are left zeroed and filled by `bake_static` on the GPU.
fn baked_textures(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    b: Option<&crate::sdf::BakedGpu>,
    mat: Option<&[u32]>,
) -> (wgpu::Texture, wgpu::Texture, ([f32; 4], [f32; 4])) {
    use wgpu::util::DeviceExt;
    let one_d = [half::f16::from_f32(1e3)];
    let (dims, dist, params): ([u32; 3], &[half::f16], _) = match b {
        Some(b) => (b.dims, &b.dist, ([b.min.x, b.min.y, b.min.z, b.h], [b.ext.x, b.ext.y, b.ext.z, 0.0])),
        None => ([1, 1, 1], &one_d, ([0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 0.0])),
    };
    let desc = |label, format, extra| wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: dims[0], height: dims[1], depth_or_array_layers: dims[2] },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | extra,
        view_formats: &[],
    };
    let vdesc = desc("sdf vol", wgpu::TextureFormat::R16Float, wgpu::TextureUsages::empty());
    let vol = if dist.is_empty() {
        device.create_texture(&vdesc)
    } else {
        device.create_texture_with_data(queue, &vdesc, wgpu::util::TextureDataOrder::LayerMajor, bytemuck::cast_slice(dist))
    };
    let mdesc = desc("sdf mat", wgpu::TextureFormat::R32Uint, wgpu::TextureUsages::STORAGE_BINDING);
    let mat = match b {
        Some(b) if !b.mat.is_empty() => {
            device.create_texture_with_data(queue, &mdesc, wgpu::util::TextureDataOrder::LayerMajor, bytemuck::cast_slice(mat.unwrap_or(&b.mat)))
        }
        _ => device.create_texture(&mdesc),
    };
    (vol, mat, params)
}

/// GPU bake of scene_static into the baked volumes (analytic scenes in baked mode): distance into `vol`, material id
/// into `mat`. In z slabs: each dispatch writes its distances to a slab buffer that is then copied into `vol`.
fn bake_static(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    prelude: &Prelude,
    g0_layout: &wgpu::BindGroupLayout,
    g0_dummy: &wgpu::BindGroup,
    b: &crate::sdf::BakedGpu,
    vol: &wgpu::Texture,
    mat: &wgpu::Texture,
) {
    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct BakeParams {
        min_h: [f32; 4],
        dims: [u32; 4],
        slab: [u32; 4],
    }
    /// slab buffer size (within WebGPU's default storage binding limit)
    const SLAB_BYTES: u64 = 64 << 20;
    let [nx, ny, nz] = b.dims;
    // slab rows: nx f16 distances, padded to the copy's row alignment
    let row = (nx * 2).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let slab_nz = ((SLAB_BYTES / (row as u64 * ny as u64)) as u32).clamp(1, nz);
    let buf = storage_zeroed(device, "sdf bake slab", row as u64 * ny as u64 * slab_nz as u64);
    let mut tex_entry = storage_tex_entry(1, wgpu::TextureFormat::R32Uint);
    if let wgpu::BindingType::StorageTexture { view_dimension, .. } = &mut tex_entry.ty {
        *view_dimension = wgpu::TextureViewDimension::D3;
    }
    let l1 = layout(device, "sdf bake group1", &[uniform_entry(0), tex_entry, storage_entry(2, false)]);
    let view = mat.create_view(&Default::default());
    let p = prelude.clone();
    let pipe = compute_pipeline(device, "sdf bake", move || format!("{}\n{}", p.text(), src("sdf_bake.wgsl")), &[g0_layout, &l1]).get().expect("sdf bake pipeline");
    let mut enc = device.create_command_encoder(&Default::default());
    for z0 in (0..nz).step_by(slab_nz as usize) {
        let n = slab_nz.min(nz - z0);
        let params = BakeParams { min_h: [b.min.x, b.min.y, b.min.z, b.h], dims: [nx, ny, nz, row / 4], slab: [z0, 0, 0, 0] };
        let u = uniform_init(device, "sdf bake", &params);
        let bg = bind_group(device, "sdf bake", &l1, &[u.as_entire_binding(), wgpu::BindingResource::TextureView(&view), buf.as_entire_binding()]);
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, g0_dummy, &[]);
            pass.set_bind_group(1, &bg, &[]);
            pass.dispatch_workgroups(nx.div_ceil(2).div_ceil(4), ny.div_ceil(4), n.div_ceil(4));
        }
        enc.copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(ny) } },
            wgpu::TexelCopyTextureInfo { texture: vol, mip_level: 0, origin: wgpu::Origin3d { x: 0, y: 0, z: z0 }, aspect: wgpu::TextureAspect::All },
            wgpu::Extent3d { width: nx, height: ny, depth_or_array_layers: n },
        );
    }
    queue.submit([enc.finish()]);
}

/// Which static ids are direct lights (STATIC_LIGHTS, lookup.wgsl: can a static surface be one? soft_shadow looks up
/// the static material id only if so; LIGHT_VOX, `light_voxels`). Decided once with a one-invocation pass that runs the
/// scene's own is_direct_light over every static id (mesh scenes: the material indices; analytic scenes: 0..999,
/// dynamic ids start at 1000).
fn static_lights(device: &wgpu::Device, queue: &wgpu::Queue, prelude: &Prelude, n_mesh_mats: usize) -> Vec<bool> {
    if cfg!(target_arch = "wasm32") {
        // the web can't block on a readback: keep the conservative (always correct) default, an id 0 that is a light
        return vec![true];
    }
    let n = if n_mesh_mats > 0 { n_mesh_mats } else { 1000 };
    let prelude = Prelude { static_lights: true, ..prelude.clone() }.text();
    let src = format!(
        "{prelude}\n@group(3) @binding(0) var<storage, read_write> sl_out: array<u32>;\n\
         @compute @workgroup_size(1) fn sl_main() {{ for (var i = 0u; i < {n}u; i++) {{ sl_out[i] = select(0u, 1u, is_direct_light(f32(i))); }} }}"
    );
    let module = crate::gpu_util::shader_module(device, "static lights", &src);
    let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("static lights"),
        layout: None,
        module: &module,
        entry_point: Some("sl_main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let size = 4 * n as u64;
    let out = device.create_buffer(&wgpu::BufferDescriptor { label: Some("static lights"), size, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
    let rb = device.create_buffer(&wgpu::BufferDescriptor { label: Some("static lights rb"), size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipe.get_bind_group_layout(3),
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: out.as_entire_binding() }],
    });
    let mut enc = device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipe);
        pass.set_bind_group(3, &bg, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    enc.copy_buffer_to_buffer(&out, 0, &rb, 0, size);
    queue.submit([enc.finish()]);
    rb.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let ids: Vec<bool> = bytemuck::cast_slice::<u8, u32>(&rb.slice(..).get_mapped_range().expect("static lights mapped")).iter().map(|&v| v != 0).collect();
    let any = ids.iter().any(|&l| l);
    println!("static direct lights: {} ({} static ids checked)", if any { "yes (soft shadows look up static ids)" } else { "none (soft shadows skip id lookups)" }, n);
    ids
}

/// LIGHT_VOX (sdf_baked.wgsl): the box of voxel indices holding a direct light's id (`ids`, from static_lights), so
/// that shadow_static_id knows any point whose 8 voxels lie outside it is no light without reading them (and answers
/// id 0, which then is none). Every voxel where the material ids are not on the CPU (baked on the GPU) or where id 0
/// is a light (sdf_baked's id far from surfaces); ids past `ids` count as lights.
fn light_voxels(b: Option<&crate::sdf::BakedGpu>, ids: &[bool]) -> [[i32; 3]; 2] {
    let Some(b) = b.filter(|b| !b.mat.is_empty()) else { return VOX_ALL };
    if ids.first() != Some(&false) {
        return VOX_ALL;
    }
    let (mut lo, mut hi) = ([i32::MAX; 3], [-1; 3]);
    let [nx, ny, _] = b.dims.map(|d| d as usize);
    for (i, &m) in b.mat.iter().enumerate() {
        if ids.get(m as usize) == Some(&false) {
            continue;
        }
        let c = [i % nx, (i / nx) % ny, i / (nx * ny)];
        for a in 0..3 {
            lo[a] = lo[a].min(c[a] as i32);
            hi[a] = hi[a].max(c[a] as i32);
        }
    }
    println!("direct-light voxels: {lo:?} ..= {hi:?} of {:?}", b.dims);
    [lo, hi]
}

/// LIGHT_CELLS (sdf_baked.wgsl): the material ids to upload, with bit 31 set on voxel c where any of the 8 voxels
/// c + {0, 1}^3 (clamped to the volume) holds a direct light's id (`ids`; ids past it count as lights). sdf_baked takes
/// a point's id from those 8 voxels of the cell whose lowest voxel is c (clamped), so shadow_static_id knows a point
/// whose cell has no flag is no light from one read. None (no flags) under the conditions `light_voxels` gives every
/// voxel for.
fn light_cells(b: Option<&crate::sdf::BakedGpu>, ids: &[bool]) -> Option<Vec<u32>> {
    let b = b.filter(|b| !b.mat.is_empty())?;
    if ids.first() != Some(&false) {
        return None;
    }
    let [nx, ny, nz] = b.dims.map(|d| d as usize);
    let mut l: Vec<bool> = b.mat.iter().map(|&m| ids.get(m as usize) != Some(&false)).collect();
    // along each axis, OR in the next voxel (the last one keeps its own); ascending, so the next is read unchanged
    for (stride, n) in [(1, nx), (nx, ny), (nx * ny, nz)] {
        for i in 0..l.len() {
            if (i / stride) % n + 1 < n && l[i + stride] {
                l[i] = true;
            }
        }
    }
    Some(b.mat.iter().zip(&l).map(|(&m, &f)| if f { m | 1 << 31 } else { m }).collect())
}

#[cfg(test)]
mod tests {
    use super::Prelude;

    /// The light visibility cache is on only where the static distance never changes: not for a static SDF that
    /// reads frame.params, nor with clipmaps.
    #[test]
    fn vis_cache_only_for_a_fixed_static_field() {
        let fixed = "fn scene_static(p: vec3f) -> vec2f { return sdf_baked(p); }";
        let moving = "fn scene_static(p: vec3f) -> vec2f { return vec2f(length(p - frame.params[0].xyz) - 1., 0.); }";
        let p = |scene, sdf| Prelude { scene, sdf, static_lights: true, skin: false, light_vox: super::VOX_ALL, light_cells: false }.vis_cache();
        assert!(p(fixed, "sdf_baked.wgsl"));
        assert!(!p(moving, "sdf_analytic.wgsl"));
        assert!(!p(fixed, "sdf_clip.wgsl"));
    }

    /// The need buffer's per-probe visibility words match the shaders' layout (common.wgsl vis_at).
    #[test]
    fn vis_words_match_the_shader() {
        let src = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/shaders/common.wgsl")).unwrap();
        assert!(src.contains(&format!("const VIS_WORDS: i32 = {};", super::VIS_WORDS)));
    }
}
