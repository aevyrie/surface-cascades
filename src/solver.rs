//! Solver: traces the cascades, shades their hits and merges them top-down, then integrates irradiance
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

use crate::probe_job::{Batch, Dst, Init, InitEntry, Order, Polled, PoolData, Runner, Trails, last_values, merge_marks};
use bevy::math::Vec3;
use crate::gpu_util::*;
use crate::linker::ParentLink;
use crate::lod::NEW_SHARE;
use crate::perf::GpuTimer;
use crate::scenes::{Scene, MAX_LIGHTS, MAX_RECTS, N_SLOTS};
use crate::sdf::SdfProvider;
use crate::snapper::Level;
use crate::words::{Moves, WordMoves, Words};
use bevy::prelude::Resource;
use bytemuck::{Pod, Zeroable};

/// common.wgsl's line that says whether a material has a clear coat
pub const COATS0: &str = "const COATS: bool = false;";

/// The shader prelude every GI pass builds on: common + fields + scene_lib + the scene's WGSL + the SDF provider +
/// mover_common + lookup (with the VIS_CACHE decision, the rect-light tier and the LIGHT_CUT override). It depends on
/// the scene only through the scene's WGSL, which every glTF scene shares, its rect lights rounded up to 4, whether it
/// has clear coats and, in the viewer's passes, whether the pixels' shadow marches read a mover's own field, so scenes
/// alike in these share their pipelines; what differs between them is data (scene uniforms, Solver::static_lights in the
/// frame uniform, fields.wgsl's SdfU).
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
    /// the clipmap's slots have their corners' records (sharp.rs)
    pub sharp: bool,
    /// the pixels' shadow marches read a mover's own field beside it (`view_text`; clipmap.rs MeshMover `fine`; sdf_clip.wgsl `mover_fine`)
    pub mover_fine: bool,
    /// a material of the scene has a clear coat (common.wgsl COATS)
    pub coats: bool,
    /// the scene's sky map (common.wgsl SKY_MAP, SKY_BACK)
    pub sky: Option<crate::sky::SkyMap>,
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
    /// a point, not the geometry, so a factor marched on any level holds.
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
        let s = s.replace("const SHARP: bool = false;", &format!("const SHARP: bool = {};", self.sharp));
        let s = s.replace(COATS0, &format!("const COATS: bool = {};", self.coats));
        let s = sky_consts(s, self.sky.as_ref());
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
    /// The viewer passes' prelude: `text` with the mover probes' lookup, and the pixels' shadow marches reading the thin
    /// movers' own fields (sdf_clip.wgsl MOVER_FINE).
    pub fn view_text(&self) -> String {
        const FINE0: &str = "const MOVER_FINE: bool = false;";
        let s = self.text();
        assert!(s.contains(crate::movers::MOVER_STUB), "mover stub missing from lookup.wgsl");
        assert!(self.sdf != "sdf_clip.wgsl" || s.contains(FINE0), "MOVER_FINE line missing from sdf_clip.wgsl");
        s.replace(crate::movers::MOVER_STUB, &src("mover_lookup.wgsl")).replace(FINE0, &format!("const MOVER_FINE: bool = {};", self.mover_fine))
    }
}

/// common.wgsl's lines for a scene's sky map
pub fn sky_consts(s: String, sky: Option<&crate::sky::SkyMap>) -> String {
    const MAP0: &str = "const SKY_MAP: bool = false;";
    const BACK0: &str = "const SKY_BACK: vec4f = vec4f(0.);";
    let Some(m) = sky else { return s };
    assert!(s.contains(MAP0) && s.contains(BACK0), "SKY_MAP, SKY_BACK lines missing from common.wgsl");
    let s = s.replace(MAP0, "const SKY_MAP: bool = true;");
    match m.background {
        Some([r, g, b]) => s.replace(BACK0, &format!("const SKY_BACK: vec4f = vec4f({r:?}, {g:?}, {b:?}, 1.);")),
        None => s,
    }
}

/// ring reset list (ring_reset.wgsl): the slot took back the cell it last held, with the same probe (rings.rs alloc)
pub const RESET_KEEP: u32 = 1 << 31;
/// ring_reset.wgsl's mark for a slot that starts with light of its own
pub const RESET_LIT: u32 = 1 << 30;
/// the bits of a reset's word that hold the probe
pub const RESET_PROBE: u32 = RESET_LIT - 1;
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
    /// its level's probe slots, and whether it counts for them: the stacks share them
    pub n: u32,
    pub level: bool,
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
    /// per level entry
    pub info: Vec<CascadeInfo>,
    /// per level its slots: position (w: level entry), normal, parent links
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
    pub mesh_mats: Vec<crate::mesh::MatRow>,
    pub lights: crate::lights::Table,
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
    /// per level what slots' irradiance data start with (light.rs; the others: zeros)
    pub light: Vec<Vec<(u32, crate::light::ProbeData)>>,
    /// the sky map (Scene::sky)
    pub sky: Option<crate::sky::Cube>,
    #[cfg(not(target_arch = "wasm32"))]
    pub bake_light: std::sync::Mutex<Option<crate::light::Bake>>,
}

/// Per level entry (stack j = e / nls, level i = e % nls): stack j is the cascade scaled by 2^j (its base spacing
/// and interval lengths), so every stack has the angular resolutions of the plain cascade (r = 4·2^i). A stack's top
/// level merges into the next stack's top (rings::parent_entry); the last stack's top traces to the scene diagonal.
pub fn cascade_info(scene: &Scene, levels: &[Level], slots: &[usize]) -> Vec<CascadeInfo> {
    let max_ray = scene.probes.max_ray.unwrap_or(scene.bounds.size.length());
    let (nl, nls) = (levels.len(), slots.len());
    levels
        .iter()
        .enumerate()
        .map(|(e, lv)| {
            let (j, i) = (e / nls, e % nls);
            let l0 = scene.probes.l0.unwrap_or(levels[0].s * 1.92) * 2f32.powi(j as i32);
            let p = 2f32.powi(i as i32);
            CascadeInfo {
                n: slots[i] as u32,
                level: j == 0,
                s: lv.s,
                r: 4 * (1 << i),
                start: l0 * (p - 1.0),
                end: if e == nl - 1 { max_ray } else { l0 * (2.0 * p - 1.0) },
            }
        })
        .collect()
}

pub fn build_init(scene: &Scene, sdf: SdfProvider, rings: crate::rings::RingSet, movers: crate::movers::MoverInit) -> SolverInit {
    let prelude = Prelude { scene: scene.wgsl, sdf: sdf.wgsl, fixed: sdf.fixed, rects: scene.rects, movers_in_clip: sdf.fields.as_ref().and_then(|f| f.clip.as_ref()).is_some_and(|c| c.movers_in_clip), mover_fine: sdf.fields.as_ref().is_some_and(|f| f.movers.iter().any(|m| m.fine)), coats: sdf.mesh_mats.iter().any(crate::mesh::MeshMaterial::coated), sharp: sdf.fields.as_ref().and_then(|f| f.clip.as_ref()).is_some_and(|c| c.sharp), sky: scene.sky };
    let v4 = |v: &bevy::math::Vec3, w: f32| [v.x, v.y, v.z, w];
    let levels: Vec<Level> = (0..rings.entries.len()).map(|e| rings.level(e)).collect();
    let levels = &levels;
    let nls = rings.nls;
    // (a free slot: the level's entry of the first stack)
    let entry = |l: usize, k: usize| rings.pools[l].cell(k).map_or(l, |c| c.0) as f32;
    SolverInit {
        prelude,
        info: cascade_info(scene, levels, &rings.pools.iter().map(|p| p.cap()).collect::<Vec<_>>()),
        nls,
        cam: scene.camera.eye.unwrap_or(scene.camera.target).to_array(),
        mins: levels.iter().map(|l| l.min.to_array()).collect(),
        torus: rings.entries.iter().map(|e| e.torus().to_array()).collect(),
        links: rings.pools.iter().map(|p| p.links.clone()).collect(),
        pos: rings.pools.iter().enumerate().map(|(l, po)| po.pos.iter().enumerate().map(|(k, p)| v4(p, entry(l, k))).collect()).collect(),
        nrm: rings.pools.iter().map(|l| l.nrm.iter().map(|n| v4(n, 0.0)).collect()).collect(),
        index: levels.iter().map(|l| l.index.clone()).collect(),
        dims: levels.iter().map(|l| l.dims.map(|d| d as i32)).collect(),
        bounds: (scene.bounds.min.to_array(), (scene.bounds.min + scene.bounds.size).to_array()),
        grid_min: scene.bounds.min.to_array(),
        s0: levels[0].s,
        mesh_mats: {
            let mut m = sdf.mesh_mats;
            scene.emitters.iter().for_each(|e| m[e.mat][11] = crate::mesh::GLOW_SOLIDS);
            scene.direct_ids.iter().for_each(|&i| m[i][11] = crate::mesh::GLOW_DIRECT);
            m
        },
        lights: crate::lights::Table::new(scene),
        direct_ids: scene.direct_ids.clone(),
        raster: sdf.raster,
        movers: Some(movers).filter(|m| m.probes() > 0),
        fields: std::sync::Mutex::new(sdf.fields),
        voxel: sdf.voxel,
        sky: None,   // (finish_build's: loaded beside the scene)
        ring_set: std::sync::Mutex::new(Some(rings)),
        cpu_sdf: std::sync::Mutex::new(Some(sdf.sdf)),
        ref_opts: Default::default(),
        ref_scene: crate::reference::RefScene::new(scene),
        time_dep: scene.wgsl.contains("frame.time") || !scene.movers.is_empty(),
        vskip: 0,
        diag: scene.bounds.size.length(),
        light: vec![],
        #[cfg(not(target_arch = "wasm32"))]
        bake_light: Default::default(),
    }
}

/// Bytes of the storage bindings whose size follows the probe rings' slots and windows (Solver::new): radiance (rgba16f,
/// r² texels per slot), the near-field tiles (every slot above level 0) and the need stamps with the cell index
/// (common.wgsl g_need). Each must fit one storage binding of the device (main.rs sizes the rings to it).
pub fn ring_binding_bytes(rings: &crate::rings::RingSet) -> [(&'static str, u64); 3] {
    let (mut rad, mut near, mut need) = (0u64, 0u64, MV_MARK_WORDS as u64);
    for (l, po) in rings.pools.iter().enumerate() {
        let (n, r) = (po.cap() as u64, 4u32 << l);
        rad += n * (r * r) as u64 * 8;
        if l != 0 {
            near += n * 64 * 16;
        }
        need += (4 + VIS_WORDS as u64) * n + 4 * n * crate::lod::units_per_probe(r) as u64;
    }
    need += rings.entries.iter().map(|e| e.slot_of.len() as u64).sum::<u64>();
    [("probe radiance", rad), ("near field", near), ("probe need + cell index", 4 * need)]
}

/// most level entries (entries.wgsl `Entries`)
pub const MAXLV: usize = 64;
/// The probe updates' work per frame at each GI quality (setting giQuality; the first is the default), in cascade texels
/// (lod.rs schedule): a fixed count, whatever the scene, the camera or the frame's time. Less work updates fewer probe
/// slices a frame: light converges and follows changes more slowly, to the same result.
pub const GI_QUALITY: [(&str, u32); 3] = [("high", 1 << 17), ("medium", 3 << 15), ("low", 1 << 16)];
/// The most texels of that work that the movers' probes take (movers.rs schedule), at every quality: what shines past a
/// moving door changes at once, and probes that follow late leave pale patches that jump away.
pub const MOVER_TEXELS: u64 = GI_QUALITY[0].1 as u64 / 16;
pub const MAXST: usize = crate::rings::MAX_STACKS;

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
    /// (r, radiance base texel, global probe base, slots): its level's, which the stacks share
    a: [[i32; 4]; MAXLV],
    /// (window nx, ny, nz, index offset)
    b: [[i32; 4]; MAXLV],
    /// (spacing, start, end, its level's first slice)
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
    /// first workgroup of the segment in the frame's range
    wg0: u32,
    /// offset, count, mode (0 every probe, 1 the LOD work list, 2 the wake list), texels per entry (0: a slice's)
    list: [u32; 4],
}

/// The frame's cascade updates (cascade.wgsl `Wave`): segments over whole workgroups, parents first, each a run's
/// slices, sub-units, directions or wake list (every probe in a full update).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct WaveUniform {
    /// segments, then the wake lists' layout in `work` (start, words per slot of lists, words per slot of counters)
    n: [u32; 4],
    /// the slices' claims' first word in `work`
    m: [u32; 4],
    seg: [[CascUniform; 4]; MAXLV],
}

/// Most workgroups of a dispatch of rays (cascades, near field, mover cascade) that may each leave a hit: more run in chunks
/// of them, which share a scratch of SCR_WORDS words per ray and a list of the hits (hit_put.wgsl).
const CHUNK_GROUPS: u32 = 8192;
const SCR_WORDS: u32 = 15;
/// seams listed per chunk of the cascades (cascade.wgsl find): a texel whose seams find no room marches them itself
const SEAM_ROOM: u32 = 2 * CHUNK_GROUPS * 64;
/// a dispatch's uniform (hit_put.wgsl `Disp`): eight words
pub const DISP_BYTES: u64 = 32;

/// The one pipeline that shades every ray pass's hits (hit_shade.wgsl), and where the solver's passes leave them.
pub struct HitPass {
    pub pipe: Pipe<wgpu::ComputePipeline>,
    /// adds the view's hits' light up per point (hit_shade.wgsl sum)
    pub sum: Pipe<wgpu::ComputePipeline>,
    pub layout: wgpu::BindGroupLayout,
    /// hit_shade.wgsl `HitU` of the solver's hits: they all use one scratch and one list, in turn
    u: wgpu::Buffer,
    work: wgpu::Buffer,
    /// the indirect dispatches: the hits' (their 256s of threads, 4, 1: hit_shade.wgsl), from byte SEAMS the cascades' listed
    /// seams', from byte ENDS that of the texels that take their results
    args: wgpu::Buffer,
    /// (words.rs)
    pub words: Words,
    /// the lists' sizes from `work` to `args` (TO_SHADE, TO_MARCH), the lists started over (START), and from WAKE on a wake
    /// slot's counters set to 0
    moves: WordMoves,
    /// per chunk of the near field's or the mover cascade's rays the dispatch's uniform (hit_put.wgsl `Disp`), at a
    /// dynamic offset (chunk_layout, chunk_binding)
    chunk_ub: wgpu::Buffer,
    /// in place of the view's lists
    no_list: wgpu::Buffer,
    stride: u64,
}

const SEAMS: u64 = 12;
const ENDS: u64 = 24;
const TO_SHADE: usize = 0;
const TO_MARCH: usize = 1;
const START: usize = 2;
const WAKE: usize = 3;

/// The cascades' lists in `work` (word): the listed seams', and that of their texels
fn seam_lists(scr0: u32) -> [u32; 2] {
    let seams = scr0 + CHUNK_GROUPS * 64 * (SCR_WORDS + 1) + 2;
    [seams, seams + SEAM_ROOM + 2]
}

impl HitPass {
    /// `groups`: the most workgroups the chunked passes have
    fn new(device: &wgpu::Device, prelude: &Prelude, g0_layout: &wgpu::BindGroupLayout, work: &wgpu::Buffer, scr0: u32, groups: u32, wake: &WakeLayout) -> Self {
        let list = scr0 + CHUNK_GROUPS * 64 * SCR_WORDS;
        let align = device.limits().min_uniform_buffer_offset_alignment as u64;
        let stride = DISP_BYTES.div_ceil(align) * align;
        let mut chunks: Vec<u8> = vec![];
        for g in (0..groups.max(1)).step_by(CHUNK_GROUPS as usize) {
            chunks.extend_from_slice(bytemuck::cast_slice(&[g, 0, scr0, list, 0, 0, 0, 0]));
            chunks.resize(chunks.len().next_multiple_of(stride as usize), 0);
        }
        let layout = layout(device, "hit shade", &[uniform_entry(0), storage_entry(1, false), storage_entry(2, false), storage_entry(3, true)]);
        let p = prelude.clone();
        let text = std::sync::Arc::new(move || format!("{}\n{}\n{}", p.text().replace(crate::movers::MOVER_STUB, &src("mover_lookup.wgsl")), src("hit.wgsl"), src("hit_shade.wgsl")));
        let text2 = text.clone();
        let args = storage_init_usage(device, "hit dispatch", &[[0u32, 4, 1], [0, 1, 1], [0, 4, 1]], wgpu::BufferUsages::INDIRECT);
        let words = Words::new(device);
        let [seams, ends] = seam_lists(scr0);
        let size = |list: u32, to: u64| [list + 1, to as u32 / 4, 1, 0];
        let mut moves = vec![
            Moves { copy: [size(list, 0), [0; 4]], ..Default::default() },
            Moves { copy: [size(seams, SEAMS), size(ends, ENDS)], ..Default::default() },
            Moves { zero: [list, seams, ends].map(|l| [l, 2, 0, 0]), ..Default::default() },
        ];
        moves.extend((0..WAKE_SLOTS).map(|s| Moves { zero: [[wake.counter(s, 0), wake.hdr, 0, 0], [0; 4], [0; 4]], ..Default::default() }));
        let moves = words.moves(device, work, &args, &moves);
        let pipe = compute_pipeline(device, "hit shade", move || text(), &[g0_layout, &layout]);
        let sum = compute_pipeline_entry(device, "hit sum", move || text2(), "sum", &[g0_layout, &layout]);
        Self {
            pipe,
            sum,
            layout,
            u: uniform_init(device, "hit shade", &[0, 0, scr0, list, 0, 0, 0, 0]),
            work: work.clone(),
            args,
            words,
            moves,
            no_list: storage_zeroed(device, "no view hits", 16),
            chunk_ub: storage_init_usage(device, "ray chunks", &chunks, wgpu::BufferUsages::UNIFORM),
            stride,
        }
    }
    /// Group 1 for the solver's hits whose pass writes `out` (hit_shade.wgsl hit_out).
    pub fn bind(&self, device: &wgpu::Device, out: &wgpu::Buffer) -> wgpu::BindGroup {
        bind_group(device, "hit shade", &self.layout, &[self.u.as_entire_binding(), self.work.as_entire_binding(), out.as_entire_binding(), self.no_list.as_entire_binding()])
    }
    pub fn chunk_binding(&self) -> wgpu::BindingResource<'_> {
        wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &self.chunk_ub, offset: 0, size: wgpu::BufferSize::new(DISP_BYTES) })
    }
    pub fn work(&self) -> wgpu::BindingResource<'_> {
        self.work.as_entire_binding()
    }
    /// A pass's rays, of which at most `hits` leave a hit, in chunks whose hits the scratch holds: each one's rays and its
    /// uniform's dynamic offset.
    pub fn chunks(&self, rays: u32, hits: u64) -> impl Iterator<Item = (u32, u32)> {
        let (room, stride) = (CHUNK_GROUPS * 64, self.stride as u32);
        let most = if hits <= room as u64 { rays.max(1) } else { room };
        (0..rays.div_ceil(most)).map(move |i| ((rays - i * most).min(most), i * stride))
    }
    /// Start the lists over, in the pass that fills them.
    pub fn start(&self, pass: &mut wgpu::ComputePass, words: &wgpu::ComputePipeline) {
        self.moves.run(pass, words, START);
    }
    /// Shade the hits the solver's pass just listed, timed as `label`.
    pub fn shade(&self, enc: &mut wgpu::CommandEncoder, timer: &mut GpuTimer, label: &str, pipe: &wgpu::ComputePipeline, g0: &wgpu::BindGroup, bg: &wgpu::BindGroup) {
        self.run(enc, timer, label, g0, bg, &self.args, (&self.moves, TO_SHADE), &[(pipe, 0)]);
    }
    /// Run each pipeline over its list (hit_shade.wgsl), whose dispatch is at a byte of `args`, in one pass, once `sizes` brought them there.
    #[allow(clippy::too_many_arguments)]
    pub fn run(&self, enc: &mut wgpu::CommandEncoder, timer: &mut GpuTimer, label: &str, g0: &wgpu::BindGroup, bg: &wgpu::BindGroup, args: &wgpu::Buffer, sizes: (&WordMoves, usize), runs: &[(&wgpu::ComputePipeline, u64)]) {
        let Some(words) = self.words.pipe() else { return };
        serial_barrier(enc);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes: timer.writes(label) });
        sizes.0.run(&mut pass, &words, sizes.1);
        pass.set_bind_group(0, g0, &[]);
        pass.set_bind_group(1, bg, &[]);
        for (pipe, at) in runs {
            pass.set_pipeline(pipe);
            pass.dispatch_workgroups_indirect(args, *at);
        }
    }
}

/// irradiance pass: (offset, count, use list, near mode), (near base, -, -, -)
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct IrrUniform {
    list: [u32; 4],
    near: [u32; 4],
}

/// The light visibility cache's passes (light_vis.wgsl): the sizes of this frame's work, and per entry point its pipeline
/// and list binding (`march`: for the marches, then for the probes).
struct VisPasses {
    args: wgpu::Buffer,
    scan: (Pipe<wgpu::ComputePipeline>, wgpu::BindGroup),
    march: (Pipe<wgpu::ComputePipeline>, [wgpu::BindGroup; 2]),
}

/// `VisPasses::args` as a frame starts, for n probes
fn vis_sizes(n: u32) -> [u32; 128] {
    let mut v = [0; 128];
    v[..6].copy_from_slice(&[0, 1, 1, 0, 0, 3 * n]);
    v[64..70].copy_from_slice(&[0, 1, 1, 0, 1, 0]);
    v
}

/// What this frame's update does (decided in `prepare`).
enum Plan {
    /// every probe of every level, then the near field of every coarse probe (`near_all` of them)
    Full { near_all: u32 },
    /// `near`: the list's near fields to trace, `near_irr`: the coarse probes to integrate from the same offset;
    /// `wake`: the wake slot run this frame (None: no change marks, contribution scheduling off)
    Lod { irr: (u32, u32), near: (u32, u32), near_irr: u32, wake: Option<u32> },
}

/// wake lists (cascade.wgsl): slots, one run per frame (lod.rs LATENCY + 1: a slot is never filled while it runs)
const WAKE_SLOTS: u32 = crate::lod::LATENCY + 1;
const WAKE_HDR: u32 = 3;

/// The wake lists' layout in words, in the LOD work buffer after the work list (from `at`; one buffer, as the cascade
/// pass's storage bindings are at the limit): per slot WAKE_HDR counters (the slices, the irradiance and the
/// near-field probes), then the frame's words (cascade.wgsl), then from `at + lists` per slot `stride`
/// words of lists (the slices, room for `slices`, then the irradiance and the near-field probes, `n_total` each), then
/// the runs' lists of the frame, `slices` in all (cascade.wgsl run_list).
#[derive(Clone, Copy)]
struct WakeLayout {
    at: u32,
    lists: u32,
    stride: u32,
    slices: u32,
    n_total: u32,
    nl: u32,
}

impl WakeLayout {
    fn counter(&self, slot: u32, i: u32) -> u32 {
        self.at + slot * WAKE_HDR + i
    }
    fn list(&self, slot: u32) -> u32 {
        self.at + self.lists + slot * self.stride
    }
    /// the frame's words; of them per run and key the slices that waited, and what the sweeps found, for lod.rs `apply_marks`
    fn frame(&self) -> u32 {
        self.at + WAKE_SLOTS * WAKE_HDR
    }
    fn waited(&self) -> [u32; 2] {
        [self.frame() + self.nl, self.nl * crate::lod::KEYS as u32]
    }
    fn found(&self) -> u32 {
        self.frame() + self.nl * (1 + 2 * crate::lod::KEYS as u32)
    }
    /// the runs' lists of the frame
    fn runs(&self) -> u32 {
        self.list(WAKE_SLOTS)
    }
    /// words in all, from `at`
    fn len(&self) -> u32 {
        self.lists + WAKE_SLOTS * self.stride + self.slices
    }
}

/// wake_order.wgsl's uniform
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct OrderUniform {
    h: [u32; 4],
    f: [u32; 4],
    n: [u32; 4],
    run: [[u32; 4]; MAXLV],
}

/// LOD settings for one frame (settings lod/lodPx/lodVis/lodHit + camera position).
pub struct LodParams {
    pub on: bool,
    pub cam: [f32; 3],
    pub r: f32,
    pub hit_c0: bool,
    /// the shaders mark the probes they read and the slices that changed (lod.rs, contribution and change)
    pub marks: bool,
    /// record which probes update (probe-age overlay)
    pub track_age: bool,
    /// the probe updates' work this frame, in cascade texels (GI_QUALITY)
    pub work: u32,
    /// FrameState::now
    pub now: f32,
}

/// The frame's CPU budget for the work a camera move brings in, when the caller budgets it (the viewer, benchmarks):
/// nominal ms on one thread, times the worker threads, for the clipmap's bricks. Counted in work (bricks) at nominal
/// costs, so the same camera path does the same work on a machine whatever its timing.
pub const FRAME_CPU_MS: f64 = 4.0;

pub struct CascadeGpu {
    pub info: CascadeInfo,
    /// this level's probe positions (overlay)
    pub pos: wgpu::Buffer,
    u: CascUniform,
}

/// The numbers of the frames' lists, and which frames update in full instead.
#[derive(Default)]
struct Turns {
    /// the last LOD frame's number (the contribution marks'), and the last one given to a job's list: past `stamp` while
    /// that list is still to run
    stamp: u32,
    handed: u32,
    /// (bounce, light_on) of the last full update with LOD wanted; None: the next LOD frame is a full one
    full_key: Option<(bool, bool)>,
}

impl Turns {
    /// Whether a frame updates everything: with LOD off, on the first LOD frame, whenever bounce or lightOn change, and
    /// where a batch without lists is applied.
    fn is_full(&self, want: bool, key: (bool, bool)) -> bool {
        !want || self.full_key != Some(key)
    }
    /// The number of a job's first list, which runs after `left` more frames; the others count on from it.
    fn hand(&mut self, left: u32, lists: usize) -> u32 {
        let first = self.stamp + 1 + left;
        if lists > 0 {
            self.handed = first + lists as u32 - 1;
        }
        first
    }
    /// A batch with this many lists is applied. One made with LOD off has none, so nothing but a full update traces the
    /// cells it brings.
    fn applied(&mut self, lists: usize) {
        if lists == 0 {
            self.full_key = None;
        }
    }
    /// LOD is off: the lists still to come do not run. The schedule has them down as run at their numbers, so later ones
    /// count on from there.
    fn skip(&mut self) {
        self.stamp = self.stamp.max(self.handed);
    }
}

/// How many frames' numbers pass before a job's first list, when it starts in a frame whose lists are `n`, the next of them
/// `at`, with a finished batch of `ready` lists still uploading.
fn lists_left(n: usize, at: usize, ready: Option<usize>, is_full: bool) -> u32 {
    (n.saturating_sub(at).max(!is_full as usize) + ready.unwrap_or(0)) as u32
}

pub struct Solver {
    /// shader prelude; every pass builds on it
    pub prelude: Prelude,
    /// frame.static_lights (common.wgsl): 1 if a static surface can be a direct light (`static_lights`)
    pub static_lights: u32,
    /// it has small glowing solids (scenes/emitters.rs): the near trace adds their light (view.wgsl near_emit_main)
    pub emitters: bool,
    pub cascades: Vec<CascadeGpu>,
    /// the runs (rings.rs `runs`), and this frame's chunks of workgroups: the dispatches (first workgroup, workgroups) of
    /// each, all of it and then its part of each run, the last run first
    runs: Vec<usize>,
    chunks: Vec<Vec<(u32, u32)>>,
    /// the segments (cascade.wgsl `Wave`), and the dispatches (`Disp`, in the order of `chunks`), `disp_stride` bytes
    /// apart, a dynamic offset of `wave_bg`, at most `disp_max` of them
    wave_ub: wgpu::Buffer,
    disp_ub: wgpu::Buffer,
    wave_bg: wgpu::BindGroup,
    disp_stride: u64,
    disp_max: usize,
    /// the slices' claims' and the cascade dispatches' scratch's first words in `work`
    claim0: u32,
    scr0: u32,
    /// the wake lists in `work`; the sizes of the passes that follow the cascades from this frame's
    wake_lay: WakeLayout,
    wake_args: wgpu::Buffer,
    wake_args_pipe: Pipe<wgpu::ComputePipeline>,
    wake_args_bg: wgpu::BindGroup,
    wake_args_u: wgpu::Buffer,
    wake_order_pipe: [Pipe<wgpu::ComputePipeline>; 2],
    wake_order_bg: wgpu::BindGroup,
    wake_order_u: wgpu::Buffer,
    irr_bg_wake: wgpu::BindGroup,
    irr_u_wake: wgpu::Buffer,
    irr_bg_wake_near: wgpu::BindGroup,
    irr_u_wake_near: wgpu::Buffer,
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
    /// the cascade's kernels: cascade.wgsl main, march, resolve, merge
    casc_pipe: [Pipe<wgpu::ComputePipeline>; 4],
    /// in-process A/B (env CASC_AB='from=>to', several joined by '&&&', substituted in the composed cascade source):
    /// odd frames run this one, timed as "cascade trace B" and so on
    casc_pipe_b: Option<[Pipe<wgpu::ComputePipeline>; 4]>,
    /// every ray pass's hits, and group 1 for the cascades' and the near field's
    pub hit: HitPass,
    hit_bg: wgpu::BindGroup,
    hit_bg_near: wgpu::BindGroup,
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
    /// coarse probes: near field (near_field.wgsl) and integration (near_irr.wgsl)
    near_pipe: Pipe<wgpu::ComputePipeline>,
    near_irr_pipe: Pipe<wgpu::ComputePipeline>,
    near_bg: wgpu::BindGroup,
    near_u: wgpu::Buffer,
    work: wgpu::Buffer,
    /// per-probe contribution stamps (group 0 binding 18), their words before the cell index, and their readback
    need: wgpu::Buffer,
    need_len: i32,
    need_rb: crate::lod::NeedReadback,
    /// the stamps as the scheduler reads them (need_bits.wgsl), and the pass that writes them
    need_bits: wgpu::Buffer,
    need_bits_u: wgpu::Buffer,
    need_bits_bg: wgpu::BindGroup,
    need_bits_pipe: Pipe<wgpu::ComputePipeline>,
    /// probe rings: slots that took in a new cell, reset on the GPU before the frame's passes, and the cell index's changes
    /// (ring_reset.wgsl): the lists not yet run, their upload, how many entries, and whether encode ran them
    reset_pipe: Pipe<wgpu::ComputePipeline>,
    reset_bg: wgpu::BindGroup,
    reset_list: wgpu::Buffer,
    /// LodParams::now of the frame being prepared
    now: f32,
    reset_u: wgpu::Buffer,
    /// (global probe | RESET_KEEP or RESET_LIT, first texel | log2(r) << 28, 0 at a stack's level 0)
    reset_pending: Vec<[u32; 2]>,
    /// (`Writes::cells`)
    cells_pending: Vec<[u32; 2]>,
    /// the probes' irradiance data (irradiance.wgsl)
    irr: wgpu::Buffer,
    #[cfg(not(target_arch = "wasm32"))]
    bake_light: Option<crate::light::Bake>,
    n_reset: u32,
    reset_ran: std::sync::atomic::AtomicBool,
    /// probe-age overlay (debug): per probe the frame of its last update, and the state uploaded for the overlay
    /// (bits 0-9 frames since the update, 10 active, 11 far)
    pub age: wgpu::Buffer,
    age_last: Vec<u32>,
    age_frame: u32,
    /// the probes' CPU work (probe_job.rs)
    job: Runner,
    /// frames the running job has taken so far, and how many lists the next one makes
    job_frames: usize,
    lists: usize,
    /// the two jobs' time a frame where they have no thread (the rings' job has what this one leaves, and at least
    /// SLICE_LEAST); and what they took this frame
    pub slice: crate::probe_job::Slice,
    pub sliced: f64,
    /// whether this frame's `prepare` starts a job (follow_rings)
    start: bool,
    /// the batch whose lists run, the next of them (past the end: they run again), and the finished batch after it
    batch: Batch,
    at: usize,
    ready: Option<Batch>,
    /// the finished batch's writes on their way to the GPU (`stage`), and how many bytes of them are there
    stage_buf: Option<wgpu::Buffer>,
    staged: usize,
    /// the batch finished while `ready` was still uploading
    next: Option<Batch>,
    /// for the next job: ring updates, read-back marks, where the moving objects were
    ring_updates: Vec<crate::rings::RingUpdate>,
    marks: Option<Vec<u32>>,
    trails: Trails,
    turns: Turns,
    /// the newest of the LOD frames' numbers read back
    newest: u32,
    /// per level entry its level's first global probe
    pub bases: Vec<u32>,
    plan: Plan,
    /// the last `prepare`'s CPU sections (ms)
    pub cpu_ms: Vec<(&'static str, f64)>,
    /// frame-uniform LOD fields for this frame: (camera, R), (on, band, hit c0, -)
    pub lod_u: [[f32; 4]; 2],
    /// per run (total, active, updated) of the last update (HUD)
    pub lod_stats: Vec<[u32; 3]>,
    n_total: u32,
    pub grid: ([i32; 3], [f32; 3], f32),
    /// primary-hit normal offset into the GI field, and primary ray length
    pub bias: f32,
    pub t_max: f32,
    /// probe rings (rings.rs): the job that moves their windows with the camera, and where their boxes lie
    rings: crate::rings::RingJob,
    boxes: crate::rings::Boxes,
    lx: EntriesUniform,
    entries_u: wgpu::Buffer,
    pn_buf: wgpu::Buffer,
    /// the scene's materials, which start at vec4 `mats_at` of `pn_buf`
    mats: Vec<crate::mesh::MatRow>,
    mats_at: u64,
    /// the table of the lights, behind the materials
    lights: crate::lights::Table,
    /// first global probe above the base levels (every stack's level 0 comes first)
    near_base: u32,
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
                tex3d_entry(13, wgpu::TextureSampleType::Float { filterable: true }),
                wgpu::BindGroupLayoutEntry { ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Uint, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, ..tex3d_entry(14, wgpu::TextureSampleType::Uint) },
                uniform_entry(15),
                tex3d_entry(16, wgpu::TextureSampleType::Float { filterable: true }),
                storage_entry(17, true),
                storage_entry(18, false),
                cube_entry(19),
            ],
        );
        let sdf_samp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("sdf"),
            // the clipmap's dense samples are stored toroidally (sdf_clip.wgsl clip_dense)
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            // (the sky map's levels: the other textures have one)
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let sky_view = crate::sky::texture(device, queue, init.sky.as_ref());
        let fields = crate::clipmap::FieldGpu::new(device, queue, init.fields.lock().unwrap().take(), &sdf_samp);
        // the clipmap's brick pool, page table, dense samples, movers' brick pool and records (1×1×1 dummies without one: analytic scenes)
        let [sdf_vol_view, sdf_mat_view, sdf_dense_view, sdf_mv_view, sdf_rec_view] = fields.clip_views().unwrap_or_else(|| {
            let dummy = |label, format| device.create_texture(&tex3d_one(label, format)).create_view(&Default::default());
            [
                dummy("sdf vol", wgpu::TextureFormat::R16Float),
                dummy("sdf mat", wgpu::TextureFormat::R32Uint),
                dummy("sdf dense", wgpu::TextureFormat::R16Float),
                dummy("sdf mv", wgpu::TextureFormat::Rgba8Unorm),
                device.create_texture(&crate::clipmap::rec_desc(1, 1, wgpu::TextureUsages::empty())).create_view(&Default::default()),
            ]
        });
        let disp_size = std::num::NonZeroU64::new(DISP_BYTES);
        let casc_layout = layout(
            device,
            "cascade group1",
            &[
                dyn_uniform_entry(0, DISP_BYTES),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, false),
                uniform_entry(4),
            ],
        );
        let irr_layout =
            layout(device, "irr group1", &[storage_entry(0, false), uniform_entry(1), storage_entry(2, true), storage_entry(3, true)]);
        let near_layout = layout(device, "near group1", &[uniform_entry(0), storage_entry(1, false), storage_entry(2, false), dyn_uniform_entry(3, DISP_BYTES)]);
        let dummy = storage_zeroed(device, "dummy", 64);

        // The levels' slots, one level after the other: global probe index = the level's base + slot, level 0 first (the
        // base probes: light visibility, irradiance); radiance texel = the level's base + k*r*r + y*r + x.
        let nl = init.info.len();
        let nls = init.nls;
        assert!(nl <= MAXLV, "at most {MAXLV} level entries");
        let rings: crate::rings::RingSet = init.ring_set.lock().unwrap().take().expect("solver built once per init");
        let mut lu = LevelsUniform::zeroed();
        let mut lx = EntriesUniform::zeroed();
        let (mut base, mut rad_base, mut idx_off, mut ubase) = (0i32, 0i64, 0i32, 0u32);
        let n_base = init.info[0].n as i32;
        let mut index_all: Vec<i32> = Vec::new();
        let mut pos_all: Vec<[f32; 4]> = Vec::new();
        let mut nrm_all: Vec<[f32; 4]> = Vec::new();
        for (i, c) in init.info[..nls].iter().enumerate() {
            for e in (i..nl).step_by(nls) {
                lx.a[e] = [c.r as i32, rad_base as i32, base, c.n as i32];
                lx.c[e][3] = ubase as f32;
            }
            pos_all.extend_from_slice(&init.pos[i]);
            nrm_all.extend_from_slice(&init.nrm[i]);
            base += c.n as i32;
            rad_base += c.n as i64 * (c.r * c.r) as i64;
            ubase += c.n * crate::lod::units_per_probe(c.r);
        }
        for (i, c) in init.info.iter().enumerate() {
            let d = init.dims[i];
            lx.b[i] = [d[0], d[1], d[2], idx_off];
            lx.c[i][..3].copy_from_slice(&[c.s, c.start, c.end]);
            lx.d[i] = [init.mins[i][0], init.mins[i][1], init.mins[i][2], 0.0];
            lx.o[i] = [init.torus[i][0], init.torus[i][1], init.torus[i][2], 0];
            index_all.extend(init.index[i].iter().map(|&k| if k < 0 { -1 } else { k + lx.a[i][2] }));
            idx_off += init.index[i].len() as i32;
        }
        for e in 0..nl {
            let (lo, hi) = rings.lattice(e);
            lx.lo[e] = [lo.x, lo.y, lo.z, 0];
            lx.hi[e] = [hi.x, hi.y, hi.z, 0];
        }
        lx.st = [nls as i32, rings.stacks() as i32, n_base, 0];
        let ring_box = ring_edges(&rings.boxes, bevy::math::Vec3::from_array(init.cam));
        lx.ring_lo = ring_box.0;
        lx.ring_hi = ring_box.1;
        let max_bind = device.limits().max_storage_buffer_binding_size as u64;
        let mb = |t: i64| (t as f64 * 8.0 / 1048576.0 * 10.0).round() / 10.0;
        let ring_bytes = ring_binding_bytes(&rings);
        println!(
            "probe memory: radiance {} MB, near field {} MB, need + cell index {} MB; radiance per level (MB): {:?}",
            mb(rad_base),
            mb((base - n_base) as i64 * 64 * 2),
            mb(ring_bytes[2].1 as i64 / 8),
            init.info[..nls].iter().map(|c| mb(c.n as i64 * (c.r * c.r) as i64)).collect::<Vec<_>>()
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
        // the lights' table in g_pn, after the materials: where it starts, and how many
        lu.bmin[3] = (pos_all.len() + nrm_all.len() + 3 * init.mesh_mats.len()) as f32;
        lu.bmax[3] = init.lights.len() as f32;
        let levels_u = uniform_init(device, "levels", &lu);
        let entries_u = uniform_init(device, "level entries", &lx);
        // positions, normals, mesh materials in one buffer (common.wgsl g_pn)
        let mut pn_all = pos_all;
        pn_all.extend_from_slice(&nrm_all);
        let mats_at = pn_all.len() as u64;
        pn_all.extend(init.mesh_mats.iter().flat_map(|m| [0, 4, 8].map(|i| [m[i], m[i + 1], m[i + 2], m[i + 3]])));
        pn_all.extend_from_slice(init.lights.sent());
        // mover probes follow in g_pn (local pos / normal) and g_irr (irradiance, every level): see movers.rs
        let mover_pn_at = pn_all.len() as u32;
        if let Some(m) = init.movers.as_ref() {
            pn_all.extend_from_slice(&m.loc);
        }
        let pos = storage_init(device, "pos+nrm+mats", &pn_all);
        let irr = storage_zeroed(device, "probe data", (n_total + n_mv) as u64 * 5 * 16);
        // (the first probes are new ones: each waits for its first update (ring_reset.wgsl), but lookups read those that come with light)
        let mut first = vec![crate::light::WAITS; n_total as usize];
        for (e, l) in init.light.iter().enumerate() {
            l.iter().for_each(|(k, d)| first[(lx.a[e][2] as u32 + k) as usize] = crate::light::words(d));
        }
        queue.write_buffer(&irr, 0, bytemuck::cast_slice(&first));
        // radiance: rgba16f (common.wgsl rad_pack)
        let rad = storage_zeroed(device, "rad all", rad_base as u64 * 8);
        // LOD: per-frame work list (slices, then sub-units of slices not due, then the sweep's directions, at most
        // lod.rs SWEEP_DIRS per probe, then irradiance and near-field entries),
        // then the wake lists and counters (cascade.wgsl), then the slices' claims, the cascade
        // dispatches' scratch (a chunk's) and their hit list
        let wake_lay = {
            let at = (n_units as u64 + rad_base as u64 / crate::lod::SUB_TEXELS as u64 + 10 * n_total as u64 + 16) as u32;
            // (the first stack's top level has its list among the levels', the others' follow)
            let top = &init.info[nls - 1];
            let slices = n_units + (nl / nls - 1) as u32 * top.n * crate::lod::units_per_probe(top.r);
            let stride = slices + 2 * n_total;
            WakeLayout { at, lists: WAKE_SLOTS * WAKE_HDR + nl as u32 * (1 + 2 * crate::lod::KEYS as u32) + 1, stride, slices, n_total, nl: nl as u32 }
        };
        // (the slices' claims lie between the wake lists and the scratch; after it the hit list, the seams' and that of their texels)
        let claim0 = wake_lay.at as u64 + wake_lay.len() as u64;
        let scr0 = claim0 + n_units as u64;
        let work = storage_zeroed(device, "lod work", (scr0 + CHUNK_GROUPS as u64 * 64 * (SCR_WORDS as u64 + 2) + SEAM_ROOM as u64 + 6) * 4);
        let scr0 = u32::try_from(scr0).expect("LOD work list beyond 2^32 words");
        let need = {
            let mut v = vec![0u32; need_len as usize];
            v[..4 * n_total as usize].iter_mut().skip(3).step_by(4).for_each(|w| *w = 1);   // (cascade.wgsl has_light)
            v.extend(index_all.iter().map(|&k| k as u32));
            storage_init_usage(device, "probe need + cell index", &v, wgpu::BufferUsages::COPY_SRC)
        };
        // the marks, then the wake counters of the slot run in the frame copied (lod.rs apply_marks: wake demand), then
        // the movers' read stamps (movers.rs apply_marks)
        let need_rb = crate::lod::NeedReadback::new(device, crate::lod::mark_words(n_total), wake_lay.waited()[1] + 1 + MV_MARK_WORDS as u32);
        assert!(n_units < 1 << 24 && nl <= MAXLV, "a waiting slice's entry holds 24 bits of slice");
        let need_bits = storage_zeroed(device, "probe need bits", crate::lod::mark_words(n_total) as u64 * 4);
        let need_bits_u = uniform_init(device, "need bits", &[n_total, 0, 0, 0]);
        let nb_layout = layout(device, "need bits", &[storage_entry(0, true), storage_entry(1, false), uniform_entry(2)]);
        let need_bits_bg = bind_group(device, "need bits", &nb_layout, &[need.as_entire_binding(), need_bits.as_entire_binding(), need_bits_u.as_entire_binding()]);
        let need_bits_pipe = compute_pipeline(device, "need bits", || src("need_bits.wgsl").to_string(), &[&nb_layout]);
        // the indirect dispatch sizes of the wake slot run each frame, and of the next one's order
        let wake_args = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wake dispatch sizes"),
            size: 36,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let reset_layout = layout(device, "ring reset", &[storage_entry(0, false), storage_entry(1, true), uniform_entry(2), storage_entry(3, false), storage_entry(4, false)]);
        let reset_list = storage_zeroed(device, "ring reset list", (n_total as u64 + mover_cells_at as u64) * 8 + 64);
        let reset_u = uniform_init(device, "ring reset", &[0u32, vis_at as u32, 0, 0]);
        let reset_bg = bind_group(device, "ring reset", &reset_layout, &[need.as_entire_binding(), reset_list.as_entire_binding(), reset_u.as_entire_binding(), rad.as_entire_binding(), irr.as_entire_binding()]);
        let reset_pipe = compute_pipeline(
            device,
            "ring reset",
            || format!("const VIS_WORDS: i32 = {VIS_WORDS};\n{}", src("ring_reset.wgsl")),
            &[&reset_layout],
        );
        let bases: Vec<u32> = (0..nl).map(|i| lx.a[i][2] as u32).collect();
        let near_base = n_base as u32;
        let near_buf = storage_zeroed(device, "near field", ((n_total - near_base) as u64 * 64 * 16).max(64));

        // parent links per global probe (a level without parents leaves its own zeroed)
        let mut links_all = vec![ParentLink { idx: [-1; 8], w: [0.0; 8] }; n_total as usize];
        for i in 0..nls {
            if let Some(l) = init.links.get(i).filter(|l| !l.is_empty()) {
                assert!(l.len() <= init.info[i].n as usize, "level {i}: more parent links than probe slots");
                let b = lx.a[i][2] as usize;
                links_all[b..b + l.len()].copy_from_slice(l);
            }
        }
        let par = storage_init(device, "parent links", &links_all);
        let pos_of: Vec<wgpu::Buffer> = init.pos.iter().map(|p| storage_init(device, "level positions", p)).collect();
        let cascades: Vec<CascadeGpu> = (0..nl)
            .map(|i| {
                let upper = crate::rings::parent_entry(i, nls, nl);
                let u = CascUniform { lv: i as i32, ulv: upper.unwrap_or(i) as i32, has_upper: upper.is_some() as u32, wg0: 0, list: [0; 4] };
                CascadeGpu { info: init.info[i].clone(), pos: pos_of[i % nls].clone(), u }
            })
            .collect();
        // a run's parents merge before it, in a dispatch of their own: the last run first
        let runs = crate::rings::runs(nls, nl / nls);
        // the dispatches of a full update, the most a frame has: each chunk's, then its part of each run
        let full_groups: u64 = runs.iter().map(|&e| (init.info[e].n as u64 * (init.info[e].r * init.info[e].r) as u64).div_ceil(64) + 3).sum();
        let disp_max = (full_groups.div_ceil(CHUNK_GROUPS as u64) as usize + 1) * (1 + runs.len());
        let align = device.limits().min_uniform_buffer_offset_alignment as u64;
        let disp_stride = DISP_BYTES.div_ceil(align) * align;
        let uniform = |label, size| device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let disp_ub = uniform("cascade dispatches", disp_stride * disp_max as u64);
        let wave_ub = uniform("cascade segments", std::mem::size_of::<WaveUniform>() as u64);
        queue.write_buffer(&wave_ub, 0, bytemuck::cast_slice(&[0, wake_lay.at, wake_lay.stride, WAKE_HDR, claim0 as u32, wake_lay.frame(), wake_lay.list(0), wake_lay.runs()]));
        let wave_bg = bind_group(
            device,
            "cascade",
            &casc_layout,
            &[
                wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &disp_ub, offset: 0, size: disp_size }),
                par.as_entire_binding(),
                rad.as_entire_binding(),
                work.as_entire_binding(),
                wave_ub.as_entire_binding(),
            ],
        );
        let wake_args_layout = layout(device, "wake args", &[storage_entry(0, true), storage_entry(1, false), uniform_entry(2)]);
        let wake_args_u = uniform_init(device, "wake args", &[0u32; 4]);
        let wake_args_bg = bind_group(
            device,
            "wake args",
            &wake_args_layout,
            &[work.as_entire_binding(), wake_args.as_entire_binding(), wake_args_u.as_entire_binding()],
        );
        let wake_args_pipe = compute_pipeline(device, "wake args", || src("wake_args.wgsl").to_string(), &[&wake_args_layout]);
        let order_layout = layout(device, "wake order", &[storage_entry(0, false), storage_entry(1, false), uniform_entry(2)]);
        let wake_order_u = uniform("wake order", std::mem::size_of::<OrderUniform>() as u64);
        let wake_order_bg = bind_group(device, "wake order", &order_layout, &[work.as_entire_binding(), need.as_entire_binding(), wake_order_u.as_entire_binding()]);
        let wake_order_pipe = [("wake count", "count"), ("wake order", "place")].map(|(l, e)| compute_pipeline_entry(device, l, || src("wake_order.wgsl").to_string(), e, &[&order_layout]));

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
                    wgpu::BindingResource::TextureView(&sdf_mv_view),
                    wgpu::BindingResource::TextureView(&sdf_rec_view),
                    fields.u.as_entire_binding(),
                    wgpu::BindingResource::TextureView(&fields.pool_view),
                    fields.data.as_entire_binding(),
                    need.as_entire_binding(),
                    wgpu::BindingResource::TextureView(&sky_view),
                ],
                &[1, 3],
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
        let hit = HitPass::new(device, &prelude, &g0_layout, &work, scr0, (n_total - near_base).max(movers.most_groups()), &wake_lay);
        // (the cascades' hits take their light in place: nothing writes the output, which can't be `dummy`, read in g0_casc)
        let hit_bg = hit.bind(device, &storage_zeroed(device, "no hit output", 64));
        let hit_bg_near = hit.bind(device, &near_buf);
        let near_u = uniform_init(device, "near u", &[0u32; 4]);
        let near_bg = bind_group(
            device,
            "near",
            &near_layout,
            &[near_u.as_entire_binding(), work.as_entire_binding(), near_buf.as_entire_binding(), hit.chunk_binding()],
        );
        // the wake lists' level-0 and coarse irradiance read their lists and counts from the work buffer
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
        let entries = (0..nl)
            .map(|e| {
                let c = &init.info[e];
                let index = need_len as u32 + lx.b[e][3] as u32;
                let inner = inner_box(&(lx.ring_lo, lx.ring_hi), lx.c[e][0], e, nls);
                InitEntry { s: c.s, dims: init.dims[e].map(|d| d.max(1) as usize), start: c.start, end: c.end, min: init.mins[e], inner, index }
            })
            .collect();
        let pools = (0..nls)
            .map(|l| {
                let r = init.info[l].r;
                PoolData {
                    pos: init.pos[l].clone(),
                    nrm: init.nrm[l].clone(),
                    links: init.links[l].clone(),
                    base: lx.a[l][2] as u32,
                    tex: lx.a[l][1] as u32,
                    r,
                    lr: if l == 0 { 0 } else { r.ilog2() },
                }
            })
            .collect();

        // ray hits on a mover take its irradiance from the mover's own probes (as the viewer does), not from world
        // probes, which see the mover itself: a bright mover would light itself (gi-showcase reflector card: red 2x)
        let casc_src = {
            let p = prelude.clone();
            move || {
                let text = p.text().replace(crate::movers::MOVER_STUB, &src("mover_lookup.wgsl"));
                format!("{}\n{}\n{}\n{}", text, src("hit.wgsl"), src("hit_put.wgsl"), src("cascade.wgsl"))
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
            [("cascade trace B", "main"), ("cascade march B", "march"), ("cascade resolve B", "resolve"), ("cascade merge B", "merge")].map(|(l, e)| compute_pipeline_entry(device, l, src.clone(), e, &[&g0_layout, &casc_layout]))
        });
        let casc_pipe = [("cascade trace", "main"), ("cascade march", "march"), ("cascade resolve", "resolve"), ("cascade merge", "merge")].map(|(l, e)| compute_pipeline_entry(device, l, casc_src.clone(), e, &[&g0_layout, &casc_layout]));
        let p = prelude.clone();
        let vis = prelude.vis_cache().then(|| {
            // the marches and the probes with work, written by the scan (VisArgs: per dispatch [workgroups, 1, 1, count,
            // mode, first word]), and the lists: 3 words per probe, then a march per probe and light
            let n = n_total + n_mv;
            let args = storage_init_usage(device, "light vis sizes", &vis_sizes(n), wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::UNIFORM);
            let list = storage_zeroed(device, "light vis list", 4 * n as u64 * (3 + N_SLOTS as u64));
            let src = std::sync::Arc::new(move || format!("{}\n{}", p.text(), src("light_vis.wgsl")));
            let part = |at: u64| wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &args, offset: at, size: wgpu::BufferSize::new(256) });
            let ls = layout(device, "light vis scan", &[storage_entry(0, false), storage_entry(1, false)]);
            let lm = layout(device, "light vis", &[storage_entry(1, false), uniform_entry(2)]);
            let scan_bg = bind_group(device, "light vis scan", &ls, &[args.as_entire_binding(), list.as_entire_binding()]);
            let main_bg = [0, 256].map(|at| bind_group_skip(device, "light vis", &lm, &[list.as_entire_binding(), list.as_entire_binding(), part(at)], &[0]));
            let s = src.clone();
            let scan = (compute_pipeline_entry(device, "light vis scan", move || s(), "scan", &[&g0_layout, &ls]), scan_bg);
            let march = (compute_pipeline_entry(device, "light vis", move || src(), "main", &[&g0_layout, &lm]), main_bg);
            VisPasses { args, scan, march }
        });
        let p = prelude.clone();
        let irr_pipe = compute_pipeline(device, "irradiance", move || format!("{}\n{}", p.text(), src("irradiance.wgsl")), &[&g0_layout, &irr_layout]);
        let p = prelude.clone();
        let near_pipe = compute_pipeline(
            device,
            "near field",
            move || format!("{}\n{}\n{}", p.text().replace(crate::movers::MOVER_STUB, &src("mover_lookup.wgsl")), src("hit.wgsl"), &format!("{}\n{}", src("hit_put.wgsl"), src("near_field.wgsl"))),
            &[&g0_layout, &near_layout],
        );
        let p = prelude.clone();
        let near_irr_pipe = compute_pipeline(device, "near irradiance", move || format!("{}\n{}", p.text(), src("near_irr.wgsl")), &[&g0_layout, &irr_layout]);
        movers.build_passes(device, &prelude, &g0_layout, &irr, &hit);
        let diag = (0..3).map(|a| (init.bounds.1[a] - init.bounds.0[a]).powi(2)).sum::<f32>().sqrt();
        let bias = match init.voxel {
            Some(h) => (0.5 * h).max(0.005),
            None => 0.005,
        };

        Self {
            prelude,
            cascades,
            runs,
            chunks: Vec::new(),
            wave_ub,
            wave_bg,
            disp_ub,
            disp_stride,
            disp_max,
            claim0: claim0 as u32,
            scr0,
            wake_lay,
            wake_args,
            wake_args_pipe,
            wake_args_bg,
            wake_args_u,
            wake_order_pipe,
            wake_order_bg,
            wake_order_u,
            irr_bg_wake,
            irr_u_wake,
            irr_bg_wake_near,
            irr_u_wake_near,
            par,
            frame,
            g0_layout,
            g0,
            g0_casc,
            g0_irr,
            casc_pipe,
            hit,
            hit_bg,
            hit_bg_near,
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
            near_irr_pipe,
            near_bg,
            near_u,
            work,
            need,
            need_len,
            need_rb,
            need_bits,
            need_bits_u,
            need_bits_bg,
            need_bits_pipe,
            reset_pipe,
            reset_bg,
            reset_list,
            now: 0.0,
            reset_u,
            reset_pending: vec![],
            cells_pending: vec![],
            #[cfg(not(target_arch = "wasm32"))]
            bake_light: init.bake_light.lock().unwrap().take(),
            irr,
            n_reset: 0,
            reset_ran: std::sync::atomic::AtomicBool::new(false),
            age: storage_zeroed(device, "probe age", (n_total as u64 * 4).max(16)),
            age_last: vec![0; n_total as usize],
            age_frame: 1,
            job: Runner::new(Init { n_total, emitters: init.lights.still(), pools, entries }),
            job_frames: 0,
            lists: 1,
            start: false,
            batch: Batch::default(),
            at: 0,
            ready: None,
            stage_buf: None,
            staged: 0,
            next: None,
            slice: Default::default(),
            sliced: 0.0,
            ring_updates: vec![],
            marks: None,
            trails: Trails::default(),
            turns: Turns::default(),
            newest: 0,
            bases,
            plan: Plan::Full { near_all: 0 },
            cpu_ms: vec![],
            lod_u: [[0.0; 4]; 2],
            lod_stats: Vec::new(),
            n_total,
            grid: (init.dims[0], init.grid_min, init.s0),
            static_lights,
            emitters: init.lights.len() > 0,
            bias,
            t_max: (diag * 1.5).max(30.0),
            boxes: rings.boxes,
            rings: crate::rings::RingJob::new(rings, init.cpu_sdf.lock().unwrap().take().expect("solver built once per init"), init.info.iter().map(|c| c.r as u64 * c.r as u64).collect()),
            lx,
            entries_u,
            pn_buf: pos,
            mats: init.mesh_mats.clone(),
            lights: init.lights.clone(),
            mats_at,
            near_base,
        }
    }

    /// A frame's first step for the probes: looks whether the running job is done (on the web, runs it for a slice;
    /// `sync`: waits), sends the rings after the camera, and if this frame's `prepare` can start the next job, takes as
    /// many updates of theirs as its lists' new probes can trace (`sync`: all, until they are there). `work`: the frame's probe work in texels; an
    /// update's new probes take at most half, those of a list NEW_SHARE of it.
    pub fn follow_rings(&mut self, cam: [f32; 3], view: Option<crate::rings::View>, work: u32, sync: bool) {
        self.cpu_ms.clear();
        // the resets encode ran are done; ones it did not run (pipelines not ready) stay listed
        if self.reset_ran.swap(false, std::sync::atomic::Ordering::Relaxed) {
            self.reset_pending.clear();
            self.cells_pending.clear();
        }
        self.n_reset = (self.reset_pending.len() + self.cells_pending.len()) as u32;
        self.job_frames += 1;
        let t0 = bevy::platform::time::Instant::now();
        let polled = if sync { self.job.finish().map_or(Polled::Nothing, |b| Polled::Done(b, None)) } else { self.job.poll(self.slice.ms) };
        #[cfg(target_arch = "wasm32")]
        if let Polled::Lost = polled {
            crate::web::scene_lost();
        }
        if let Polled::Done(batch, took) = polled {
            // (or the frames its writes take to upload: the next job runs meanwhile)
            self.lists = batch.next_lists(self.job_frames.max(batch.writes.data.len().div_ceil(self.slice.upload())), took);
            self.cpu_ms.extend([("job time", batch.ms), ("job frames", self.job_frames as f64), ("job n lists", batch.lists.len() as f64), ("batch KB", batch.writes.data.len() as f64 / 1024.0), ("batch copies", batch.writes.copies.len() as f64)]);
            self.cpu_ms.extend(["job rings", "job active", "job marks", "job moved", "job lists"].into_iter().zip(batch.parts));
            self.finished(batch);
        }
        self.sliced = t0.elapsed().as_secs_f64() * 1e3;
        self.cpu_ms.push(("job slice", self.sliced));
        let spent = self.at >= self.batch.lists.len();
        self.start = self.job.idle() && self.next.is_none() && if sync { spent && self.ready.is_none() } else { spent || self.ready.is_none() };
        let (cam, texels) = (Vec3::from_array(cam), work as u64 / 2);
        let t0 = bevy::platform::time::Instant::now();
        if sync {
            if self.start {
                self.ring_updates.extend(self.rings.settle(cam, view, texels));
            }
        } else {
            self.rings.follow(cam, view, texels);
            self.rings.poll(self.slice.rings(self.sliced, self.rings.first()));
            if self.start {
                let most = (2 * self.lists.max(1) * NEW_SHARE.0 as usize / NEW_SHARE.1 as usize).max(1);
                self.ring_updates.extend(self.rings.take(most));
            }
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        self.sliced += ms;
        self.cpu_ms.push(("ring slice", ms));
    }

    /// Starts the next job, whose lists are for `lists` frames, after `left` more.
    fn start_job(&mut self, lp: &LodParams, left: u32, lists: usize) {
        if let Some(u) = self.ring_updates.last() {
            self.boxes.reach = u.reach;
        }
        let edges = ring_edges(&self.boxes, Vec3::from_array(lp.cam));
        let nls = self.boxes.nls;
        let order = Order {
            rings: std::mem::take(&mut self.ring_updates),
            inner: (0..self.cascades.len()).map(|e| inner_box(&edges, self.lx.c[e][0], e, nls)).collect(),
            edges,
            marks: self.marks.take_if(|_| lists > 0),
            moved: if lists > 0 { self.trails.take() } else { vec![] },
            cam: lp.cam,
            r: lp.r.max(0.25),
            marked: lp.marks,
            // (the movers' probes were given their texels first)
            budget: (lp.work as u64).saturating_sub(self.movers.due),
            stamp: self.turns.hand(left, lists),
            lists,
            track: lp.track_age,
            asked: bevy::platform::time::Instant::now(),
        };
        self.job_frames = 0;
        self.job.start(order);
    }

    /// A job's result: its batch is applied after those before it.
    fn finished(&mut self, batch: Batch) {
        if self.ready.is_none() {
            (self.ready, self.staged) = (Some(batch), 0);
        } else {
            self.next = Some(batch);
        }
    }

    /// Uploads this frame's part (`Slice::upload`; `all`: the rest) of the finished batch's writes to a buffer of their own, from which
    /// `apply` copies them into place. Returns whether all are there.
    fn stage(&mut self, device: &wgpu::Device, uploads: &mut crate::gpu_util::Uploads, all: bool) -> bool {
        let Some(b) = &self.ready else { return false };
        let data = &b.writes.data;
        if self.staged < data.len() {
            if self.staged == 0 && self.stage_buf.as_ref().is_none_or(|s| s.size() < data.len() as u64) {
                self.stage_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("batch writes"),
                    size: data.len().next_power_of_two() as u64,
                    usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
            }
            let end = if all { data.len() } else { data.len().min(self.staged.saturating_add(self.slice.upload())) };
            uploads.write_buffer(self.stage_buf.as_ref().unwrap(), self.staged as u64, &data[self.staged..end]);
            self.staged = end;
        }
        self.staged >= data.len()
    }

    /// A finished batch, its writes staged: its ring updates go into place, and its lists are next.
    fn apply(&mut self, uploads: &mut crate::gpu_util::Uploads, b: Batch) {
        for (dst, at, r) in &b.writes.copies {
            let buf = match *dst {
                Dst::Pn => &self.pn_buf,
                Dst::Pos(l) => &self.cascades[l].pos,
                Dst::Links => &self.par,
                Dst::Irr => &self.irr,
            };
            uploads.copy(self.stage_buf.as_ref().unwrap(), r.start as u64, buf, *at, r.len() as u64);
        }
        for &(e, m, t, (lo, hi)) in &b.writes.windows {
            self.lx.d[e] = [m.x, m.y, m.z, 0.0];
            self.lx.o[e] = [t.x, t.y, t.z, 0];
            self.lx.lo[e] = [lo.x, lo.y, lo.z, 0];
            self.lx.hi[e] = [hi.x, hi.y, hi.z, 0];
        }
        (self.lx.ring_lo, self.lx.ring_hi) = b.edges;
        uploads.write_buffer(&self.entries_u, 0, bytemuck::bytes_of(&self.lx));
        if !b.writes.resets.is_empty() || !b.writes.cells.is_empty() {
            self.reset_pending.extend_from_slice(&b.writes.resets);
            // a slot listed twice (resets not yet run) is reset once, in full if either listing is: the list never
            // outgrows the probes
            if self.reset_pending.len() > self.n_total as usize {
                self.reset_pending.sort_unstable_by_key(|&[v, _]| (v & RESET_PROBE, v));
                self.reset_pending.dedup_by_key(|v| v[0] & RESET_PROBE);
            }
            self.cells_pending.extend_from_slice(&b.writes.cells);
            last_values(&mut self.cells_pending);
            let list = [&self.reset_pending[..], &self.cells_pending].concat();
            self.n_reset = list.len() as u32;
            uploads.write_buffer(&self.reset_list, 0, bytemuck::cast_slice(&list));
            uploads.write_buffer(&self.reset_u, 0, bytemuck::bytes_of(&(self.reset_pending.len() as u32)));
            uploads.write_buffer(&self.reset_u, 8, bytemuck::cast_slice(&[self.now.to_bits(), self.cells_pending.len() as u32]));
        }
        (self.batch, self.at) = (b, 0);
    }

    /// Decide this frame's update: a full update where `Turns::is_full` says so; otherwise the next work list of the newest batch (probe_job.rs) or, while none
    /// is ready, the last one's lists again (light goes on settling, and follows what moves near them). `sync`: the
    /// frame waits for a batch made of what it sees (scripted runs: the same frames on any machine). A full update ends with the near
    /// field of every coarse probe: a coarse probe's irradiance covers [0, start) only through it (near_field.wgsl),
    /// and lookups read coarse levels with LOD off too (the irradiance fallback). Uploads the work list and per-pass
    /// uniforms.
    pub fn prepare(&mut self, device: &wgpu::Device, uploads: &mut crate::gpu_util::Uploads, bounce: bool, light_on: bool, lp: &LodParams, sync: bool) {
        self.now = lp.now;
        if let Some(v) = &self.vis {
            uploads.write_buffer(&v.args, 0, bytemuck::cast_slice(&vis_sizes(self.n_total + self.movers.probes())));
        }
        let nl = self.cascades.len();
        let want = lp.on && nl > 1;
        let key = (bounce, light_on);
        let near_base = self.near_base;
        let full = |s: &Self| s.runs.iter().map(|&e| [s.cascades[e].info.n; 3]).collect::<Vec<_>>();
        let is_full = self.turns.is_full(want, key);
        let mut t = bevy::platform::time::Instant::now();
        let mut lap = || (std::mem::replace(&mut t, bevy::platform::time::Instant::now())).elapsed().as_secs_f64() * 1e3;
        if let Some(st) = self.need_rb.take() {
            let words = crate::lod::mark_words(self.n_total) as usize;
            if std::env::var_os("LOD_DEBUG").is_some() {
                let rec = |m: u32| st[..self.n_total.div_ceil(16) as usize].iter().map(|w| (w & m).count_ones()).sum::<u32>();
                eprintln!("NEED max {} recent direct {} bounce {}", st[words - 1], rec(0x5555_5555), rec(0xaaaa_aaaa));
                let n = self.wake_lay.waited()[1] as usize;
                eprintln!("WAIT found {} by run and key {:?}", st[words + n], st[words..words + n].chunks(crate::lod::KEYS).take(self.runs.len()).collect::<Vec<_>>());
            }
            self.newest = self.newest.max(st[words - 1]);
            self.movers.apply_marks(&st[words + self.wake_lay.waited()[1] as usize + 1..], self.newest);
            self.marks = Some(merge_marks(self.marks.take(), st, self.n_total));
        }
        self.trails.add(&self.fields.moved);
        self.cpu_ms.push(("marks", lap()));
        if sync && self.start {
            self.start_job(lp, 0, !is_full as usize);
            let batch = self.job.finish().unwrap();
            self.finished(batch);
        }
        if self.stage(device, uploads, sync) && self.at >= self.batch.lists.len() {
            if let Some(b) = self.ready.take() {
                self.cpu_ms.extend(b.asked.map(|t| ("batch age", t.elapsed().as_secs_f64() * 1e3)));
                self.apply(uploads, b);
                (self.ready, self.staged) = (self.next.take(), 0);
                self.turns.applied(self.batch.lists.len());
            }
        }
        if !want {
            self.at = self.batch.lists.len();
            self.turns.skip();
        }
        let is_full = self.turns.is_full(want, key);
        if is_full {
            // (it traces everything with the objects where they are now)
            self.trails.take();
        }
        if !sync && self.start {
            // for the frames after those the lists still to run take, about as many as the last job took: its successor is
            // then done when they have run
            let left = lists_left(self.batch.lists.len(), self.at, self.ready.as_ref().map(|b| b.lists.len()), is_full);
            self.start_job(lp, left, if want { self.lists } else { 0 });
        }
        self.cpu_ms.push(("batch", lap()));
        if is_full {
            let near_all = self.n_total - near_base;
            // with LOD off every frame is full: the list and its uniforms stay from the last one
            let listed = matches!(self.plan, Plan::Full { near_all: n } if n == near_all);
            if near_all > 0 && !listed {
                let list: Vec<u32> = (near_base..self.n_total).map(|g| g << 1).collect();
                uploads.write_buffer(&self.work, 0, bytemuck::cast_slice(&list));
                uploads.write_buffer(&self.near_u, 0, bytemuck::cast_slice(&[0u32, near_all, near_base, 0]));
                let iu = IrrUniform { list: [0, near_all, 1, 0], near: [near_base, 0, 0, 0] };
                uploads.write_buffer(&self.irr_u_near, 0, bytemuck::bytes_of(&iu));
            }
            self.write_waves(uploads, None);
            uploads.write_buffer(&self.irr_u, 0, bytemuck::bytes_of(&IrrUniform::zeroed()));
            self.plan = Plan::Full { near_all };
            self.turns.full_key = want.then_some(key);
            self.lod_u = [[0.0; 4]; 2];
            self.lod_stats = full(self);
            if lp.track_age {
                self.age_last.fill(self.age_frame);
            }
            return;
        }
        self.turns.stamp += 1;
        // (none before the first batch: the full update traced everything)
        let n = self.batch.lists.len();
        let (cam, r) = if n > 0 { (self.batch.cam, self.batch.r) } else { (lp.cam, lp.r.max(0.25)) };
        let again = self.at >= n;
        let run = self.at.checked_rem(n);
        let mut w = match run {
            Some(k) => std::mem::take(&mut self.batch.lists[k]),
            None => crate::lod::LodWork::none(self.runs.len()),
        };
        if again {
            // (its new cells hold their light by now)
            w.list.iter_mut().for_each(|e| *e &= !1);
        }
        self.at += 1;
        self.cpu_ms.push(("list again", again as u32 as f64));
        uploads.write_buffer(&self.work, 0, bytemuck::cast_slice(&w.list));
        self.write_waves(uploads, Some((&w, lp.marks)));
        let iu = IrrUniform { list: [w.irr.0, w.irr.1, 1, 0], near: [near_base, 0, 0, 0] };
        uploads.write_buffer(&self.irr_u, 0, bytemuck::bytes_of(&iu));
        let iu = IrrUniform { list: [w.near.0, w.near_irr, 1, 0], near: [near_base, 0, 0, 0] };
        uploads.write_buffer(&self.irr_u_near, 0, bytemuck::bytes_of(&iu));
        uploads.write_buffer(&self.near_u, 0, bytemuck::cast_slice(&[w.near.0, w.near.1, near_base, 0]));
        // w: the stamp shaders write into `need` this frame (0 = don't mark)
        let stamp = if lp.marks { self.turns.stamp as f32 } else { 0.0 };
        self.lod_u = [[cam[0], cam[1], cam[2], r], [1.0, 0.25, lp.hit_c0 as u32 as f32, stamp]];
        // the wake slot this frame runs (cascade.wgsl: stamp % WAKE_SLOTS), its lists and counters for the passes
        // that read them
        let wake = lp.marks.then(|| self.turns.stamp % WAKE_SLOTS);
        if let Some(slot) = wake {
            let wl = self.wake_lay;
            let lists = wl.list(slot);
            let iu = IrrUniform { list: [lists + wl.slices, wl.n_total, 1, 0], near: [near_base, wl.counter(slot, 1) + 1, 0, 0] };
            uploads.write_buffer(&self.irr_u_wake, 0, bytemuck::bytes_of(&iu));
            let near_at = lists + wl.slices + wl.n_total;
            let iu = IrrUniform { list: [near_at, wl.n_total, 1, 0], near: [near_base, wl.counter(slot, 2) + 1, 0, 0] };
            uploads.write_buffer(&self.irr_u_wake_near, 0, bytemuck::bytes_of(&iu));
            uploads.write_buffer(&self.wake_args_u, 0, bytemuck::cast_slice(&[wl.counter(slot, 1), wl.counter((slot + 1) % WAKE_SLOTS, 0), 0, 0]));
            let to = (slot + crate::lod::LATENCY) % WAKE_SLOTS;
            let mut o = OrderUniform {
                h: [wl.counter(slot, 0), lists, wl.counter(to, 0), wl.list(to)],
                f: [wl.frame(), wl.runs(), 4 * self.n_total, self.turns.stamp],
                n: [wl.nl, crate::lod::LATENCY, crate::lod::KEYS as u32, wl.slices],
                run: [[0; 4]; MAXLV],
            };
            for (i, &e) in self.runs.iter().enumerate() {
                let c = &self.cascades[e].info;
                let all = c.n * crate::lod::units_per_probe(c.r);
                let (first, nls) = (self.lx.c[e][3] as u32, self.boxes.nls);
                // (cascade.wgsl run_list)
                let list = first + if e % nls + 1 == nls { (e / nls) as u32 * all } else { 0 };
                o.run[i] = [w.wake.get(i).map_or(0, |&w| w.min(all)), list, first, 0];
            }
            uploads.write_buffer(&self.wake_order_u, 0, bytemuck::bytes_of(&o));
        }
        self.need_rb.want = lp.marks;
        uploads.write_buffer(&self.need_bits_u, 4, bytemuck::cast_slice(&[self.newest.saturating_sub(crate::lod::HOLD), self.newest]));
        self.lod_stats = self.runs.iter().enumerate().map(|(i, &e)| [self.cascades[e].info.n, self.batch.n_act.get(i).copied().unwrap_or(0), w.seg[i].1]).collect();
        if std::env::var_os("LOD_DEBUG").is_some() {
            eprintln!("LOD texels {} work {} of {} wake {:?} cam {:?} R {r} stats {:?} sub {:?} sweep {} irr {:?} near {:?}", w.texels, w.work, lp.work, w.wake, cam, self.lod_stats, w.sub.iter().map(|s| s.1).collect::<Vec<_>>(), w.dirs.iter().map(|d| d.1 * d.2).sum::<u32>(), w.irr, w.near);
        }
        if lp.track_age {
            for (i, (&(o, n), &(od, nd, _))) in w.seg.iter().zip(&w.dirs).enumerate() {
                let i = self.runs[i];
                for (o, n, per) in [(o, n, crate::lod::units_per_probe(self.cascades[i].info.r)), (od, nd, crate::lod::DIRS)] {
                    for &e in &w.list[o as usize..(o + n) as usize] {
                        self.age_last[(self.bases[i] + (e >> 2) / per) as usize] = self.age_frame;
                    }
                }
            }
        }
        self.plan = Plan::Lod { irr: w.irr, near: w.near, near_irr: w.near_irr, wake };
        if let Some(k) = run {
            self.batch.lists[k] = w;
        }
        self.cpu_ms.push(("list", lap()));
    }

    /// The frame's segments and dispatches: the runs, parents first, each segment over whole workgroups, as many
    /// invocations as its texels (`work`: the LOD work list, and whether the wake lists run; None: every probe). A wake list's length is known on the GPU
    /// alone: the workgroups past it end at once.
    fn write_waves(&mut self, uploads: &mut crate::gpu_util::Uploads, work: Option<(&crate::lod::LodWork, bool)>) {
        let sub_t = crate::lod::SUB_TEXELS;
        let mut u = WaveUniform::zeroed();
        u.n = [0, self.wake_lay.at, self.wake_lay.stride, WAKE_HDR];
        u.m = [self.claim0, self.wake_lay.frame(), self.wake_lay.list(0), self.wake_lay.runs()];
        let mut groups = 0u32;
        // each run's first workgroup, and the end
        let mut at = vec![0u32];
        for (i, &e) in self.runs.iter().enumerate().rev() {
            let c = &self.cascades[e];
            let ut = crate::lod::unit_texels(c.info.r);
            let parts = match work {
                Some((w, wakes)) => {
                    let (seg, sub, dirs) = (&w.seg, &w.sub, w.dirs[i]);
                    let wake = if wakes { &w.wake[..] } else { &[] };
                    let grant = wake.get(i).map_or(0, |&w| w.min(c.info.n * crate::lod::units_per_probe(c.info.r)));
                    [(seg[i].1 * ut, [seg[i].0, seg[i].1, 1, 0]), (sub[i].1 * sub_t, [sub[i].0, sub[i].1, 1, sub_t]), (dirs.1 * dirs.2, [dirs.0, dirs.1, 1, dirs.2]), (grant * ut, [0, grant, 2, 0])]
                }
                None => [(c.info.n * c.info.r * c.info.r, [0; 4]), (0, [0; 4]), (0, [0; 4]), (0, [0; 4])],
            };
            for (texels, list) in parts {
                if texels > 0 {
                    u.seg[u.n[0] as usize / 4][u.n[0] as usize % 4] = CascUniform { wg0: groups, list, ..c.u };
                    u.n[0] += 1;
                    groups += texels.div_ceil(64);
                }
            }
            at.push(groups);
        }
        self.chunks.clear();
        let mut recs: Vec<u8> = Vec::new();
        for g in (0..groups).step_by(CHUNK_GROUPS as usize) {
            let end = (g + CHUNK_GROUPS).min(groups);
            let mut runs = vec![(g, end - g)];
            runs.extend(at.windows(2).map(|w| (w[0].max(g), w[1].min(end))).filter(|r| r.0 < r.1).map(|(a, b)| (a, b - a)));
            for &(a, n) in &runs {
                let (hits, [seams, ends]) = (self.scr0 + CHUNK_GROUPS * 64 * SCR_WORDS, seam_lists(self.scr0));
                recs.extend_from_slice(bytemuck::cast_slice(&[a, n, self.scr0 + (a - g) * 64 * SCR_WORDS, hits, seams, ends, SEAM_ROOM, 0]));
                recs.resize(recs.len().next_multiple_of(self.disp_stride as usize), 0);
            }
            self.chunks.push(runs);
        }
        assert!(recs.len() <= self.disp_max * self.disp_stride as usize, "cascade dispatches beyond {}", self.disp_max);
        if groups > 0 {
            uploads.write_buffer(&self.wave_ub, 0, bytemuck::bytes_of(&u));
            uploads.write_buffer(&self.disp_ub, 0, &recs);
        }
    }

    /// Probe-age overlay: upload each probe's frames since its last update and its LOD state (call once per frame
    /// after `prepare`, also while the cascades are frozen).
    pub fn upload_age(&mut self, uploads: &mut crate::gpu_util::Uploads) {
        const ACTIVE: u32 = 1 << 10;
        let now = self.age_frame;
        let mut st: Vec<u32> = self.age_last.iter().map(|&l| (now - l).min(1023)).collect();
        match self.plan {
            Plan::Full { .. } => st.iter_mut().for_each(|s| *s |= ACTIVE),
            Plan::Lod { .. } => {
                for (&e, act) in self.runs.iter().zip(&self.batch.active) {
                    let b = self.bases[e];
                    for &k in act {
                        st[(b + k) as usize] |= ACTIVE;
                    }
                }
            }
        }
        uploads.write_buffer(&self.age, 0, bytemuck::cast_slice(&st));
        self.age_frame += 1;
    }

    /// Gives material `id` another albedo and emission (None: its own again).
    pub fn paint(&self, uploads: &mut crate::gpu_util::Uploads, id: usize, new: Option<([f32; 3], [f32; 3])>) {
        let Some(&(mut m)) = self.mats.get(id) else { return };
        if let Some((albedo, emission)) = new {
            m[..3].copy_from_slice(&albedo);
            m[4..7].copy_from_slice(&emission);
        }
        uploads.write_buffer(&self.pn_buf, (self.mats_at + 3 * id as u64) * 16, bytemuck::cast_slice(&m));
    }

    /// Brings the lights' table to time t.
    pub fn place_lights(&mut self, uploads: &mut crate::gpu_util::Uploads, t: &crate::scenes::SceneTime) {
        let at = self.mats_at + 3 * self.mats.len() as u64;
        for (i, r) in self.lights.update(t) {
            uploads.write_buffer(&self.pn_buf, (at + 4 * i as u64) * 16, bytemuck::cast_slice(&r));
        }
    }

    /// Frame number for the light visibility cache (common.wgsl Frame: sun_col.w = this frame), and the split of the lights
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
        u.sun_col[3] = self.vis_frame as f32;
        // a mover moved, turned on or off (the fields' list, posed earlier this frame), or the time changed where
        // scene_dynamic reads it
        let t_moved = self.vis_dyn_time && u.time != self.vis_time;
        self.vis_time = u.time;
        if t_moved || !self.fields.moved.is_empty() || self.fields.body_moved || self.vis_untracked {
            self.vis_geo = f;
        }
        u.static_lights[1] = self.vis_geo;
        u.static_lights[2] = (self.vis_dyn_time || self.vis_untracked) as u32;
    }

    /// Whether a frame has been prepared (its uniforms written: `vis_stamps`).
    pub fn prepared(&self) -> bool {
        self.vis_frame > 0
    }

    /// Call after the frame's command buffers were submitted (maps the contribution-mark readback).
    pub fn after_submit(&mut self) {
        self.need_rb.after_submit();
    }

    /// `--bake-light`, `--check-light`: call after each frame. Writes or checks the light once its frames have run, and ends the app.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn bake_light(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let (Some(bake), irr) = (&mut self.bake_light, &self.irr) else { return };
        bake.frames -= 1;
        if bake.frames > 0 {
            return;
        }
        let buf = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: irr.size(), usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(irr, 0, &buf, 0, irr.size());
        queue.submit([enc.finish()]);
        buf.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        // (the world's probes come first in the buffer)
        let probes = ..self.n_total as u64 * size_of::<crate::light::ProbeData>() as u64;
        let ok = bake.done(bytemuck::cast_slice(&buf.slice(probes).get_mapped_range().unwrap()), |l| self.bases[l] as usize);
        std::process::exit(!ok as i32);
    }

    /// Encode one solver update: cascades top-down, then probe integration (and, with LOD, the near field of the
    /// coarse probes).
    pub fn encode(&self, enc: &mut wgpu::CommandEncoder, timer: &mut GpuTimer) {
        let get4 = |[a, b, c, d]: &[Pipe<wgpu::ComputePipeline>; 4]| Some([a.get()?, b.get()?, c.get()?, d.get()?]);
        let (Some(words), Some(casc), Some(shade), Some(irr_pipe), Some(near_pipe), Some(near_irr_pipe), Some(reset_pipe), Some(wake_args_pipe), Some(wake_count), Some(wake_place)) =
            (self.hit.words.pipe(), get4(&self.casc_pipe), self.hit.pipe.get(), self.irr_pipe.get(), self.near_pipe.get(), self.near_irr_pipe.get(), self.reset_pipe.get(), self.wake_args_pipe.get(), self.wake_order_pipe[0].get(), self.wake_order_pipe[1].get())
        else {
            return;
        };
        let lod = match &self.plan {
            Plan::Lod { irr, .. } => Some(irr.1),
            Plan::Full { .. } => None,
        };
        // this frame's wake slot
        let wake = match self.plan {
            Plan::Lod { wake, .. } => wake,
            _ => None,
        };
        if self.n_reset > 0 {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("ring reset"), timestamp_writes: None });
            pass.set_pipeline(&reset_pipe);
            pass.set_bind_group(0, &self.reset_bg, &[]);
            dispatch_1d(&mut pass, self.n_reset);
            self.reset_ran.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        // last frame's marks (view and cascades), read back; this frame's wake counters follow them (below)
        let rb = lod.and_then(|_| Some((self.need_rb.free()?, self.need_bits_pipe.get()?))).map(|(slot, pipe)| {
            serial_barrier(enc);
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("need bits"), timestamp_writes: timer.writes("need bits") });
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, &self.need_bits_bg, &[]);
                dispatch_1d(&mut pass, self.n_total.div_ceil(32));
            }
            self.need_rb.copy(enc, slot, &self.need_bits);
            let n = 4 * MV_MARK_WORDS as u64;
            self.need_rb.copy_extra(enc, slot, &self.need, 4 * self.need_len as u64 - n, 4 * self.wake_lay.waited()[1] as u64 + 4, n);
            slot
        });
        let irr_count = match lod {
            Some(n) => n,
            None => self.n_total,
        };
        if let Some((v, scan, march)) = self.vis.as_ref().and_then(|v| Some((v, v.scan.0.get()?, v.march.0.get()?))) {
            serial_barrier(enc);
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("light vis"), timestamp_writes: timer.writes("light vis") });
            // which of the world and mover probes have work, then their marches, then those probes (light_vis.wgsl:
            // shadow factors)
            pass.set_pipeline(&scan);
            pass.set_bind_group(0, &self.g0, &[]);
            pass.set_bind_group(1, &v.scan.1, &[]);
            dispatch_1d(&mut pass, self.n_total + self.movers.probes());
            pass.set_pipeline(&march);
            for (bg, at) in v.march.1.iter().zip([0, 256]) {
                pass.set_bind_group(1, bg, &[]);
                pass.dispatch_workgroups_indirect(&v.args, at);
            }
        }
        // which of the slices that wait in the slot run now
        if wake.is_some() {
            serial_barrier(enc);
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("wake order"), timestamp_writes: timer.writes("wake order") });
            pass.set_bind_group(0, &self.wake_order_bg, &[]);
            for pipe in [&wake_count, &wake_place] {
                pass.set_pipeline(pipe);
                pass.dispatch_workgroups_indirect(&self.wake_args, 24);
            }
        }
        // the cascades: each chunk's trace, its listed seams' marches and their results, the shading of its hits, then its merge, wave by wave (top-down: each reads
        // its parent entries' texels, merged by earlier runs)
        let casc_b = self.casc_pipe_b.as_ref().filter(|_| self.vis_frame % 2 == 1).and_then(get4);
        let b = if casc_b.is_some() { " B" } else { "" };
        let casc = casc_b.unwrap_or(casc);
        let mut d = 0;
        for runs in &self.chunks {
            for (pipe, name, range) in [(Some(&casc[0]), "trace", 0..1), (Some(&casc[1]), "march", 0..1), (Some(&casc[2]), "resolve", 0..1), (None, "shade", 0..1), (Some(&casc[3]), "merge", 1..runs.len())] {
                let label = format!("cascade {name}{b}");
                let Some(pipe) = pipe else {
                    self.hit.shade(enc, timer, &label, &shade, &self.g0_casc, &self.hit_bg);
                    continue;
                };
                serial_barrier(enc);
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(&label), timestamp_writes: timer.writes(&label) });
                match name {
                    "trace" => self.hit.start(&mut pass, &words),
                    "march" => self.hit.moves.run(&mut pass, &words, TO_MARCH),
                    _ => {}
                }
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, &self.g0_casc, &[]);
                for j in range {
                    pass.set_bind_group(1, &self.wave_bg, &[((d + j) as u64 * self.disp_stride) as u32]);
                    match name {
                        "march" => pass.dispatch_workgroups_indirect(&self.hit.args, SEAMS),
                        "resolve" => pass.dispatch_workgroups_indirect(&self.hit.args, ENDS),
                        _ => dispatch_1d(&mut pass, runs[j].1 * 64),
                    }
                }
            }
            d += runs.len();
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
        let (near, near_irr) = match self.plan {
            Plan::Lod { near, near_irr, .. } => (near.1, near_irr),
            Plan::Full { near_all } => (near_all, near_all),
        };
        for (rays, at) in self.hit.chunks(near * 64, near as u64 * 64) {
            serial_barrier(enc);
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("near field"),
                timestamp_writes: timer.writes("near field"),
            });
            self.hit.start(&mut pass, &words);
            pass.set_pipeline(&near_pipe);
            pass.set_bind_group(0, &self.g0, &[]);
            pass.set_bind_group(1, &self.near_bg, &[at]);
            dispatch_1d(&mut pass, rays);
            drop(pass);
            self.hit.shade(enc, timer, "near field hits", &shade, &self.g0, &self.hit_bg_near);
        }
        // the wake lists' probes, sized now that the cascades queued them
        if wake.is_some() {
            serial_barrier(enc);
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("wake sizes"), timestamp_writes: timer.writes("wake sizes") });
            pass.set_pipeline(&wake_args_pipe);
            pass.set_bind_group(0, &self.wake_args_bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        if near_irr > 0 || wake.is_some() {
            serial_barrier(enc);
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("near irradiance"),
                timestamp_writes: timer.writes("near irradiance"),
            });
            pass.set_pipeline(&near_irr_pipe);
            pass.set_bind_group(0, &self.g0_irr, &[]);
            if near_irr > 0 {
                pass.set_bind_group(1, &self.irr_bg_near, &[]);
                dispatch_1d(&mut pass, near_irr * 64);
            }
            if wake.is_some() {
                pass.set_bind_group(1, &self.irr_bg_wake_near, &[]);
                pass.dispatch_workgroups_indirect(&self.wake_args, 12);
            }
        }
        // the wake lists' level-0 probes; then the slot's counters start over for its next turn
        if let Some(slot) = wake {
            if let Some(rb) = rb {
                self.need_rb.copy_extra(enc, rb, &self.work, 4 * self.wake_lay.counter(slot, 0) as u64, 0, 4 * self.wake_lay.nl as u64);
            }
            serial_barrier(enc);
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("wake irradiance"), timestamp_writes: timer.writes("wake irradiance") });
            pass.set_pipeline(&irr_pipe);
            pass.set_bind_group(0, &self.g0_irr, &[]);
            pass.set_bind_group(1, &self.irr_bg_wake, &[]);
            pass.dispatch_workgroups_indirect(&self.wake_args, 0);
            drop(pass);
            let wl = &self.wake_lay;
            let [at, n] = wl.waited().map(|w| 4 * w as u64);
            if let Some(rb) = rb {
                self.need_rb.copy_extra(enc, rb, &self.work, at, 0, n);
                self.need_rb.copy_extra(enc, rb, &self.work, 4 * wl.found() as u64, n, 4);
            }
            enc.clear_buffer(&self.work, 4 * wl.counter(slot, 0) as u64, Some(4 * WAKE_HDR as u64));
            enc.clear_buffer(&self.work, 4 * wl.frame() as u64, Some(4 * (wl.found() + 1 - wl.frame()) as u64));
        }
        self.movers.encode(enc, timer, &self.g0, &self.g0_irr, &self.hit);
    }
}

/// Per ring stack: the selection box faces (open faces ±1e9), w = the crossfade band.
fn ring_edges(rings: &crate::rings::Boxes, cam: bevy::math::Vec3) -> ([[f32; 4]; MAXST], [[f32; 4]; MAXST]) {
    let (mut lo, mut hi) = ([[0.0; 4]; MAXST], [[0.0; 4]; MAXST]);
    for j in 0..rings.stacks {
        let (l, h, band) = rings.sel_box(j, cam);
        lo[j] = [l.x, l.y, l.z, band];
        hi[j] = [h.x, h.y, h.z, band];
    }
    (lo, hi)
}

/// Entry e of a stack j > 0 (spacing s): the box deep inside stack j-1's selection box (past its band and two of its
/// cells), whose probes no lookup reads; they update only as linker parents. None for a stack's top level: wherever a
/// finer level has no probe, the fallback reads the coarser stacks' tops (lookup.wgsl `coarser`).
fn inner_box((lo, hi): &crate::probe_job::Edges, s: f32, e: usize, nls: usize) -> Option<([f32; 3], [f32; 3])> {
    let j = e / nls;
    if j == 0 || e % nls == nls - 1 {
        return None;
    }
    let (lo, hi) = (lo[j - 1], hi[j - 1]);
    let m = lo[3] + 2.0 * s;
    Some(([lo[0] + m, lo[1] + m, lo[2] + m], [hi[0] - m, hi[1] - m, hi[2] - m]))
}

/// Which static ids are direct lights (frame.static_lights, lookup.wgsl static_lights(): can a static surface be
/// one? soft_shadow looks up the static material id only if so): of the scene's
/// direct-light ids, the static ones (mesh scenes: the material indices; analytic scenes: 0..999, dynamic ids start at
/// 1000).
pub fn static_lights(direct_ids: &[usize], n_mesh_mats: usize) -> Vec<bool> {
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

    /// Every level the fallback may read keeps its probes up to date everywhere: the first stack's, and each stack's top.
    #[test]
    fn a_stacks_top_level_has_no_inner_box() {
        let edges = ([[-10.0, -10.0, -10.0, 1.0]; super::MAXST], [[10.0, 10.0, 10.0, 1.0]; super::MAXST]);
        let has: Vec<bool> = (0..9).map(|e| super::inner_box(&edges, 0.5, e, 3).is_some()).collect();
        assert_eq!(has, [false, false, false, true, true, false, true, true, false]);
    }

    /// The light visibility cache is on wherever the static geometry never changes: not for a static SDF that reads
    /// frame.params; a clipmap whose levels follow the camera keeps it.
    #[test]
    fn vis_cache_unless_the_static_sdf_is_animated() {
        let fixed = "fn scene_static(p: vec3f) -> vec2f { return sdf_baked(p); }";
        let moving = "fn scene_static(p: vec3f) -> vec2f { return vec2f(length(p - frame.params[0].xyz) - 1., 0.); }";
        let p = |scene, sdf, fixed| Prelude { scene, sdf, fixed, rects: 0, movers_in_clip: false, mover_fine: false, coats: false, sharp: false, sky: None }.vis_cache();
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
        let p = |scene| Prelude { scene, sdf: "sdf_analytic.wgsl", fixed: true, rects: 0, movers_in_clip: false, mover_fine: false, coats: false, sharp: false, sky: None }.dynamic_animated();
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

    /// The hand-over between jobs and frames (`follow_rings`, `prepare`) with LOD off for a while during jobs that take
    /// several frames, and batches whose writes take several to upload (`stage`): a list's number is never given out
    /// twice, no list runs before its number's frame, no batch takes the place of one not applied yet, and the cells a
    /// batch brings are traced in the frame that applies it.
    #[test]
    fn lod_goes_off_and_on_during_jobs() {
        use crate::probe_job::{tests::{order, state}, Batch, State, MAX_LISTS};
        // `takes`: the frames a job takes, `parts`: those its batch uploads in; LOD is off for `off` frames from frame
        // `from` on
        let run = |takes: usize, parts: usize, from: usize, off: usize| {
            let what = format!("jobs of {takes} frames, uploads of {parts}, LOD off in frames {from}..{}", from + off);
            let mut turns = super::Turns::default();
            let (mut batch, mut at, mut ready, mut next): (Batch, usize, Option<Batch>, Option<Batch>) = (Batch::default(), 0, None, None);
            let mut idle: Option<Box<State>> = Some(state());
            let mut job: Option<(usize, Box<State>, Batch)> = None;
            let (mut took, mut given, mut staged) = (0, 0, 0);
            for f in 0..from + off + 6 * (takes + parts) {
                let (want, key) = (!(from..from + off).contains(&f), (f / 11 % 2 == 0, true));
                // follow_rings
                if let Some((_, s, b)) = job.take_if(|j| f >= j.0) {
                    assert!(next.is_none(), "{what}: frame {f} drops a batch");
                    (idle, took) = (Some(s), takes.max(parts));
                    if ready.is_none() {
                        (ready, staged) = (Some(b), 0);
                    } else {
                        next = Some(b);
                    }
                }
                let start = idle.is_some() && next.is_none() && (at >= batch.lists.len() || ready.is_none());
                // prepare
                let mut brought = false;
                staged += ready.is_some() as usize;
                if staged >= parts && at >= batch.lists.len() {
                    if let Some(b) = ready.take() {
                        (batch, at, brought) = (b, 0, true);
                        (ready, staged) = (next.take(), 0);
                        turns.applied(batch.lists.len());
                    }
                }
                if !want {
                    at = batch.lists.len();
                    turns.skip();
                }
                let full = turns.is_full(want, key);
                if start {
                    let lists = if want { took.clamp(1, MAX_LISTS) } else { 0 };
                    let left = super::lists_left(batch.lists.len(), at, ready.as_ref().map(|b| b.lists.len()), full);
                    let first = turns.hand(left, lists);
                    let mut s = idle.take().unwrap();
                    let b = bevy::tasks::block_on(s.run(order(first, lists), &crate::job::Pace::free()));
                    for l in &b.lists {
                        assert!(l.stamp > given, "{what}: frame {f} gives out {} after {given}", l.stamp);
                        given = l.stamp;
                    }
                    job = Some((f + takes, s, b));
                }
                if full {
                    turns.full_key = want.then_some(key);
                    continue;
                }
                turns.stamp += 1;
                let list = batch.lists.get(at);
                at += 1;
                if let Some(l) = list {
                    assert!(l.stamp <= turns.stamp, "{what}: frame {f} is {}, its list {}", turns.stamp, l.stamp);
                }
                if brought {
                    // (`order`: slots 3 and 5 of entry 0)
                    let ran = |k: u32| list.is_some_and(|l| l.list[..l.seg[0].1 as usize].iter().any(|e| e >> 2 == k && e & 1 != 0));
                    assert!(ran(3) && ran(5), "{what}: frame {f} brings cells and does not trace them");
                }
            }
        };
        for takes in 1..=6 {
            for parts in 1..=4 {
                let turn = takes.max(parts);
                for from in 3 * turn..5 * turn {
                    (1..=2 * turn + 1).for_each(|off| run(takes, parts, from, off));
                }
            }
        }
    }
}
