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

use crate::schedule::{A_CASC, A_IRR, A_MERGE, A_NEAR, ARGS, Schedule};
use bevy::math::Vec3;
use crate::gpu_util::*;
use crate::perf::GpuTimer;
use crate::scenes::Scene;
use crate::sdf::SdfProvider;
use crate::words::{Moves, WordMoves, Words};
use bevy::prelude::Resource;
use bytemuck::{Pod, Zeroable};

/// common.wgsl's line that says whether a material has a clear coat
pub const COATS0: &str = "const COATS: bool = false;";

/// The shader prelude every GI pass builds on: common + fields + scene_lib + the scene's WGSL + the SDF provider +
/// mover_common + blocks + light_map + lookup (with the VIS_CACHE decision and the light slots). It depends on
/// the scene only through the scene's WGSL, which every glTF scene shares, how many light slots it has, whether it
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
    /// the lights' table's size (lights.rs Lamps::room), which sets the slots (scenes/mod.rs `slots`)
    pub lights: usize,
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
        let s = [&*src("common.wgsl"), &src("entries.wgsl"), &src("fields.wgsl"), &src("scene_lib.wgsl"), self.scene, &src(self.sdf), &src("mover_common.wgsl"), &src("blocks.wgsl"), &src("light_map.wgsl"), &src("lookup.wgsl")].join("\n");
        let s = s.replace("const MOVERS_IN_CLIP: bool = false;", &format!("const MOVERS_IN_CLIP: bool = {};", self.movers_in_clip));
        let s = s.replace("const SHARP: bool = false;", &format!("const SHARP: bool = {};", self.sharp));
        let s = s.replace(COATS0, &format!("const COATS: bool = {};", self.coats));
        let s = sky_consts(s, self.sky.as_ref());
        let s = s.replace("const VIS_CACHE: bool = true;", &format!("const VIS_CACHE: bool = {};", self.vis_cache()));
        // the passes' per-slot arrays hold the scene's slots only (common.wgsl S_SLOTS)
        let slots = crate::scenes::slots(self.lights);
        let s = s.replace("const S_SLOTS: u32 = N_SLOTS;", &format!("const S_SLOTS: u32 = {slots}u;"));
        s.replace("const CROWDED: bool = true;", &format!("const CROWDED: bool = {};", self.lights > slots))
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

/// words per probe for the light visibility cache (common.wgsl VIS_WORDS) with that many light slots: 4 stamps, their
/// factors, the static-only bits, the bits of the static-only factors kept and those factors, the direct light from them (2),
/// and which lights the slots stand for (light_map.wgsl)
pub(crate) const fn vis_words(slots: usize) -> i32 {
    (4 + (slots + 1) / 4 + 2 + (slots + 1) / 4 + 2 + 1 + (slots + 1) / 2) as i32
}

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
    /// levels per stack (level entry e = stack · nls + level)
    pub nls: usize,
    /// the camera the windows were placed around
    pub cam: [f32; 3],
    /// the stacks' probe windows (moved with the camera in Solver::follow_rings), taken by the solver
    pub ring_set: std::sync::Mutex<Option<crate::rings::RingSet>>,
    /// where probes may be, and how far from their surfaces
    pub probes: crate::scenes::ProbeConfig,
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
    /// what probes' irradiance data start with (light.rs)
    pub light: crate::light::Light,
    /// the sky map (Scene::sky)
    pub sky: Option<crate::sky::Cube>,
    #[cfg(not(target_arch = "wasm32"))]
    pub bake_light: std::sync::Mutex<Option<crate::light::Bake>>,
}

/// Per level entry (stack j = e / nls, level i = e % nls): stack j is the cascade scaled by 2^j (its base spacing
/// and interval lengths), so every stack has the angular resolutions of the plain cascade (r = 4·2^i). A stack's top
/// level merges into the next stack's top (rings::parent_entry); the last stack's top traces to the scene diagonal.
pub fn cascade_info(scene: &Scene, rings: &crate::rings::RingSet) -> Vec<CascadeInfo> {
    let max_ray = scene.probes.max_ray.unwrap_or(scene.bounds.size.length());
    let (nl, nls) = (rings.entries.len(), rings.nls);
    rings
        .entries
        .iter()
        .enumerate()
        .map(|(e, lv)| {
            let (j, i) = (e / nls, e % nls);
            let l0 = scene.probes.l0.unwrap_or(rings.s0 * 1.92) * 2f32.powi(j as i32);
            let p = 2f32.powi(i as i32);
            CascadeInfo {
                n: rings.slots[i] as u32,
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
    let prelude = Prelude { scene: scene.wgsl, sdf: sdf.wgsl, fixed: sdf.fixed, lights: crate::lights::Lamps::room(scene), movers_in_clip: sdf.fields.as_ref().and_then(|f| f.clip.as_ref()).is_some_and(|c| c.movers_in_clip), mover_fine: sdf.fields.as_ref().is_some_and(|f| f.movers.iter().any(|m| m.fine)), coats: sdf.mesh_mats.iter().any(crate::mesh::MeshMaterial::coated), sharp: sdf.fields.as_ref().and_then(|f| f.clip.as_ref()).is_some_and(|c| c.sharp), sky: scene.sky };
    SolverInit {
        prelude,
        info: cascade_info(scene, &rings),
        nls: rings.nls,
        cam: scene.camera.eye.unwrap_or(scene.camera.target).to_array(),
        probes: scene.probes,
        bounds: (scene.bounds.min.to_array(), (scene.bounds.min + scene.bounds.size).to_array()),
        grid_min: scene.bounds.min.to_array(),
        s0: rings.s0,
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
        ref_opts: Default::default(),
        ref_scene: crate::reference::RefScene::new(scene),
        time_dep: scene.wgsl.contains("frame.time") || !scene.movers.is_empty(),
        vskip: 0,
        diag: scene.bounds.size.length(),
        light: Default::default(),
        #[cfg(not(target_arch = "wasm32"))]
        bake_light: Default::default(),
    }
}

/// Bytes of the storage bindings whose size follows the probe rings' slots and windows (Solver::new): radiance (rgba16f,
/// r² texels per slot), the near-field tiles (every slot above level 0) and the need stamps with the cell index
/// and the lights' lists and the blocks' marks (common.wgsl g_need). Each must fit one storage binding of the device (main.rs sizes the rings to it).
/// The last holds the lists of that many lights too (lights.rs Blocks).
pub fn ring_binding_bytes(rings: &crate::rings::RingSet, lights: usize) -> [(&'static str, u64); 3] {
    let slots = crate::scenes::slots(lights);
    let (mut rad, mut near, mut need) = (0u64, 0u64, 0u64);
    for (l, &n) in rings.slots.iter().enumerate() {
        let (n, r) = (n as u64, 4u32 << l);
        rad += n * (r * r) as u64 * 8;
        if l != 0 {
            near += n * 64 * 16;
        }
        need += (4 + vis_words(slots) as u64) * n + (crate::schedule::SLICE_WORDS * crate::schedule::run_units(n as u32, r)) as u64;
    }
    need += rings.entries.iter().map(|e| e.cells() as u64).sum::<u64>();
    let dims: Vec<_> = rings.entries.iter().map(|e| e.dims.to_array()).collect();
    need += crate::lights::Blocks::new(&dims, lights, 0).words() as u64 + crate::blocks::Marks::new(&dims, 0).words as u64;
    [("probe radiance", rad), ("near field", near), ("probe need + cell index", 4 * need)]
}

/// most level entries (entries.wgsl `Entries`)
pub const MAXLV: usize = 64;
/// The probe updates' work per frame at each GI quality (setting giQuality; the first is the default), in cascade texels
/// (schedule.rs): a fixed count, whatever the scene, the camera or the frame's time. Less work updates fewer probe
/// slices a frame: light converges and follows changes more slowly, to the same result.
pub const GI_QUALITY: [(&str, u32); 3] = [("high", 1 << 17), ("medium", 3 << 15), ("low", 1 << 16)];
/// The most texels of that work that the movers' probes take (movers.rs schedule), at every quality: what shines past a
/// moving door changes at once, and probes that follow late leave pale patches that jump away.
pub const MOVER_TEXELS: u64 = GI_QUALITY[0].1 as u64 / 16;
pub const MAXST: usize = crate::rings::MAX_STACKS;

/// common.wgsl `Levels` (binding 9): counts and bounds. Its layout is part of the reference tracer's cache key, so it
/// keeps 8 level rows; only a[0] is read, as the probes with light visibility words (vis_at): (r, every mover probe, the lights' table's
/// size (light_map.wgsl), every world probe).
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
pub struct EntriesUniform {
    /// (r, radiance base texel, global probe base, slots): its level's, which the stacks share
    pub a: [[i32; 4]; MAXLV],
    /// (window nx, ny, nz, index offset)
    pub b: [[i32; 4]; MAXLV],
    /// (spacing, start, end, its level's first slice)
    pub c: [[f32; 4]; MAXLV],
    /// window origin
    pub d: [[f32; 4]; MAXLV],
    /// window offset into the toroidal cell index
    pub o: [[i32; 4]; MAXLV],
    /// the entry's lattice over the scene bounds in window cells: first and last
    pub lo: [[i32; 4]; MAXLV],
    pub hi: [[i32; 4]; MAXLV],
    /// x = levels per stack, y = stacks, z = base probes
    pub st: [i32; 4],
    /// per stack: selection box faces (open faces ±1e9), w = crossfade band
    pub ring_lo: [[f32; 4]; MAXST],
    pub ring_hi: [[f32; 4]; MAXST],
    /// its blocks', nodes' and tops' first words in `need` (blocks.rs Marks)
    pub marks: [[i32; 4]; MAXLV],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CascUniform {
    lv: i32,
    ulv: i32,
    has_upper: u32,
    /// first workgroup of the segment in the frame's range
    wg0: u32,
    /// offset, count, mode (0 every probe, 1 the list in `work`), texels per entry (0: a slice's)
    list: [u32; 4],
}

/// The frame's cascade updates (cascade.wgsl `Wave`): segments over whole workgroups, parents first, each a run's
/// slices, sub-units or steps of a sweep, written by schedule.wgsl (every probe in a full update: `write_waves`).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct WaveUniform {
    /// segments, then the schedule's words that the cascades add to (schedule.rs Layout::wave)
    n: [u32; 4],
    m: [u32; 4],
    seg: [[CascUniform; 4]; MAXLV],
}

/// Most workgroups of a dispatch of rays (cascades, near field, mover cascade) that may each leave a hit: they share a scratch of
/// SCR_WORDS words per ray and a list of the hits (hit_put.wgsl). Twice what a frame updates.
const CHUNK_GROUPS: u32 = 2 * GI_QUALITY[0].1 / 64;
/// Workgroups of a step of a full update, and of a chunk of the movers' rays where they don't fit a dispatch: a quarter of what
/// a frame updates at the lowest quality, so that no device gets as long a job at the start as later on.
const STEP_GROUPS: u32 = GI_QUALITY[GI_QUALITY.len() - 1].1 / 256;
/// Shadow marches of such a step, and how many of these steps a frame takes at most (their list's room).
const STEP_MARCHES: u32 = GI_QUALITY[GI_QUALITY.len() - 1].1;
const VIS_STEPS: u32 = 16;
pub const SCR_WORDS: u32 = 14;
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
    /// the lists' sizes from `work` to `args` (TO_SHADE, TO_MARCH), and the lists started over (START)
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

/// The cascades' lists in `work` (word): the listed seams', and that of their texels
fn seam_lists(scr0: u32) -> [u32; 2] {
    let seams = scr0 + CHUNK_GROUPS * 64 * (SCR_WORDS + 1) + 2;
    [seams, seams + SEAM_ROOM + 2]
}

impl HitPass {
    /// `groups`: the most workgroups the chunked passes have
    fn new(device: &wgpu::Device, prelude: &Prelude, g0_layout: &wgpu::BindGroupLayout, work: &wgpu::Buffer, scr0: u32, groups: u32) -> Self {
        let list = scr0 + CHUNK_GROUPS * 64 * SCR_WORDS;
        let align = device.limits().min_uniform_buffer_offset_alignment as u64;
        let stride = DISP_BYTES.div_ceil(align) * align;
        let mut chunks: Vec<u8> = vec![];
        for g in (0..groups.max(1)).step_by(STEP_GROUPS as usize) {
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
        let moves = [
            Moves { copy: [size(list, 0), [0; 4]], ..Default::default() },
            Moves { copy: [size(seams, SEAMS), size(ends, ENDS)], ..Default::default() },
            Moves { zero: [list, seams, ends].map(|l| [l, 2, 0, 0]), ..Default::default() },
        ];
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
        let most = if hits <= CHUNK_GROUPS as u64 * 64 { rays.max(1) } else { STEP_GROUPS * 64 };
        self.cut(rays, most)
    }
    fn cut(&self, rays: u32, most: u32) -> impl Iterator<Item = (u32, u32)> {
        let stride = self.stride as u32;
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
    /// the marches in steps, of a full update: each step's uniform (`args` with the step's first march), 256 bytes apart, and its group
    parts: wgpu::Buffer,
    part_bg: Vec<wgpu::BindGroup>,
    scan: (Pipe<wgpu::ComputePipeline>, wgpu::BindGroup),
    march: (Pipe<wgpu::ComputePipeline>, [wgpu::BindGroup; 2]),
}

/// `VisPasses::args` as a frame starts, for n probes, whose lights get at most `marches` this frame (a probe that gets none asks
/// again, and a hit that reads it marches itself meanwhile)
fn vis_sizes(n: u32, marches: u32) -> [u32; 128] {
    let mut v = [0; 128];
    v[..7].copy_from_slice(&[0, 1, 1, 0, 0, 3 * n, marches]);
    v[64..70].copy_from_slice(&[0, 1, 1, 0, 1, 0]);
    v
}

/// A step of a full update, each a submission of its own: in order, as later ones read what earlier ones wrote.
enum Step {
    /// the probes' shadow factors, which every hit reads (light_vis.wgsl): STEP_MARCHES marches
    Factors,
    /// the cascades: the dispatches (first workgroup, workgroups) of a chunk, all of it, then its part of each run, and the
    /// place of the first in `disp_ub`
    Cascades(Vec<(u32, u32)>, usize),
    /// coarse probes' near fields: rays, and their chunk's offset (HitPass::cut)
    Near(u32, u32),
    /// irradiance of a part of the probes (`irr_parts`), and how many
    Irradiance(usize, u32),
    /// as it, of the coarse probes (`irr_near_parts`)
    NearIrradiance(usize, u32),
}

/// What this frame's update does (decided in `prepare`).
enum Plan {
    /// every probe of every level, then the near field of every coarse probe: this frame these of its steps (`Solver::steps`)
    Full(std::ops::Range<usize>),
    Lod,
}

/// LOD settings for one frame (settings lod/lodPx/lodVis/lodHit + camera position).
pub struct LodParams {
    pub on: bool,
    pub cam: [f32; 3],
    pub r: f32,
    pub hit_c0: bool,
    /// updates go by what something visible reads (else every probe counts as read)
    pub marks: bool,
    /// the probe updates' work this frame, in cascade texels (GI_QUALITY)
    pub work: u32,
}

pub struct CascadeGpu {
    pub info: CascadeInfo,
    u: CascUniform,
}

/// The frames' numbers, and which frames update in full instead.
struct Turns {
    /// the last LOD frame's number, which the shaders stamp into `need` and the schedule's state
    stamp: u32,
    /// (bounce, light_on) of the last full update with LOD wanted; None: the next LOD frame is a full one
    full_key: Option<(bool, bool)>,
    /// the full update under way: its (bounce, light_on) and the steps done
    under_way: Option<((bool, bool), usize)>,
    /// how many steps the GPU gets through in a frame, and whether this frame's were encoded
    pace: crate::clip_fill::Pace,
    ran: std::sync::atomic::AtomicBool,
    /// the next frame's steps are of another kind than this one's
    other: bool,
    /// whether a full update ended, the first light of the scene
    lit: bool,
}

impl Turns {
    fn new() -> Self {
        Self { stamp: 0, full_key: None, under_way: None, pace: crate::clip_fill::Pace::new(), ran: Default::default(), other: false, lit: false }
    }
    /// Whether a frame updates everything: with LOD off, on the first LOD frame, and whenever bounce or lightOn change.
    fn is_full(&self, want: bool, key: (bool, bool)) -> bool {
        !want || self.full_key != Some(key)
    }
}

pub struct Solver {
    /// shader prelude; every pass builds on it
    pub prelude: Prelude,
    /// frame.static_lights (common.wgsl): 1 if a static surface can be a direct light (`static_lights`)
    pub static_lights: u32,
    /// it has small glowing solids (scenes/emitters.rs): the near trace adds their light (view.wgsl near_emit_main)
    pub emitters: bool,
    pub cascades: Vec<CascadeGpu>,
    /// the runs (rings.rs `runs`), and a full update's chunks of workgroups: the dispatches (first workgroup, workgroups) of
    /// each, all of it and then its part of each run, the last run first
    runs: Vec<usize>,
    steps: Vec<Step>,
    /// the segments (cascade.wgsl `Wave`), and the dispatches (`Disp`, in the order of `steps`), `disp_stride` bytes
    /// apart, a dynamic offset of `wave_bg`, at most `disp_max` of them
    wave_ub: wgpu::Buffer,
    disp_ub: wgpu::Buffer,
    wave_bg: wgpu::BindGroup,
    disp_stride: u64,
    disp_max: usize,
    /// the cascade dispatches' scratch's first word in `work`
    scr0: u32,
    /// what runs in a LOD frame, and the irradiance passes' lists of it
    schedule: Schedule,
    sched_at: crate::schedule::Layout,
    irr_bg_lod: wgpu::BindGroup,
    irr_bg_near_lod: wgpu::BindGroup,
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
    /// frame number
    vis_frame: u32,
    /// the lights as the GPU has them, and the pass that lists them for each block of the world
    pub lamps: crate::lights::Lamps,
    lists: crate::lights::ListPass,
    /// the frame the moving geometry last changed (light_vis.wgsl), the frame time it was last checked against, whether
    /// scene_dynamic reads the time, and whether motion goes untracked (MOVED_NOW=0: every frame counts as a change)
    vis_geo: u32,
    vis_time: f32,
    vis_dyn_time: bool,
    vis_untracked: bool,
    /// a full update's parts of STEP_GROUPS workgroups: the finest probes, one thread each, and the coarse, one workgroup each
    irr_parts: Vec<wgpu::BindGroup>,
    pub movers: crate::movers::MoverGpu,
    /// per-mesh fields, mesh movers and clipmaps (group 0, bindings 15-17; binding 5 = clipmap in clipmap mode)
    pub fields: crate::clipmap::FieldGpu,
    irr_near_parts: Vec<wgpu::BindGroup>,
    /// coarse probes: near field (near_field.wgsl) and integration (near_irr.wgsl)
    near_pipe: Pipe<wgpu::ComputePipeline>,
    near_irr_pipe: Pipe<wgpu::ComputePipeline>,
    near_bg: wgpu::BindGroup,
    work: wgpu::Buffer,
    /// per-probe contribution stamps (group 0 binding 18)
    need: wgpu::Buffer,
    /// what places the probes (place.rs)
    place: crate::place::Place,
    /// the probes' irradiance data (irradiance.wgsl)
    irr: wgpu::Buffer,
    #[cfg(not(target_arch = "wasm32"))]
    bake_light: Option<crate::light::Bake>,
    turns: Turns,
    /// per level entry its level's first global probe
    pub bases: Vec<u32>,
    plan: Plan,
    /// whether LOD is on: a full update then goes over several frames
    lod_wanted: bool,
    /// the last `prepare`'s CPU sections (ms)
    pub cpu_ms: Vec<(&'static str, f64)>,
    /// frame-uniform LOD fields for this frame: (camera, R), (on, band, hit c0, -)
    pub lod_u: [[f32; 4]; 2],
    n_total: u32,
    pub grid: ([i32; 3], [f32; 3], f32),
    /// primary-hit normal offset into the GI field, and primary ray length
    pub bias: f32,
    pub t_max: f32,
    /// probe rings (rings.rs): their windows, which follow the camera
    rings: crate::rings::RingSet,
    lx: EntriesUniform,
    entries_u: wgpu::Buffer,
    /// the probes' positions (w: level entry), then their normals, the materials, the lights and the movers' probes
    pub pn_buf: wgpu::Buffer,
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
        let slots = crate::scenes::slots(prelude.lights);
        let frame = uniform_init(device, "frame", &FrameUniform::zeroed());
        let g0_entries = [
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
        ];
        let g0_layout = layout(device, "gi group0", &g0_entries);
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
        for (i, c) in init.info[..nls].iter().enumerate() {
            for e in (i..nl).step_by(nls) {
                lx.a[e] = [c.r as i32, rad_base as i32, base, c.n as i32];
                lx.c[e][3] = ubase as f32;
            }
            base += c.n as i32;
            rad_base += c.n as i64 * (c.r * c.r) as i64;
            ubase += crate::schedule::run_units(c.n, c.r);
        }
        for (i, c) in init.info.iter().enumerate() {
            let d = rings.entries[i].dims;
            lx.b[i] = [d.x, d.y, d.z, idx_off];
            lx.c[i][..3].copy_from_slice(&[c.s, c.start, c.end]);
            idx_off += rings.entries[i].cells() as i32;
        }
        lx.windows(&rings, Vec3::from_array(init.cam));
        lx.st = [nls as i32, rings.stacks() as i32, n_base, 0];
        let max_bind = device.limits().max_storage_buffer_binding_size as u64;
        let mb = |t: i64| (t as f64 * 8.0 / 1048576.0 * 10.0).round() / 10.0;
        let ring_bytes = ring_binding_bytes(&rings, prelude.lights);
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
        lu.a[0] = [init.info[0].r as i32, 0, prelude.lights as i32, base];
        let n_total = base as u32;
        // mover cells (mover_lookup.wgsl) follow the level index in g_index, from lvl.num.z: one storage binding fewer
        let mover_cells_at = idx_off;
        // (no cell has a probe before the first placement)
        let mut index_all = vec![-1; idx_off as usize];
        if let Some(m) = init.movers.as_ref() {
            index_all.extend_from_slice(&m.cells);
        }
        // need stamps (4 per probe, then SLICE_WORDS per probe slice, lookup.wgsl), the light visibility cache's words
        // per world and mover probe (common.wgsl vis_at) and the cell index in one buffer
        // (common.wgsl g_need): one storage binding fewer, so the cascade pass stays within WebGPU's 10 storage
        // buffers per stage
        let n_units = ubase;
        let n_mv = init.movers.as_ref().map_or(0, |m| m.probes());
        lu.a[0][1] = n_mv as i32;
        let vis_at = 4 * base + (crate::schedule::SLICE_WORDS * n_units) as i32;
        let need_len = vis_at + vis_words(slots) * (base + n_mv as i32);
        lu.num = [nl as i32, base, mover_cells_at, need_len];
        lu.bmin = [init.bounds.0[0], init.bounds.0[1], init.bounds.0[2], 0.0];
        lu.bmax = [init.bounds.1[0], init.bounds.1[1], init.bounds.1[2], 0.0];
        // the lights' table in g_pn, after the materials: where it starts, and how many
        lu.bmin[3] = (2 * n_total as usize + 3 * init.mesh_mats.len()) as f32;
        lu.bmax[3] = init.lights.len() as f32;
        // behind the cell index the lights' lists (light_map.wgsl): each entry's first record, and the world's
        let dims: Vec<_> = rings.entries.iter().map(|e| e.dims.to_array()).collect();
        let blocks = crate::lights::Blocks::new(&dims, prelude.lights, need_len as u32 + index_all.len() as u32);
        lx.st[3] = blocks.at as i32;
        for (e, &b) in blocks.first.iter().enumerate() {
            lx.o[e][3] = b as i32;
        }
        // and behind those the blocks' marks (blocks.wgsl)
        let marks_at = blocks.at + blocks.words();
        let marks = crate::blocks::Marks::new(&dims, marks_at);
        for (m, f) in lx.marks.iter_mut().zip(&marks.first) {
            m[..3].copy_from_slice(f);
        }
        let levels_u = uniform_init(device, "levels", &lu);
        let entries_u = uniform_init(device, "level entries", &lx);
        // positions, normals, mesh materials in one buffer (common.wgsl g_pn)
        let far = crate::rings::FAR;
        // (a slot without a probe names the entry of its own level: placement hands them out)
        let mut pn_all: Vec<_> = rings.slots.iter().enumerate().flat_map(|(l, &n)| std::iter::repeat_n([far.x, far.y, far.z, l as f32], n)).collect();
        assert_eq!(pn_all.len(), n_total as usize);
        pn_all.resize(2 * n_total as usize, [0.0; 4]);
        let mats_at = pn_all.len() as u64;
        pn_all.extend(init.mesh_mats.iter().flat_map(|m| [0, 4, 8].map(|i| [m[i], m[i + 1], m[i + 2], m[i + 3]])));
        pn_all.extend_from_slice(init.lights.sent());
        pn_all.resize(pn_all.len() + 4 * prelude.lights, [0.0; 4]);
        // mover probes follow in g_pn (local pos / normal) and g_irr (irradiance, every level): see movers.rs
        let mover_pn_at = pn_all.len() as u32;
        if let Some(m) = init.movers.as_ref() {
            pn_all.extend_from_slice(&m.loc);
        }
        let pos = storage_init(device, "pos+nrm+mats", &pn_all);
        let irr = storage_zeroed(device, "probe data", (n_total + n_mv) as u64 * 5 * 16);
        // (a slot is no probe to any lookup until its probe's first update, or the start light: place.wgsl reset_slots)
        queue.write_buffer(&irr, 0, bytemuck::cast_slice(&vec![crate::light::WAITS; n_total as usize]));
        // radiance: rgba16f (common.wgsl rad_pack)
        let rad = storage_zeroed(device, "rad all", rad_base as u64 * 8);
        // the schedule's words (schedule.rs), then the cascade dispatches' scratch (a chunk's), its hit list, the seams' and that
        // of their texels
        let runs = crate::rings::runs(nls, nl / nls);
        let cells_at = need_len as u32;
        let sched_at = crate::schedule::Layout::new(n_total, n_units, mover_cells_at as u32, &marks, &runs.iter().map(|&e| (init.info[e].n, init.info[e].r)).collect::<Vec<_>>());
        let scr0 = sched_at.end;
        let work = storage_zeroed(device, "probe work", (scr0 as u64 + CHUNK_GROUPS as u64 * 64 * (SCR_WORDS as u64 + 2) + SEAM_ROOM as u64 + 6) * 4);
        let need = {
            let mut v = vec![0u32; need_len as usize];
            v[..4 * n_total as usize].iter_mut().skip(3).step_by(4).for_each(|w| *w = 1);   // (cascade.wgsl has_light)
            v.extend(index_all.iter().map(|&k| k as u32));
            v.resize((marks_at + marks.words) as usize, 0);
            storage_init_usage(device, "probe need + cell index", &v, wgpu::BufferUsages::COPY_SRC)
        };
        assert!(n_units < 1 << 24 && nl <= MAXLV, "an update's entry holds 24 bits of slice");
        let bases: Vec<u32> = (0..nl).map(|i| lx.a[i][2] as u32).collect();
        let near_base = n_base as u32;
        let near_buf = storage_zeroed(device, "near field", ((n_total - near_base) as u64 * 64 * 16).max(64));

        // parent links per global probe (cascade.wgsl ParentLink)
        let par = storage_init(device, "parent links", &vec![crate::linker::ParentLink { idx: [-1; 8], w: [0.0; 8] }; n_total as usize]);
        let cascades: Vec<CascadeGpu> = (0..nl)
            .map(|i| {
                let upper = crate::rings::parent_entry(i, nls, nl);
                let u = CascUniform { lv: i as i32, ulv: upper.unwrap_or(i) as i32, has_upper: upper.is_some() as u32, wg0: 0, list: [0; 4] };
                CascadeGpu { info: init.info[i].clone(), u }
            })
            .collect();
        // (a run's parents merge before it, in a dispatch of their own: the last run first)
        // the dispatches of a full update, the most a frame has: each chunk's, then its part of each run
        let full_groups: u64 = runs.iter().map(|&e| (init.info[e].n as u64 * (init.info[e].r * init.info[e].r) as u64).div_ceil(64) + 3).sum();
        let disp_max = (2 * (full_groups.div_ceil(STEP_GROUPS as u64) as usize + 1) + runs.len()).max(1 + runs.len());
        let align = device.limits().min_uniform_buffer_offset_alignment as u64;
        let disp_stride = DISP_BYTES.div_ceil(align) * align;
        let uniform = |label, size| device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let disp_ub = uniform("cascade dispatches", disp_stride * disp_max as u64);
        let wave_ub = uniform("cascade segments", std::mem::size_of::<WaveUniform>() as u64);
        // (a LOD frame's work, and the one probe that runs beyond it, fill one chunk)
        let most = init.info.iter().map(|c| c.r * c.r / 64).max().unwrap_or(0) + GI_QUALITY[0].1 / 64 + 4 * runs.len() as u32;
        assert!(most <= CHUNK_GROUPS, "a frame's {most} workgroups beyond a chunk");
        queue.write_buffer(&wave_ub, 0, bytemuck::bytes_of(&sched_at.wave()));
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
        let scr = crate::schedule::Scratch { at: scr0, hits: scr0 + CHUNK_GROUPS * 64 * SCR_WORDS, seams: seam_lists(scr0), room: SEAM_ROOM, stride: disp_stride };
        let bufs = crate::schedule::Buffers { work: &work, need: &need, pn: &pos, par: &par, entries: &entries_u, waves: &wave_ub, disp: &disp_ub };
        let schedule = Schedule::new(device, &sched_at, &init.info, &lx, &runs, &init.lights.still(), cells_at, &marks, &bufs, &scr);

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
        // the irradiance passes: every probe; in a full update the coarse ones listed at the start of `work`; in a LOD frame the
        // schedule's lists, whose counts lie in `work`
        let near_all = n_total - near_base;
        let irr_bind = |label, u: IrrUniform| {
            let u = uniform_init(device, label, &u);
            bind_group(device, label, &irr_layout, &[irr.as_entire_binding(), u.as_entire_binding(), work.as_entire_binding(), near_buf.as_entire_binding()])
        };
        let irr_parts = (0..n_total).step_by(STEP_GROUPS as usize * 64).map(|at| irr_bind("irr", IrrUniform { list: [at, 0, 0, 0], near: [0; 4] })).collect();
        let irr_near_parts = (0..near_all)
            .step_by(STEP_GROUPS as usize)
            .map(|at| irr_bind("irr near", IrrUniform { list: [at, (near_all - at).min(STEP_GROUPS), 1, 0], near: [near_base, 0, 0, 0] }))
            .collect();
        let [irr_bg_lod, irr_bg_near_lod] = [0, 1].map(|c| {
            let (count, list) = sched_at.irr(c);
            irr_bind("irr listed", IrrUniform { list: [list, n_total, 1, 0], near: [near_base, count + 1, 0, 0] })
        });
        let hit = HitPass::new(device, &prelude, &g0_layout, &work, scr0, (n_total - near_base).max(movers.most_groups()));
        // (the cascades' hits take their light in place: nothing writes the output, which can't be `dummy`, read in g0_casc)
        let hit_bg = hit.bind(device, &storage_zeroed(device, "no hit output", 64));
        let hit_bg_near = hit.bind(device, &near_buf);
        let near_u = uniform_init(device, "near u", &[0u32, n_total, near_base, 0]);
        let near_bg = bind_group(
            device,
            "near",
            &near_layout,
            &[near_u.as_entire_binding(), work.as_entire_binding(), near_buf.as_entire_binding(), hit.chunk_binding()],
        );
        // what the schedule has of a slot (schedule.rs)
        let (first, n) = sched_at.state();
        let words = crate::place::SlotWords { links: sched_at.sched_at, first, words: n };
        let place = {
            let l = crate::place::Place::group0(device, &g0_entries);
            let view = |v| wgpu::BindingResource::TextureView(v);
            let all = [
                (0, frame.as_entire_binding()),
                (5, view(&sdf_vol_view)),
                (6, view(&sdf_mat_view)),
                (7, wgpu::BindingResource::Sampler(&sdf_samp)),
                (8, entries_u.as_entire_binding()),
                (9, levels_u.as_entire_binding()),
                (12, view(&sdf_dense_view)),
                (13, view(&sdf_mv_view)),
                (14, view(&sdf_rec_view)),
                (15, fields.u.as_entire_binding()),
                (16, view(&fields.pool_view)),
                (17, fields.data.as_entire_binding()),
                (18, need.as_entire_binding()),
            ];
            let all = all.map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("place group0"), layout: &l, entries: &all });
            let b = crate::place::Buffers { pn: &pos, par: &par, work: &work, irr: &irr, rad: &rad };
            crate::place::Place::new(device, &prelude, (&l, bg), &rings, &init.probes, b, words, init.light.rows(init.s0))
        };

        // ray hits on a mover take its irradiance from the mover's own probes (as the viewer does), not from world
        // probes, which see the mover itself: a bright mover would light itself (gi-showcase reflector card: red 2x)
        let casc_src = {
            let p = prelude.clone();
            move || {
                let text = p.text().replace(crate::movers::MOVER_STUB, &src("mover_lookup.wgsl"));
                format!("{}\n{}\n{}\n{}\n{}", text, src("hit.wgsl"), src("hit_put.wgsl"), src("waits.wgsl"), src("cascade.wgsl"))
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
        let lists = crate::lights::ListPass::new(device, &blocks, &dims, &g0_layout, move |file| format!("{}\n{}\n{}\n{}", p.text(), src("light_used.wgsl"), if file == "light_lists.wgsl" { src("light_sight.wgsl") } else { Default::default() }, src(file)));
        let p = prelude.clone();
        let vis = prelude.vis_cache().then(|| {
            // the marches and the probes with work, written by the scan (VisArgs: per dispatch [workgroups, 1, 1, count,
            // mode, first word, marches it holds]), and the lists: 3 words per probe, then 2 per march of a frame
            let n = n_total + n_mv;
            let args = storage_init_usage(device, "light vis sizes", &vis_sizes(n, 0), wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_SRC);
            let firsts: Vec<[u32; 64]> = (0..VIS_STEPS).map(|i| std::array::from_fn(|w| if w == 8 { i * STEP_MARCHES } else { 0 })).collect();
            let parts = storage_init_usage(device, "light vis parts", &firsts, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
            let list = storage_zeroed(device, "light vis list", 4 * (3 * n as u64 + 2 * (VIS_STEPS * STEP_MARCHES) as u64));
            let src = std::sync::Arc::new(move || format!("{}\n{}", p.text().replace(crate::lights::SEEN_STUB, ""), src("light_vis.wgsl")));
            let part = |buffer, at: u64| wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer, offset: at, size: wgpu::BufferSize::new(256) });
            let ls = layout(device, "light vis scan", &[storage_entry(0, false), storage_entry(1, false)]);
            let lm = layout(device, "light vis", &[storage_entry(1, false), uniform_entry(2), storage_entry(3, false)]);
            let scan_bg = bind_group(device, "light vis scan", &ls, &[args.as_entire_binding(), list.as_entire_binding()]);
            let main = |buffer, at| bind_group_skip(device, "light vis", &lm, &[list.as_entire_binding(), list.as_entire_binding(), part(buffer, at), lists.used.as_entire_binding()], &[0]);
            let main_bg = [0, 256].map(|at| main(&args, at));
            let part_bg = (0..VIS_STEPS as u64).map(|i| main(&parts, 256 * i)).collect();
            let s = src.clone();
            let scan = (compute_pipeline_entry(device, "light vis scan", move || s(), "scan", &[&g0_layout, &ls]), scan_bg);
            let march = (compute_pipeline_entry(device, "light vis", move || src(), "main", &[&g0_layout, &lm]), main_bg);
            VisPasses { args, parts, part_bg, scan, march }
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
            steps: Vec::new(),
            wave_ub,
            wave_bg,
            disp_ub,
            disp_stride,
            disp_max,
            scr0,
            schedule,
            sched_at,
            irr_bg_lod,
            irr_bg_near_lod,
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
            lamps: crate::lights::Lamps::new(init.prelude.lights),
            lists,
            vis_geo: 0,
            vis_time: f32::NAN,
            vis_dyn_time: init.prelude.dynamic_animated(),
            vis_untracked: std::env::var("MOVED_NOW").is_ok_and(|v| v == "0"),
            irr_parts,
            movers,
            fields,
            irr_near_parts,
            near_pipe,
            near_irr_pipe,
            near_bg,
            work,
            need,
            place,
            #[cfg(not(target_arch = "wasm32"))]
            bake_light: init.bake_light.lock().unwrap().take(),
            irr,
            turns: Turns::new(),
            bases,
            plan: Plan::Lod,
            lod_wanted: false,
            cpu_ms: vec![],
            lod_u: [[0.0; 4]; 2],
            n_total,
            grid: (rings.entries[0].dims.to_array(), init.grid_min, init.s0),
            static_lights,
            emitters: init.lights.len() > 0,
            bias,
            t_max: (diag * 1.5).max(30.0),
            rings,
            lx,
            entries_u,
            pn_buf: pos,
            mats: init.mesh_mats.clone(),
            lights: init.lights.clone(),
            mats_at,
            near_base,
        }
    }

    /// A frame's first step for the probes: the rings' windows and boxes follow the camera, and what entered the windows is
    /// placed before this frame's passes (place.rs). After the field's step (FieldGpu::prepare): while it fills after a jump they
    /// stay, as probes are placed by it.
    pub fn follow_rings(&mut self, mut view: crate::rings::View, uploads: &mut crate::gpu_util::Uploads) {
        self.cpu_ms.clear();
        let t0 = bevy::platform::time::Instant::now();
        if let Some(eye) = self.place.eye().filter(|_| self.fields.filling()) {
            view.eye = eye;
        }
        self.place.follow(&mut self.rings, view, uploads);
        // (the boxes lie in the windows: both follow the same camera)
        self.lx.windows(&self.rings, self.place.eye().unwrap_or(view.eye));
        uploads.write_buffer(&self.entries_u, 0, bytemuck::bytes_of(&self.lx));
        self.cpu_ms.push(("rings", t0.elapsed().as_secs_f64() * 1e3));
    }

    /// The lists of the lights that reach each block of the world, as its windows and the lights are this frame: after
    /// the passes that fill the field and place the probes, before every pass that looks a light up.
    pub fn encode_lights(&self, enc: &mut wgpu::CommandEncoder, timer: &mut GpuTimer) {
        self.lists.encode(enc, timer, &self.g0);
    }

    /// Whether the field around the start camera is whole and the probes are placed by it: the first lit frame may come.
    pub fn can_light(&self) -> bool {
        self.fields.settled() && self.place.placed() && self.lists.ready()
    }

    /// How far the full update under way is, 0..1.
    #[cfg(target_arch = "wasm32")]
    pub fn progress(&self) -> f32 {
        self.turns.under_way.map_or(0.0, |u| u.1 as f32 / self.steps.len().max(1) as f32)
    }

    /// Whether the scene has its first light: a full update ended.
    pub fn lit(&self) -> bool {
        self.turns.lit
    }

    /// Between the parts of an update, which are submissions of their own (clip_fill.rs says why).
    pub fn cut(&self, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder) {
        crate::gpu_util::submit_so_far(device, queue, enc);
    }

    /// The probes' placement of this frame: after the passes that fill the field, before every pass that reads a probe.
    pub fn encode_place(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, timer: &mut GpuTimer) {
        self.place.encode(device, queue, enc, timer);
    }

    /// How many of these steps are shadow factors', as many as a frame takes.
    fn factors(&self, now: &std::ops::Range<usize>) -> u32 {
        let n = self.steps[now.clone()].iter().take_while(|s| matches!(s, Step::Factors)).count();
        (n as u32).min(VIS_STEPS)
    }

    /// The light visibility cache's work of this frame: at most that many marches.
    fn size_vis(&self, uploads: &mut crate::gpu_util::Uploads, marches: u32) {
        if let Some(v) = &self.vis {
            uploads.write_buffer(&v.args, 0, bytemuck::cast_slice(&vis_sizes(self.n_total + self.movers.probes(), marches)));
        }
    }

    /// Decide this frame's update: everything where `Turns::is_full` says so, else what the schedule chooses on the GPU
    /// (schedule.rs). A full update goes on over as many frames as the GPU takes for it (clip_fill.rs `Pace`), with LOD off over one.
    /// It ends with the near field of every coarse probe: a coarse probe's irradiance covers
    /// [0, start) only through it (near_field.wgsl), and lookups read coarse levels with LOD off too (the irradiance fallback).
    pub fn prepare(&mut self, device: &wgpu::Device, uploads: &mut crate::gpu_util::Uploads, bounce: bool, light_on: bool, lp: &LodParams) {
        let want = lp.on && self.cascades.len() > 1;
        self.lod_wanted = want;
        let key = (bounce, light_on);
        if std::mem::take(self.turns.ran.get_mut()) {
            if let (Plan::Full(now), Some((of, at))) = (&self.plan, &mut self.turns.under_way) {
                *at = now.end;
                if *at == self.steps.len() {
                    self.turns.full_key = want.then_some(*of);
                    self.turns.under_way = None;
                    self.turns.lit = true;
                }
            }
        }
        if self.turns.is_full(want, key) {
            self.schedule.passed_over();
            // (the list and the segments stay from the last full frame)
            if !matches!(self.plan, Plan::Full(_)) {
                let list: Vec<u32> = (self.near_base..self.n_total).map(|g| g << 1).collect();
                uploads.write_buffer(&self.work, 0, bytemuck::cast_slice(&list));
                self.write_waves(uploads);
            }
            let at = self.turns.under_way.filter(|u| u.0 == key).map_or(0, |u| u.1);
            self.turns.under_way = Some((key, at));
            let mut n = if want { self.turns.pace.next() } else { usize::MAX };
            if n > 0 && std::mem::take(&mut self.turns.other) {
                n = self.turns.pace.other();
            }
            let mut now = at..at.saturating_add(n).min(self.steps.len());
            // (a frame of several has steps of one kind, by which the next one's number is told)
            if want && !now.is_empty() {
                let kind = |i: usize| std::mem::discriminant(&self.steps[i]);
                let same = now.clone().take_while(|&i| kind(i) == kind(at)).count();
                now.end = at + if matches!(self.steps[at], Step::Factors) { same.min(VIS_STEPS as usize) } else { same };
                if now.end < self.steps.len() && kind(now.end) != kind(at) {
                    self.turns.other = true;
                }
            }
            let factors = self.factors(&now);
            if factors > 0 {
                self.size_vis(uploads, factors * STEP_MARCHES);
            }
            self.plan = Plan::Full(now);
            self.lod_u = [[0.0; 4]; 2];
            return;
        }
        self.size_vis(uploads, lp.work.min(GI_QUALITY[0].1));
        self.turns.stamp += 1;
        let cam = [lp.cam[0], lp.cam[1], lp.cam[2], lp.r];
        // w: the stamp shaders write into `need` this frame (0 = don't mark)
        self.lod_u = [cam, [1.0, 0.25, lp.hit_c0 as u32 as f32, self.turns.stamp as f32]];
        let b = crate::schedule::Buffers { work: &self.work, need: &self.need, pn: &self.pn_buf, par: &self.par, entries: &self.entries_u, waves: &self.wave_ub, disp: &self.disp_ub };
        // (the movers' probes were given their texels first)
        let work = (lp.work as u64).saturating_sub(self.movers.due) as u32;
        self.schedule.prepare(device, uploads, &b, cam, !lp.marks, self.turns.stamp, work, &self.fields.moved);
        self.plan = Plan::Lod;
    }

    /// A full update's segments and dispatches: the runs, parents first, each over whole workgroups, as many invocations as it has
    /// texels.
    fn write_waves(&mut self, uploads: &mut crate::gpu_util::Uploads) {
        let mut u = WaveUniform::zeroed();
        [u.n, u.m] = self.sched_at.wave();
        let mut groups = 0u32;
        // each run's first workgroup, and the end
        let mut at = vec![0u32];
        for &e in self.runs.iter().rev() {
            let c = &self.cascades[e];
            u.seg[u.n[0] as usize / 4][u.n[0] as usize % 4] = CascUniform { wg0: groups, ..c.u };
            u.n[0] += 1;
            groups += (c.info.n * c.info.r * c.info.r).div_ceil(64);
            at.push(groups);
        }
        self.steps.clear();
        // (as many marches as the probes can ask for)
        let most = self.vis.as_ref().map_or(0, |_| self.n_total as u64 * crate::scenes::slots(self.prelude.lights) as u64);
        self.steps.extend((0..most.div_ceil(STEP_MARCHES as u64)).map(|_| Step::Factors));
        let mut d = 0;
        let mut recs: Vec<u8> = Vec::new();
        for g in (0..groups).step_by(STEP_GROUPS as usize) {
            let end = (g + STEP_GROUPS).min(groups);
            let at0 = d;
            let mut runs = vec![(g, end - g)];
            runs.extend(at.windows(2).map(|w| (w[0].max(g), w[1].min(end))).filter(|r| r.0 < r.1).map(|(a, b)| (a, b - a)));
            for &(a, n) in &runs {
                let (hits, [seams, ends]) = (self.scr0 + CHUNK_GROUPS * 64 * SCR_WORDS, seam_lists(self.scr0));
                recs.extend_from_slice(bytemuck::cast_slice(&[a, n, self.scr0 + (a - g) * 64 * SCR_WORDS, hits, seams, ends, SEAM_ROOM, 0]));
                recs.resize(recs.len().next_multiple_of(self.disp_stride as usize), 0);
            }
            d += runs.len();
            self.steps.push(Step::Cascades(runs, at0));
        }
        let near_all = self.n_total - self.near_base;
        self.steps.extend(self.hit.cut(near_all * 64, STEP_GROUPS * 64).map(|(rays, at)| Step::Near(rays, at)));
        let part = |i: usize, n: u32, most: u32| (n - i as u32 * most).min(most);
        self.steps.extend((0..self.irr_parts.len()).map(|i| Step::Irradiance(i, part(i, self.n_total, STEP_GROUPS * 64))));
        self.steps.extend((0..self.irr_near_parts.len()).map(|i| Step::NearIrradiance(i, part(i, near_all, STEP_GROUPS))));
        assert!(recs.len() <= self.disp_max * self.disp_stride as usize, "cascade dispatches beyond {}", self.disp_max);
        if groups > 0 {
            uploads.write_buffer(&self.wave_ub, 0, bytemuck::bytes_of(&u));
            uploads.write_buffer(&self.disp_ub, 0, &recs);
        }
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

    /// Brings the lamps' records to this frame's lights. Frame number for the light visibility cache (common.wgsl Frame:
    /// sun_col.w = this frame), the frame the moving geometry last changed (static_lights.y), and whether it
    /// changes other than as the mesh movers list (z).
    pub fn vis_stamps(&mut self, uploads: &mut crate::gpu_util::Uploads, u: &mut crate::gpu_util::FrameUniform, lights: &crate::scenes::Lights) {
        self.vis_frame += 1;
        let f = self.vis_frame;
        let at = self.mats_at + 3 * self.mats.len() as u64 + 4 * self.lights.len() as u64;
        let changed = self.lamps.step(lights, f);
        let windows = self.rings.entries.iter().map(|e| e.org.to_array());
        self.lists.changed(uploads, self.lod_u[1][3] as u32, windows, changed.iter().map(|c| c.0 as u32), &self.lamps);
        for (i, r) in changed {
            uploads.write_buffer(&self.pn_buf, (at + 4 * i as u64) * 16, bytemuck::cast_slice(&r));
        }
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

    /// `--bake-light`, `--check-light`: call after each frame. Writes or checks the light once its frames have run, and ends the app.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn bake_light(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let (Some(bake), irr) = (&mut self.bake_light, &self.irr) else { return };
        bake.frames -= 1;
        if bake.frames > 0 {
            return;
        }
        let back = |src: &wgpu::Buffer, at: u64, size: u64| {
            let buf = device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
            let mut enc = device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(src, at, &buf, 0, size);
            queue.submit([enc.finish()]);
            buf.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            let bytes = buf.slice(..).get_mapped_range().unwrap().to_vec();
            bytes
        };
        // (the world's probes come first in the buffer)
        let data: Vec<crate::light::ProbeWords> = bytemuck::pod_collect_to_vec(&back(irr, 0, self.n_total as u64 * size_of::<crate::light::ProbeData>() as u64));
        let (owners, at) = self.place.owners();
        let owners: Vec<u32> = bytemuck::pod_collect_to_vec(&back(owners, at, self.n_total as u64 * 4));
        let probes = owners.iter().enumerate().filter(|o| *o.1 > 0).map(|(g, &o)| {
            let (e, a) = crate::place::cell(&self.rings, o as usize - 1);
            (g, self.rings.entries[e].s.to_bits(), a)
        });
        std::process::exit(!bake.done(&data, probes) as i32);
    }

    /// Encode one solver update: cascades top-down, then probe integration (and, with LOD, the near field of the
    /// coarse probes).
    pub fn encode(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, timer: &mut GpuTimer) {
        let get4 = |[a, b, c, d]: &[Pipe<wgpu::ComputePipeline>; 4]| Some([a.get()?, b.get()?, c.get()?, d.get()?]);
        let (Some(words), Some(casc), Some(shade), Some(irr_pipe), Some(near_pipe), Some(near_irr_pipe), true) =
            (self.hit.words.pipe(), get4(&self.casc_pipe), self.hit.pipe.get(), self.irr_pipe.get(), self.near_pipe.get(), self.near_irr_pipe.get(), self.schedule.ready())
        else {
            return;
        };
        if !self.lists.ready() {
            return;
        }
        let lod = matches!(self.plan, Plan::Lod);
        // (the GPU is still at the last frame's steps)
        if matches!(&self.plan, Plan::Full(now) if now.is_empty()) {
            return;
        }
        if !lod {
            self.cut(device, queue, enc);
            self.turns.pace.after(queue);
        }
        let factors = if let Plan::Full(now) = &self.plan { self.factors(now) } else { 0 };
        if let Some((v, scan, march)) = self.vis.as_ref().filter(|_| lod || factors > 0).and_then(|v| Some((v, v.scan.0.get()?, v.march.0.get()?))) {
            serial_barrier(enc);
            let begin = |enc: &mut wgpu::CommandEncoder, timer: &mut GpuTimer| {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("light vis"), timestamp_writes: timer.writes("light vis") }).forget_lifetime();
                pass.set_bind_group(0, &self.g0, &[]);
                pass
            };
            // which of the world and mover probes have work, then their marches, then those probes (light_vis.wgsl:
            // shadow factors)
            let mut pass = begin(enc, timer);
            pass.set_pipeline(&scan);
            pass.set_bind_group(1, &v.scan.1, &[]);
            dispatch_1d(&mut pass, self.n_total + self.movers.probes());
            if factors > 0 {
                drop(pass);
                for i in 0..factors {
                    enc.copy_buffer_to_buffer(&v.args, 0, &v.parts, 256 * i as u64, 32);
                }
                for bg in &v.part_bg[..factors as usize] {
                    self.cut(device, queue, enc);
                    let mut pass = begin(enc, timer);
                    pass.set_pipeline(&march);
                    pass.set_bind_group(1, bg, &[]);
                    dispatch_1d(&mut pass, STEP_MARCHES);
                }
                self.cut(device, queue, enc);
                pass = begin(enc, timer);
            }
            pass.set_pipeline(&march);
            for (bg, at) in v.march.1.iter().zip([0, 256]).skip((factors > 0) as usize) {
                pass.set_bind_group(1, bg, &[]);
                pass.dispatch_workgroups_indirect(&v.args, at);
            }
        }
        self.cut(device, queue, enc);
        let casc_b = self.casc_pipe_b.as_ref().filter(|_| self.vis_frame % 2 == 1).and_then(get4);
        let b = if casc_b.is_some() { " B" } else { "" };
        let casc = casc_b.unwrap_or(casc);
        let args = &self.schedule.args;
        // A chunk of the cascades: its trace, its listed seams' marches and their results, the shading of its hits, then its
        // merge, wave by wave (top-down: each reads its parent entries' texels, merged by earlier runs). Its dispatches lie from
        // `first` on: all of it, then its part of each run. (A LOD frame is one chunk, whose dispatches the schedule sized.)
        let cascades = |enc: &mut wgpu::CommandEncoder, timer: &mut GpuTimer, runs: &[(u32, u32)], first: usize| {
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
                    pass.set_bind_group(1, &self.wave_bg, &[((first + j) as u64 * self.disp_stride) as u32]);
                    match name {
                        "march" => pass.dispatch_workgroups_indirect(&self.hit.args, SEAMS),
                        "resolve" => pass.dispatch_workgroups_indirect(&self.hit.args, ENDS),
                        _ if lod => pass.dispatch_workgroups_indirect(args, ARGS * if j == 0 { A_CASC } else { A_MERGE + j as u64 - 1 }),
                        _ => dispatch_1d(&mut pass, runs[j].1 * 64),
                    }
                }
            }
        };
        // the near fields of `rays` / 64 coarse probes of the list, from a chunk's first on (None: those the schedule listed, which fit one)
        let near = |enc: &mut wgpu::CommandEncoder, timer: &mut GpuTimer, rays: Option<u32>, at: u32| {
            serial_barrier(enc);
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("near field"), timestamp_writes: timer.writes("near field") });
            self.hit.start(&mut pass, &words);
            pass.set_pipeline(&near_pipe);
            pass.set_bind_group(0, &self.g0, &[]);
            pass.set_bind_group(1, &self.near_bg, &[at]);
            match rays {
                Some(n) => dispatch_1d(&mut pass, n),
                None => pass.dispatch_workgroups_indirect(args, ARGS * A_NEAR),
            }
            drop(pass);
            self.hit.shade(enc, timer, "near field hits", &shade, &self.g0, &self.hit_bg_near);
        };
        if let Plan::Full(now) = &self.plan {
            if now.start == 0 {
                // (every slot's links are merged from here on)
                enc.clear_buffer(&self.work, 4 * self.sched_at.sched_at as u64, Some(4 * self.n_total as u64));
            }
            for step in &self.steps[now.clone()] {
                match step {
                    Step::Factors => continue,
                    Step::Cascades(runs, first) => cascades(enc, timer, runs, *first),
                    &Step::Near(rays, at) => near(enc, timer, Some(rays), at),
                    &(Step::Irradiance(i, n) | Step::NearIrradiance(i, n)) => {
                        let (pipe, bg, threads) = if matches!(step, Step::Irradiance(..)) { (&irr_pipe, &self.irr_parts[i], n) } else { (&near_irr_pipe, &self.irr_near_parts[i], n * 64) };
                        serial_barrier(enc);
                        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("irradiance"), timestamp_writes: timer.writes("irradiance") });
                        pass.set_pipeline(pipe);
                        pass.set_bind_group(0, &self.g0_irr, &[]);
                        pass.set_bind_group(1, bg, &[]);
                        dispatch_1d(&mut pass, threads);
                    }
                }
                self.cut(device, queue, enc);
            }
            self.turns.ran.store(true, std::sync::atomic::Ordering::Relaxed);
        } else {
            self.schedule.encode(enc, timer);
            cascades(enc, timer, &vec![(0, 0); 1 + self.runs.len()], 0);
            self.cut(device, queue, enc);
            near(enc, timer, None, 0);
            serial_barrier(enc);
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("irradiance"), timestamp_writes: timer.writes("irradiance") });
            // (sized now that the cascades listed the probes that changed)
            self.schedule.after(&mut pass);
            pass.set_bind_group(0, &self.g0_irr, &[]);
            for (i, (pipe, bg)) in [(&irr_pipe, &self.irr_bg_lod), (&near_irr_pipe, &self.irr_bg_near_lod)].into_iter().enumerate() {
                pass.set_pipeline(pipe);
                pass.set_bind_group(1, bg, &[]);
                pass.dispatch_workgroups_indirect(args, ARGS * (A_IRR + i as u64));
            }
        }
        self.movers.encode(enc, timer, &self.g0, &self.g0_irr, &self.hit);
        if let (Plan::Full(now), Some(_)) = (&self.plan, self.turns.under_way.filter(|_| self.lod_wanted)) {
            crate::gpu_util::submit_so_far(device, queue, enc);
            self.turns.pace.sent(queue, Some(now.len()));
        }
    }
}

impl EntriesUniform {
    /// Where the windows lie, and the stacks' selection boxes for this camera.
    fn windows(&mut self, rings: &crate::rings::RingSet, cam: Vec3) {
        for (e, en) in rings.entries.iter().enumerate() {
            let (lo, hi) = rings.lattice(e);
            self.d[e][..3].copy_from_slice(&rings.min(e).to_array());
            self.o[e][..3].copy_from_slice(&en.torus().to_array());
            self.lo[e][..3].copy_from_slice(&lo.to_array());
            self.hi[e][..3].copy_from_slice(&hi.to_array());
            [self.lo[e][3], self.hi[e][3]] = crate::blocks::window(en.org.to_array(), en.dims.to_array());
        }
        (self.ring_lo, self.ring_hi) = ring_edges(&rings.boxes, cam);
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

    /// The light visibility cache is on wherever the static geometry never changes: not for a static SDF that reads
    /// frame.params; a clipmap whose levels follow the camera keeps it.
    #[test]
    fn vis_cache_unless_the_static_sdf_is_animated() {
        let fixed = "fn scene_static(p: vec3f) -> vec2f { return sdf_baked(p); }";
        let moving = "fn scene_static(p: vec3f) -> vec2f { return vec2f(length(p - frame.params[0].xyz) - 1., 0.); }";
        let p = |scene, sdf, fixed| Prelude { scene, sdf, fixed, lights: 0, movers_in_clip: false, mover_fine: false, coats: false, sharp: false, sky: None }.vis_cache();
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
        let p = |scene| Prelude { scene, sdf: "sdf_analytic.wgsl", fixed: true, lights: 0, movers_in_clip: false, mover_fine: false, coats: false, sharp: false, sky: None }.dynamic_animated();
        assert!(!p(still));
        assert!(p(moving));
    }
}
