//! GPU side of the per-mesh fields: the field brick pool and data (group 0, bindings 15-17), mesh-mover poses, and the
//! sparse camera-centred SDF clipmap that rays march (shaders/sdf_clip.wgsl).
//!
//! Clipmap levels L = 0..NL-1: windows of NB³ bricks of 8³ voxels of h_L = h0·2^L, stored toroidally (world brick b
//! at page b mod NB). A level whose window can hold every static instance stays on them; the finer ones follow the
//! camera, re-centred (by whole bricks) when it is more than two bricks off centre. The coarsest level holds them
//! (sdf.rs, `levels_for`), so beyond its window there is nothing. A brick is
//! stored only when some point of it may lie within the band (BAND voxels) of a surface: its page names a slot of
//! the brick pool (9³ voxels: the brick and its neighbours' first layer, so a trilinear read stays in the slot, at 8
//! bits each: the distance over its cap and the material id). Every other page holds the union's distance at the
//! brick's centre, a bound for the whole brick (1-Lipschitz). The pool is a cache of fixed memory (`Clip::fill`):
//! slots go to the coarsest level's bricks first, then to those nearest the view frustum, and a brick without one
//! (not filled yet, or evicted) reads CLIP_UNFILLED, where lookups take the next coarser level.
//! Each level also has a dense grid of the static distance at every fourth voxel (DENSE³ samples over the window,
//! two per brick axis, with no indirection): rays read it with the brick's page, and step on its trilinear read,
//! a bound once its interpolation error is taken off, where that beats the brick's own bound or, for a stored
//! brick, its distances' cap (CAP).
//! Each frame the CPU finds the dirty bricks (those a scrolled window enters, and those within reach of an
//! instance's old or new box when it moved), decides from the instances' CPU fields which need a slot, lists for
//! each the instances that come within the cap of it (BVH over the static instance boxes, plus the movers), and the
//! GPU composites those bricks: per voxel the least distance over the listed instances (clip_composite.wgsl). The
//! cost follows what changed; memory follows the level count and NB.

use bevy::math::{IVec3, Mat3, Vec3};
use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;
use std::sync::Arc;

use crate::field_pool::FieldPool;
use crate::fields::{inv_rigid, world_box, Bvh, FieldLib};
use crate::lod::MovedPose;
use crate::gpu_util::*;
use crate::perf::GpuTimer;
use crate::scenes::{Pose, SceneTime};

/// voxels per level window axis, and bricks
pub const CLIP_N: i32 = 512;
const NB: i32 = CLIP_N / 8;
/// most levels
pub const MAXL: usize = 8;
/// a brick is stored where a point of it may come within BAND voxels of a surface
const BAND: f32 = 2.0;
/// an empty page's slot
const EMPTY: u32 = u32::MAX;
/// set in a page word without a slot (slots stay below LIGHT)
const NO_SLOT: u32 = 1 << 31;
/// set in a static page word whose slot may hold a direct light's id (sdf_clip.wgsl shadow_static_id)
const LIGHT: u32 = 1 << 30;

/// dense samples per level window axis: one every 4 voxels
const DENSE: i32 = CLIP_N / 4;

/// d as f16 bits, its magnitude rounded down (still a bound)
fn f16_bound(d: f32) -> u16 {
    let mut h = half::f16::from_f32(d);
    if h.to_f32().abs() > d.abs() {
        h = half::f16::from_bits(h.to_bits() - 1);
    }
    h.to_bits()
}

/// An empty static page: NO_SLOT and the distance d as f16, its magnitude rounded down.
fn empty_page(d: f32) -> u32 {
    NO_SLOT | f16_bound(d) as u32
}
pub const MAXMV: usize = 32;

/// Mirrors `SdfU` in shaders/fields.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct SdfUniform {
    clip_lv: [[f32; 4]; MAXL],
    clip: [f32; 4],
    /// brick pool: 1 / texels per axis
    clip_pool: [f32; 4],
    /// dense samples: 1 / texels per axis, samples per window axis
    clip_dense: [f32; 4],
    f_off: [i32; 4],
    f_pool: [f32; 4],
    /// mesh movers (at most 8), -, -, 1 if one is a direct light
    mv_n: [u32; 4],
    mv: [[f32; 4]; 5 * MAXMV],
}

/// Mirrors `CompU` in shaders/clip_composite.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CompU {
    lv: [[f32; 4]; MAXL],
    /// -, -, the chunk's jobs, its first job
    pool: [u32; 4],
}

pub struct ClipCfg {
    pub h0: f32,
    pub levels: usize,
    /// mesh movers composited into the clipmap (default) or only evaluated directly
    pub movers_in_clip: bool,
    pub cam0: Vec3,
    /// the static instances' world box
    pub world: (Vec3, Vec3),
    /// the brick cache's memory cap, MB
    pub cap_mb: f32,
}

/// The window of a level of voxel h holding the box `world` (with two bricks to spare on each side), if it can:
/// its origin (world bricks).
fn holding_window(h: f32, world: (Vec3, Vec3)) -> Option<IVec3> {
    let b = 8.0 * h;
    let (lo, hi) = ((world.0 / b).floor().as_ivec3() - 2, (world.1 / b).floor().as_ivec3() + 2);
    // bricks lo ..= hi, centred in [o, o + NB)
    ((hi - lo).max_element() < NB).then(|| (lo + hi + 1 - NB).div_euclid(IVec3::splat(2)))
}

/// Whether a level of voxel h stays on the box `world` (holding it): with level 0 so, the static distance never
/// changes.
pub fn holds_world(h: f32, world: (Vec3, Vec3)) -> bool {
    holding_window(h, world).is_some()
}

/// Levels for voxel h0: up to the first whose window holds the box `world` (at most MAXL).
pub fn levels_for(h0: f32, world: (Vec3, Vec3)) -> usize {
    (1..=MAXL).find(|&nl| holding_window(h0 * 2f32.powi(nl as i32 - 1), world).is_some()).unwrap_or(MAXL)
}

pub struct MeshMover {
    pub field: usize,
    pub inst: usize,
    pub mat: f32,
    /// its surface is a direct light (MoverDef::direct_light)
    pub light: bool,
    pub pose: fn(&SceneTime) -> Pose,
    on: bool,
    key: Option<(Vec3, [f32; 9], bool)>,
    inv: [[f32; 4]; 3],
    bmin: Vec3,
    bmax: Vec3,
    /// its bounds where the clipmap holds it
    at: Option<MovedPose>,
}

impl MeshMover {
    pub fn new(field: usize, inst: usize, mat: f32, light: bool, pose: fn(&SceneTime) -> Pose) -> Self {
        Self { field, inst, mat, light, pose, on: false, key: None, inv: [[0.0; 4]; 3], bmin: Vec3::ZERO, bmax: Vec3::ZERO, at: None }
    }
}

/// Built by sdf.rs, consumed by `FieldGpu::new`.
pub struct FieldsInit {
    pub lib: Arc<FieldLib>,
    pub clip: Option<ClipCfg>,
    pub movers: Vec<MeshMover>,
}

struct Level {
    h: f32,
    /// window origin (world bricks)
    o: Option<IVec3>,
    /// the origin of a window that holds every static instance: the level stays there
    pinned: Option<IVec3>,
    /// per page (toroidal: world brick b at b mod NB, x fastest), the static instances: their pool slot, or NO_SLOT
    /// with their distance at the brick's centre in the low 16 bits (f16, rounded towards zero)
    page: Vec<u32>,
    /// per page, the movers: their pool slot or NO_SLOT
    mpage: Vec<u32>,
    /// per page kind (static, movers), the page layers (z mod NB) written since the last upload, one bit each
    dirty_z: [u64; 2],
    /// the static instances' distance at dense sample j (world, centre (4j + 2)·h) at j mod DENSE (f16 bits, rounded
    /// towards zero); brick b holds samples 2b + {0, 1}³
    dense: Vec<u16>,
    /// per layer of bricks (z from the window's corner), the rectangle of them (x0, y0, x1, y1, from the corner; empty
    /// where x0 ≥ x1) with samples written since the last upload
    dense_dirty: Vec<[i32; 4]>,
    /// per page, the band bricks' static instances (a slot's composite lists them), resident or waiting for a slot
    want: std::collections::HashMap<u32, Want>,
    /// per page, the movers near the brick, resident or waiting for a slot
    mwant: std::collections::HashMap<u32, Want>,
    /// per page, its brick waits in `Clip::pending` to be classified
    pend: Vec<bool>,
}

/// a layer of Level::dense_dirty without samples to upload, and one with all of them
const CLEAN: [i32; 4] = [NB, NB, 0, 0];
const ALL_DIRTY: [i32; 4] = [0, 0, NB, NB];

impl Level {
    /// Dense samples written for brick b of the window: its texels are uploaded with the frame.
    fn dense_written(&mut self, b: IVec3) {
        let p = b - self.o.unwrap();
        let r = &mut self.dense_dirty[p.z as usize];
        *r = [r[0].min(p.x), r[1].min(p.y), r[2].max(p.x + 1), r[3].max(p.y + 1)];
    }

    /// The boxes of bricks (from the window's corner: lowest, one past the highest) that hold the samples written since
    /// the last call: neighbouring layers' rectangles joined where that adds at most half to what is uploaded.
    fn take_dense_dirty(&mut self) -> Vec<(IVec3, IVec3)> {
        let mut out: Vec<(IVec3, IVec3)> = vec![];
        for (z, r) in self.dense_dirty.iter_mut().enumerate() {
            let [x0, y0, x1, y1] = std::mem::replace(r, CLEAN);
            if x0 >= x1 {
                continue;
            }
            let (lo, hi) = (IVec3::new(x0, y0, z as i32), IVec3::new(x1, y1, z as i32 + 1));
            let size = |(lo, hi): (IVec3, IVec3)| (hi - lo).element_product();
            if let Some(b) = out.last_mut().filter(|b| b.1.z == lo.z) {
                let u = (b.0.min(lo), b.1.max(hi));
                if 2 * size(u) <= 3 * (size(*b) + size((lo, hi))) {
                    *b = u;
                    continue;
                }
            }
            out.push((lo, hi));
        }
        out
    }

    /// The dense samples of the bricks lo .. hi (from the window's corner), as the texture lays them out.
    fn dense_texels(&self, lo: IVec3, hi: IVec3) -> Vec<u16> {
        let j0 = 2 * (self.o.unwrap() + lo);
        let n = 2 * (hi - lo);
        let mut out = Vec::with_capacity(n.element_product() as usize);
        // a row is one run of samples, or two where it wraps around
        let x = j0.x.rem_euclid(DENSE);
        let k = n.x.min(DENSE - x) as usize;
        for z in 0..n.z {
            for y in 0..n.y {
                let row = dense_index(IVec3::new(0, j0.y + y, j0.z + z));
                let a = row + x as usize;
                out.extend_from_slice(&self.dense[a..a + k]);
                out.extend_from_slice(&self.dense[row..row + n.x as usize - k]);
            }
        }
        out
    }

    /// The world brick at page e of the window.
    fn brick_at(&self, e: usize) -> IVec3 {
        let o = self.o.unwrap();
        let n = NB as usize;
        let s = IVec3::new((e % n) as i32, (e / n % n) as i32, (e / (n * n)) as i32);
        o + (s - o).rem_euclid(IVec3::splat(NB))
    }

    /// The window holds world brick b.
    fn holds(&self, b: IVec3) -> bool {
        self.o.is_some_and(|o| (b - o).cmpge(IVec3::ZERO).all() && (b - o).cmplt(IVec3::splat(NB)).all())
    }
}

/// A brick that needs a slot: its world brick, the instances its composite lists, and whether one may be a direct light.
struct Want {
    b: IVec3,
    list: Vec<i32>,
    light: bool,
}

/// The view the cache ranks bricks by (FieldGpu::prepare): the eye and the outward unit normals and offsets of the
/// frustum's side planes and of the plane through the eye facing back (n · p + d > 0 outside); none: the eye alone.
#[derive(Clone, Copy, PartialEq)]
pub struct ClipView {
    pub eye: Vec3,
    pub planes: Option<[(Vec3, f32); 5]>,
}

impl ClipView {
    /// The camera's view: eye, forward, right and up (unit), the tangent of half the vertical field of view, and the
    /// aspect ratio (width over height).
    pub fn frustum(eye: Vec3, fw: Vec3, rt: Vec3, up: Vec3, tan_h: f32, aspect: f32) -> Self {
        let tan_w = tan_h * aspect;
        // a side plane through the eye: outward normal from the edge direction pair
        let side = |n: Vec3| {
            let n = n.normalize();
            (n, -n.dot(eye))
        };
        let planes = [
            side(rt - fw * tan_w),
            side(-rt - fw * tan_w),
            side(up - fw * tan_h),
            side(-up - fw * tan_h),
            side(-fw),
        ];
        Self { eye, planes: Some(planes) }
    }
}

/// A brick's place in the cache's order within its level: from the view frustum to its centre c, less r (0 inside).
fn score(v: &ClipView, c: Vec3, r: f32) -> f32 {
    let d = match &v.planes {
        Some(ps) => ps.iter().map(|(n, d)| n.dot(c) + d).fold(f32::MIN, f32::max),
        None => (c - v.eye).length(),
    };
    (d - r).max(0.0)
}

/// A brick a scroll took in, waiting for the frame's budget: coarse levels first, each level's bricks nearest the
/// camera (when they entered) first.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct Pending {
    li: usize,
    near: std::cmp::Reverse<u32>,
    b: [i32; 3],
}

/// What a dirty brick needs: a slot with these instances listed, or none (the centre's distance).
enum Brick {
    Empty(f32),
    /// the instances, whether one of them may be a direct light
    Band(Vec<i32>, bool),
}

/// A dirty brick's static part: what it needs, and its 8 dense samples (x fastest).
type Static = (Brick, [f32; 8]);

struct Clip {
    levels: Vec<Level>,
    bvh: Bvh,
    statics: Vec<usize>,
    /// per instance: one of its field's materials may be a direct light
    light: Vec<bool>,
    page_tex: wgpu::Texture,
    page_view: wgpu::TextureView,
    /// the levels' dense samples: R16Float, DENSE² × DENSE per level, level L's window at z = DENSE·L, laid out from
    /// the window's corner (not toroidally) so that trilinear reads filter in hardware
    dense_tex: wgpu::Texture,
    dense_view: wgpu::TextureView,
    /// brick pool (RG8Unorm, POOL_XY² slots a layer of 9 texels)
    pool: (wgpu::Texture, wgpu::TextureView),
    /// slots allocated: the pool's size, the cap's at the start (FieldGpu::set_cap_mb)
    slots: u32,
    /// slots in use at most: the cap
    cap: u32,
    /// per slot, its brick (owner_word) or NO_OWNER, and that brick's world brick
    owner: Vec<u32>,
    slot_b: Vec<IVec3>,
    /// the view of the last fill, whether something changed since (Clip::fill), and the bricks it left waiting
    fill_view: Option<ClipView>,
    fill_stale: bool,
    n_waiting: usize,
    /// free slots below the cap
    free: Vec<u32>,
    /// the composite's output: a chunk of jobs' texels, copied into their slots (clip_composite.wgsl)
    stage: wgpu::Buffer,
    pipe: Pipe<wgpu::ComputePipeline>,
    g0: wgpu::BindGroup,
    l1: wgpu::BindGroupLayout,
    comp_u: wgpu::Buffer,
    jobs_buf: wgpu::Buffer,
    list_buf: wgpu::Buffer,
    g1: Option<wgpu::BindGroup>,
    movers_in_clip: bool,
    /// this frame's composite jobs: (world brick, level), (slot, list offset, count, 0)
    jobs: Vec<[i32; 8]>,
    lists: Vec<i32>,
    /// evictions since the last report
    evicted: usize,
    /// per level and page: its index in this frame's dirty list (u32::MAX: none)
    marks: Vec<u32>,
    /// update cost since the last report: frames, CPU ms (sum, max), bricks dirty, bricks composited
    stats: (u32, f64, f64, usize, usize),
    /// the slowest frame's CPU ms per step since the last report (PHASES)
    slowest: [f64; 7],
    /// env CLIP_STATS: report it and the averages (`stats`)
    print_stats: bool,
    /// empty bricks whose dense samples are still bounds from their centre, refined a budget a frame (Rough)
    rough: std::collections::BinaryHeap<Rough>,
    /// bricks scrolls took in, classified a budget a frame (prepare); an entry counts while its level's `pend` marks
    /// its page and the window holds it, others (taken out again, or listed twice) are passed by, and the queue is
    /// rebuilt in the current view's order when they outnumber the bricks waiting
    pending: std::collections::BinaryHeap<Pending>,
    /// the pages `pend` marks
    n_pend: usize,
}

pub struct FieldGpu {
    pub u: wgpu::Buffer,
    pub pool_view: wgpu::TextureView,
    pub data: wgpu::Buffer,
    uni: SdfUniform,
    lib: Option<Arc<FieldLib>>,
    inst_data: Vec<[f32; 4]>,
    /// the fields' pages on the GPU (field_pool.rs)
    fpool: Option<FieldPool>,
    movers: Vec<MeshMover>,
    clip: Option<Clip>,
    pub last: String,
    /// the movers that moved this frame (prepare): per mover its bounds at the last frame's pose and at this frame's
    /// (where it turned on or off, at the pose it has)
    pub moved: Vec<MovedPose>,
}

/// A mover's bounds at a pose (rigid: rotation `rot`, then translation `pos`): its bounding sphere and its box.
fn moved_pose(f: &crate::fields::Field, rot: Mat3, pos: Vec3) -> MovedPose {
    MovedPose {
        c: (rot * f.ctr + pos).to_array(),
        r: f.rad,
        bc: (rot * (0.5 * (f.lo + f.hi)) + pos).to_array(),
        ax: [rot.x_axis.to_array(), rot.y_axis.to_array(), rot.z_axis.to_array()],
        h: (0.5 * (f.hi - f.lo)).to_array(),
    }
}

fn rot_key(r: Mat3) -> [f32; 9] {
    r.to_cols_array()
}

impl FieldGpu {
    /// `samp` = group-0 sampler (binding 7); `lights`: which static material ids are direct lights (solver.rs
    /// static_lights; ids past it count as lights, and an id 0 that is one flags every brick). Without fields: 1×1
    /// dummies.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, init: Option<FieldsInit>, samp: &wgpu::Sampler, lights: &[bool]) -> Self {
        use wgpu::util::DeviceExt;
        let mut uni = SdfUniform::zeroed();
        let Some(init) = init else {
            let pool = device.create_texture_with_data(
                queue,
                &tex3d_desc("field bricks", [1, 1, 1], wgpu::TextureFormat::Rg8Unorm, wgpu::TextureUsages::empty()),
                Default::default(),
                &[0, 0],
            );
            return Self {
                u: uniform_init(device, "sdf u", &uni),
                pool_view: pool.create_view(&Default::default()),
                data: storage_init(device, "field data", &[[0f32; 4]]),
                uni,
                lib: None,
                inst_data: vec![],
                fpool: None,
                movers: vec![],
                clip: None,
                last: String::new(),
                moved: vec![],
            };
        };
        let lib = init.lib;
        let size = FieldPool::size(&lib);
        let g = lib.gpu_data(size.1);
        let data = storage_init(device, "field data", &g.data);
        uni.f_off = g.off;
        let fpool = FieldPool::new(device, &lib, size, g.dir, g.blocks, &mut uni.f_off, &mut uni.f_pool);
        assert!(init.movers.len() <= 8, "more than 8 mesh movers (fields.wgsl sdf_mesh_movers)");
        uni.mv_n = [init.movers.len() as u32, 0, 0, init.movers.iter().any(|m| m.light) as u32];
        let u = uniform_init(device, "sdf u", &uni);
        let pool_view = fpool.view.clone();
        let n_inst = lib.instances.len();
        let inst_data = g.data[..4 * n_inst].to_vec();
        let mut s = Self {
            u,
            pool_view,
            data,
            uni,
            lib: None,
            inst_data,
            fpool: Some(fpool),
            movers: init.movers,
            clip: None,
            last: String::new(),
            moved: vec![],
        };
        // the pages that stay resident (the movers' fields, every field's coarsest level; all when they fit)
        s.fpool.as_mut().unwrap().upload(queue, &lib, &s.data);
        if let Some(cfg) = init.clip {
            let nl = cfg.levels.min(MAXL);
            // the static pages of levels 0..nl, then the movers'
            let page_tex = device.create_texture(&tex3d_desc("clip pages", [NB as u32, NB as u32, (2 * NB as usize * nl) as u32], wgpu::TextureFormat::R32Uint, wgpu::TextureUsages::empty()));
            let dense_tex = device.create_texture(&tex3d_desc("clip dense", [DENSE as u32, DENSE as u32, (DENSE as usize * nl) as u32], wgpu::TextureFormat::R16Float, wgpu::TextureUsages::empty()));
            let l0 = layout(
                device,
                "clip composite g0",
                &[sampler_entry(7), uniform_entry(15), tex3d_entry(16, wgpu::TextureSampleType::Float { filterable: true }), storage_entry(17, true)],
            );
            let l1 = layout(
                device,
                "clip composite g1",
                &[
                    dyn_uniform_entry(0, std::mem::size_of::<CompU>() as u64),
                    storage_entry(1, true),
                    storage_entry(2, true),
                    storage_entry(3, false),
                ],
            );
            let pipe = compute_pipeline(device, "clip composite", || format!("{}\n{}", src("fields.wgsl"), src("clip_composite.wgsl")), &[&l0, &l1]);
            let g0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("clip composite g0"),
                layout: &l0,
                entries: &[
                    wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::Sampler(samp) },
                    wgpu::BindGroupEntry { binding: 15, resource: s.u.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 16, resource: wgpu::BindingResource::TextureView(&s.pool_view) },
                    wgpu::BindGroupEntry { binding: 17, resource: s.data.as_entire_binding() },
                ],
            });
            let statics: Vec<usize> = (0..lib.instances.len()).filter(|&i| !lib.instances[i].dynamic).collect();
            let bvh = Bvh::new(statics.iter().map(|&i| (lib.instances[i].box_min, lib.instances[i].box_max)).collect());
            let levels = (0..nl)
                .map(|l| Level {
                    h: cfg.h0 * 2f32.powi(l as i32),
                    o: None,
                    pinned: holding_window(cfg.h0 * 2f32.powi(l as i32), cfg.world),
                    page: vec![CLIP_UNFILLED; (NB * NB * NB) as usize],
                    mpage: vec![EMPTY; (NB * NB * NB) as usize],
                    dirty_z: [u64::MAX; 2],
                    dense: vec![0; (DENSE * DENSE * DENSE) as usize],
                    dense_dirty: vec![ALL_DIRTY; NB as usize],
                    want: Default::default(),
                    mwant: Default::default(),
                    pend: vec![false; (NB * NB * NB) as usize],
                })
                .collect();
            s.uni.clip = [nl as f32, NB as f32, 0.0, CAP];
            s.uni.clip_dense = [1.0 / DENSE as f32, 1.0 / DENSE as f32, 1.0 / (DENSE as usize * nl) as f32, DENSE as f32];
            // the pool: the cap's slots in whole layers of POOL_XY² (at most the 3D texture's depth)
            let lim = device.limits().max_texture_dimension_3d;
            let slots = cap_slots(cfg.cap_mb).div_ceil(POOL_XY * POOL_XY).clamp(1, lim / 9) * POOL_XY * POOL_XY;
            let pool_tex = device.create_texture(&tex3d_desc("clip brick pool", [9 * POOL_XY, 9 * POOL_XY, 9 * slots / (POOL_XY * POOL_XY)], wgpu::TextureFormat::Rg8Unorm, wgpu::TextureUsages::empty()));
            let pool_view = pool_tex.create_view(&Default::default());
            let t = [9 * POOL_XY, 9 * POOL_XY, 9 * slots / (POOL_XY * POOL_XY)].map(|v| 1.0 / v as f32);
            s.uni.clip_pool = [t[0], t[1], t[2], 0.0];
            let cap = cap_slots(cfg.cap_mb).min(slots);
            s.clip = Some(Clip {
                levels,
                bvh,
                statics,
                light: lib.instances.iter().map(|i| lights.first() != Some(&false) || lib.mats(i.field).iter().any(|&m| lights.get(m as usize) != Some(&false))).collect(),
                page_view: page_tex.create_view(&Default::default()),
                page_tex,
                dense_view: dense_tex.create_view(&Default::default()),
                dense_tex,
                pool: (pool_tex, pool_view),
                slots,
                cap,
                owner: vec![NO_OWNER; slots as usize],
                slot_b: vec![IVec3::ZERO; slots as usize],
                fill_view: None,
                fill_stale: true,
                n_waiting: 0,
                free: (0..cap).rev().collect(),
                stage: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("clip stage"),
                    size: (CHUNK_JOBS / STAGE_LANES) as u64 * STAGE_GROUP,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }),
                pipe,
                g0,
                l1,
                comp_u: comp_u_buffer(device, 1),
                jobs_buf: storage_zeroed(device, "clip jobs", 32),
                list_buf: storage_zeroed(device, "clip lists", 16),
                g1: None,
                movers_in_clip: cfg.movers_in_clip,
                jobs: vec![],
                lists: vec![],
                evicted: 0,
                marks: vec![u32::MAX; (NB * NB * NB) as usize * nl],
                stats: (0, 0.0, 0.0, 0, 0),
                slowest: [0.0; 7],
                print_stats: std::env::var_os("CLIP_STATS").is_some(),
                rough: Default::default(),
                pending: Default::default(),
                n_pend: 0,
            });
            s.lib = Some(lib);
            // initial poses and every brick around the start camera
            let budget = (!crate::render::HEADLESS.load(std::sync::atomic::Ordering::Relaxed)).then_some(0.0);
            s.prepare(device, queue, &SceneTime { time_ms: 0.0, light_on: true, poses: vec![], joints: vec![] }, ClipView { eye: cfg.cam0, planes: None }, true, budget);
            let (pages, used, cap) = s.clip_mem_mb().unwrap();
            println!("SDF clipmap memory: page table {pages:.1} MB, brick pool {used:.1} of {cap:.1} MB in use ({})", s.last);
            println!("{}; CPU {:.1} MB of pages decoded", s.fpool.as_ref().unwrap().report(), s.lib.as_ref().unwrap().cache_bytes() as f32 / 1048576.0);
        } else {
            s.lib = Some(lib);
        }
        s
    }

    pub fn has_clip(&self) -> bool {
        self.clip.is_some()
    }

    /// Per frame, before the solver: mesh-mover poses; the clipmap's window scrolls, the bricks to recomposite, and the
    /// brick cache's slots (`fill`, ranked by `view`). `budget_us`: the frame's CPU budget for the clipmap
    /// (solver::FRAME_CPU_MS, at nominal costs): the bricks scrolls took in first (CLASSIFY_US each, unfilled until
    /// then: the coarser levels answer there), then the rough dense samples' refinement (REFINE_US each, REFINE_SHARE of
    /// the budget at most), and at most
    /// FILL_PER_FRAME slots filled. None: every brick on the frame it enters, every fill's dense samples refined at
    /// once (fills classify rough only on the first), every slot the cap allows filled.
    pub fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, t: &SceneTime, view: ClipView, force: bool, budget_us: Option<f64>) {
        let Some(lib) = self.lib.clone() else { return };
        let cam = view.eye;
        // mesh movers -> instances (+ the direct-evaluation uniform block); moved movers' old and new bounds
        let mut moved: Vec<MovedPose> = vec![];
        let mut moved_any = false;
        self.moved.clear();
        // MOVED_NOW=0: report no motion (A/B): the probes, shadow factors and near field it updates at once then
        // catch up through their change detection and history as they would for a still object
        let track = std::env::var("MOVED_NOW").map_or(true, |v| v != "0");
        for (k, mv) in self.movers.iter_mut().enumerate() {
            let p = (mv.pose)(t);
            let key = (p.pos, rot_key(p.rot), p.on);
            let f = &lib.fields[mv.field];
            let (c, r) = (f.ctr, f.rad);
            // how far any point of the mover moved since the last frame (0: it didn't): its sphere centre's step plus
            // the rotation's change at the sphere's radius (Frobenius norm of the difference, at least the spectral)
            let mut disp = 0.0;
            if mv.key != Some(key) {
                match mv.key {
                    _ if !track => {}
                    Some((pos0, rot0, on0)) if on0 || p.on => {
                        let rot0 = Mat3::from_cols_array(&rot0);
                        let (wc, wc0) = (p.rot * c + p.pos, rot0 * c + pos0);
                        let dr = (p.rot - rot0).to_cols_array().iter().map(|x| x * x).sum::<f32>().sqrt();
                        disp = if on0 && p.on { (wc - wc0).length() + r * dr } else { f32::MIN_POSITIVE };
                        if on0 {
                            self.moved.push(moved_pose(f, rot0, pos0));
                        }
                        if p.on {
                            self.moved.push(moved_pose(f, p.rot, p.pos));
                        }
                    }
                    _ if p.on => {
                        disp = f32::MIN_POSITIVE;
                        self.moved.push(moved_pose(f, p.rot, p.pos));
                    }
                    _ => {}
                }
                // the clipmap recomposites around a mover's old and new bounds
                moved.extend(mv.at.filter(|_| mv.on));
                let at = moved_pose(f, p.rot, p.pos);
                if p.on {
                    moved.push(at);
                }
                mv.at = Some(at);
                mv.inv = inv_rigid(p.rot, p.pos);
                (mv.bmin, mv.bmax) = world_box(p.rot, p.pos, f.lo, f.hi);
                mv.on = p.on;
                mv.key = Some(key);
                moved_any = true;
                let d = [mv.inv[0], mv.inv[1], mv.inv[2], [mv.field as f32, 1.0, 0.0, 0.0]];
                self.inst_data[4 * mv.inst..4 * mv.inst + 4].copy_from_slice(&d);
            }
            let wc = p.rot * c + p.pos;
            self.uni.mv[5 * k] = mv.inv[0];
            self.uni.mv[5 * k + 1] = mv.inv[1];
            self.uni.mv[5 * k + 2] = mv.inv[2];
            self.uni.mv[5 * k + 3] = [wc.x, wc.y, wc.z, if mv.on { r } else { -1.0 }];
            self.uni.mv[5 * k + 4] = [mv.field as f32, mv.mat, mv.light as u32 as f32, disp];
        }
        if moved_any {
            queue.write_buffer(&self.data, 0, bytemuck::cast_slice(&self.inst_data));
        }
        if let Some(clip) = self.clip.as_mut() {
            let t0 = bevy::platform::time::Instant::now();
            // the movers in the clipmap
            let rigid: Vec<Rigid> = if clip.movers_in_clip {
                (0..self.movers.len())
                    .filter(|&k| self.movers[k].on)
                    .filter_map(|k| Some(Rigid { inst: self.movers[k].inst, at: self.movers[k].at? }))
                    .collect()
            } else {
                vec![]
            };
            if !clip.movers_in_clip {
                moved.clear();
            }
            let mut ph = [0.0f64; 7];
            let mut lap = bevy::platform::time::Instant::now();
            let mut mark = |ph: &mut [f64; 7], k: usize| {
                let t = bevy::platform::time::Instant::now();
                ph[k] += (t - lap).as_secs_f64() * 1e3;
                lap = t;
            };
            let mut dirty = clip.dirty_bricks(cam, &moved, force);
            // the first fill, and with a budget every fill, leaves the empty bricks far from the surface with rough dense
            // samples (classify), refined over the next frames
            if force {
                clip.rough.clear();
                clip.pending.clear();
                clip.n_pend = 0;
                for lv in clip.levels.iter_mut() {
                    lv.pend.fill(false);
                }
            }
            // a brick a window takes in (every brick when `force`) drops the brick it replaces at once: its slots are
            // freed, and until it is filled its pages read CLIP_UNFILLED (the next coarser level answers) and its dense
            // samples 0 (a read beside it, interpolating them, bounds the distance by less)
            for d in dirty.iter().filter(|d| d.stat) {
                clip.clear_brick(d.li, d.b);
            }
            mark(&mut ph, 0);
            let nl = clip.levels.len();
            let mut us_left = budget_us.unwrap_or(0.0);
            if budget_us.is_some() && !force {
                // the bricks a scroll took in (their static part: only those are) wait their turn, but the coarsest
                // level's (its fallback is no finer level's); movers' now
                let (now, later): (Vec<Dirty>, Vec<Dirty>) = dirty.into_iter().partition(|d| !d.stat || d.li == nl - 1);
                for d in later {
                    let lv = &mut clip.levels[d.li];
                    let e = page_index(d.b);
                    if !std::mem::replace(&mut lv.pend[e], true) {
                        clip.n_pend += 1;
                    }
                    let s = score(&view, brick_centre(d.b, lv.h), 4.0 * 3f32.sqrt() * lv.h);
                    clip.pending.push(Pending { li: d.li, near: std::cmp::Reverse(s.to_bits()), b: d.b.to_array() });
                }
                if clip.pending.len() > 2 * clip.n_pend + 4096 {
                    clip.rebuild_pending(&view);
                }
                dirty = now;
                let mut listed: std::collections::HashSet<(usize, IVec3)> = dirty.iter().map(|d| (d.li, d.b)).collect();
                let n = (us_left / CLASSIFY_US) as usize;
                let mut taken = 0;
                while taken < n {
                    let Some(p) = clip.pending.pop() else { break };
                    let b = IVec3::from_array(p.b);
                    let lv = &mut clip.levels[p.li];
                    let e = page_index(b);
                    if !lv.holds(b) || !std::mem::replace(&mut lv.pend[e], false) {
                        continue;
                    }
                    clip.n_pend -= 1;
                    taken += 1;
                    if !listed.insert((p.li, b)) {
                        dirty.iter_mut().find(|d| d.li == p.li && d.b == b).unwrap().stat = true;
                    } else {
                        dirty.push(Dirty { li: p.li, b, stat: true });
                    }
                }
                us_left -= taken as f64 * CLASSIFY_US;
            }
            mark(&mut ph, 1);
            // (a brick whose movers alone changed is a few box tests: not worth waking threads for)
            let class = |d: &Dirty| clip.classify(&lib, &rigid, d, force || budget_us.is_some());
            let classes: Vec<_> = if dirty.iter().any(|d| d.stat) { dirty.par_iter().map(class).collect() } else { dirty.iter().map(class).collect() };
            let n_dirty = dirty.len();
            for (d, (stat, movers, rough)) in dirty.into_iter().zip(classes) {
                if let Some(k) = rough {
                    let s = score(&view, brick_centre(d.b, clip.levels[d.li].h), 0.0);
                    let layer = (d.b.z - (view.eye.z / (8.0 * clip.levels[d.li].h)).floor() as i32).abs();
                    clip.rough.push(Rough { li: d.li, layer: std::cmp::Reverse(layer), near: std::cmp::Reverse(s.to_bits()), b: d.b.to_array(), k });
                }
                let e = page_index(d.b) as u32;
                if let Some((brick, ds)) = stat {
                    let lv = &mut clip.levels[d.li];
                    for (k, v) in ds.into_iter().enumerate() {
                        let j = 2 * d.b + IVec3::new(k as i32 & 1, (k as i32 >> 1) & 1, k as i32 >> 2);
                        lv.dense[dense_index(j)] = f16_bound(v);
                    }
                    lv.dense_written(d.b);
                    match brick {
                        Brick::Empty(dc) => clip.set_word(d.li, 0, e, empty_page(dc)),
                        // a band brick waits for a slot (fill)
                        Brick::Band(list, light) => {
                            clip.levels[d.li].want.insert(e, Want { b: d.b, list, light });
                            clip.fill_stale = true;
                        }
                    }
                }
                // the movers: a resident brick is recomposited in its slot, one without movers near drops its slot,
                // others wait for one
                let w = clip.levels[d.li].mpage[e as usize];
                if movers.is_empty() {
                    clip.levels[d.li].mwant.remove(&e);
                    if w & NO_SLOT == 0 {
                        clip.release(w);
                    }
                    clip.set_word(d.li, 1, e, EMPTY);
                } else {
                    if w & NO_SLOT == 0 {
                        clip.job(d.li, d.b, w, &movers);
                    } else {
                        clip.set_word(d.li, 1, e, CLIP_UNFILLED);
                    }
                    clip.levels[d.li].mwant.insert(e, Want { b: d.b, list: movers, light: false });
                    clip.fill_stale = true;
                }
            }
            mark(&mut ph, 2);
            // the cache: slots to the waiting bricks, coarsest level first, then nearest the view
            let (n_band, waiting) = clip.fill(&view, if budget_us.is_some() && !force { FILL_PER_FRAME } else { usize::MAX });
            mark(&mut ph, 3);
            let mut refined = String::new();
            // without a budget (scripted runs: shots, gates, timings) they are refined at once, so their frames are the
            // same on any machine; with one, `budget` bricks a frame from the next frame on (Rough's order)
            match budget_us {
                None if !clip.rough.is_empty() => {
                    let t1 = bevy::platform::time::Instant::now();
                    let n = clip.rough.len();
                    clip.refine(&lib, usize::MAX);
                    refined = format!(" ({n} bricks' rough dense samples refined in {:.0} ms)", t1.elapsed().as_secs_f64() * 1e3);
                }
                Some(us) if !force => clip.refine(&lib, (us_left.clamp(0.0, REFINE_SHARE * us) / REFINE_US) as usize),
                _ => {}
            }
            mark(&mut ph, 4);
            for (li, lv) in clip.levels.iter_mut().enumerate() {
                let o = lv.o.unwrap();
                self.uni.clip_lv[li] = [lv.h, 8.0 * o.x as f32, 8.0 * o.y as f32, 8.0 * o.z as f32];
                for (lo, hi) in lv.take_dense_dirty() {
                    let (at, n) = ((2 * lo).as_uvec3(), (2 * (hi - lo)).as_uvec3());
                    queue.write_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: &clip.dense_tex,
                            mip_level: 0,
                            origin: wgpu::Origin3d { x: at.x, y: at.y, z: li as u32 * DENSE as u32 + at.z },
                            aspect: wgpu::TextureAspect::All,
                        },
                        bytemuck::cast_slice(&lv.dense_texels(lo, hi)),
                        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(2 * n.x), rows_per_image: Some(n.y) },
                        wgpu::Extent3d { width: n.x, height: n.y, depth_or_array_layers: n.z },
                    );
                }
                // the runs of written layers
                for (k, z, words) in [(0, li, &lv.page), (1, nl + li, &lv.mpage)] {
                    let mut bits = std::mem::take(&mut lv.dirty_z[k]);
                    while bits != 0 {
                        let z0 = bits.trailing_zeros();
                        let n = (bits >> z0).trailing_ones();
                        bits &= !(((1u128 << (z0 + n)) - 1) as u64);
                        let layer = (NB * NB) as usize;
                        queue.write_texture(
                            wgpu::TexelCopyTextureInfo {
                                texture: &clip.page_tex,
                                mip_level: 0,
                                origin: wgpu::Origin3d { x: 0, y: 0, z: (z as i32 * NB) as u32 + z0 },
                                aspect: wgpu::TextureAspect::All,
                            },
                            bytemuck::cast_slice(&words[z0 as usize * layer..(z0 + n) as usize * layer]),
                            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * NB as u32), rows_per_image: Some(NB as u32) },
                            wgpu::Extent3d { width: NB as u32, height: NB as u32, depth_or_array_layers: n },
                        );
                    }
                }
            }
            mark(&mut ph, 5);
            if !clip.jobs.is_empty() {
                // the field pages the jobs read: per listed instance, from the job's level (fields.wgsl field_d's mip)
                if let Some(fp) = self.fpool.as_mut() {
                    for j in &clip.jobs {
                        let (li, h) = (j[3] as usize, clip.levels[j[3] as usize].h);
                        let b = IVec3::new(j[0], j[1], j[2]).as_vec3();
                        let (lo, hi) = ((b * 8.0 + 0.5) * h, (b * 8.0 + 8.5) * h);
                        for &i in &clip.lists[j[5] as usize..(j[5] + j[6]) as usize] {
                            fp.require(&lib, i as usize, lo, hi, li);
                        }
                    }
                    fp.upload(queue, &lib, &self.data);
                }
                clip.upload_jobs(device, queue);
            }
            mark(&mut ph, 6);
            let used = clip.cap as usize - clip.free.len();
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            let over = format!(" of {} ({waiting} bricks waiting for one, {} pending)", clip.cap, clip.pending.len());
            let rough = if force && refined.is_empty() { format!(", {} with rough dense samples", clip.rough.len()) } else { String::new() };
            self.last = format!("{n_dirty} bricks dirty, {n_band} slots filled{rough}, {used} slots in use{over}, cpu {ms:.1} ms{refined}");
            // env CLIP_STATS: every STATS_FRAMES frames, the update's average cost (a line written takes a frame milliseconds)
            if !force && clip.print_stats {
                if ms > clip.stats.2 {
                    clip.slowest = ph;
                }
                let st = &mut clip.stats;
                *st = (st.0 + 1, st.1 + ms, st.2.max(ms), st.3 + n_dirty, st.4 + n_band);
                if st.0 == STATS_FRAMES {
                    let n = st.0 as f64;
                    println!(
                        "SDF clipmap updates: {} frames, cpu {:.2} ms avg ({:.2} max: {}), {:.0} bricks dirty and {:.0} slots filled a frame, {} evicted, {used} slots in use{over}",
                        st.0,
                        st.1 / n,
                        st.2,
                        PHASES.iter().zip(clip.slowest).map(|(p, v)| format!("{p} {v:.1}")).collect::<Vec<_>>().join(", "),
                        st.3 as f64 / n,
                        st.4 as f64 / n,
                        clip.evicted
                    );
                    *st = (0, 0.0, 0.0, 0, 0);
                    clip.evicted = 0;
                }
            }
        }
        queue.write_buffer(&self.u, 0, bytemuck::bytes_of(&self.uni));
    }

    /// Composite this frame's slots (before the solver): per chunk of CHUNK_JOBS jobs, the composite into the staging
    /// buffer, then each job's copy into its slot.
    pub fn encode(&mut self, enc: &mut wgpu::CommandEncoder, timer: &mut GpuTimer) {
        let Some(clip) = self.clip.as_mut() else { return };
        let (false, Some(pipe), Some(g1)) = (clip.jobs.is_empty(), clip.pipe.get(), clip.g1.as_ref()) else { return };
        for (c, chunk) in clip.jobs.chunks(CHUNK_JOBS as usize).enumerate() {
            serial_barrier(enc);
            let tw = if c == 0 { timer.writes("sdf update") } else { None };
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("sdf update"), timestamp_writes: tw });
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &clip.g0, &[]);
            pass.set_bind_group(1, g1, &[(c as u64 * COMP_U_STRIDE) as u32]);
            let n = chunk.len() as u32;
            pass.dispatch_workgroups(n.min(MAX_WG), n.div_ceil(MAX_WG), 1);
            drop(pass);
            for (j, job) in chunk.iter().enumerate() {
                let s = job[4] as u32;
                let j = j as u64;
                enc.copy_buffer_to_texture(
                    wgpu::TexelCopyBufferInfo {
                        buffer: &clip.stage,
                        layout: wgpu::TexelCopyBufferLayout { offset: j / STAGE_LANES as u64 * STAGE_GROUP + j % STAGE_LANES as u64 * 20, bytes_per_row: Some(256), rows_per_image: Some(9) },
                    },
                    wgpu::TexelCopyTextureInfo {
                        texture: &clip.pool.0,
                        mip_level: 0,
                        origin: wgpu::Origin3d { x: 9 * (s % POOL_XY), y: 9 * (s / POOL_XY % POOL_XY), z: 9 * (s / (POOL_XY * POOL_XY)) },
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::Extent3d { width: 9, height: 9, depth_or_array_layers: 9 },
                );
            }
        }
        clip.jobs.clear();
        clip.lists.clear();
    }

    /// group 0 bindings 5, 6 and 12 in clipmap mode: the brick pool, the page table and the dense samples
    pub fn clip_views(&self) -> Option<(wgpu::TextureView, wgpu::TextureView, wgpu::TextureView)> {
        let c = self.clip.as_ref()?;
        Some((c.pool.1.clone(), c.page_view.clone(), c.dense_view.clone()))
    }

    /// (page table and dense samples, brick pool in use, the cap) MB
    pub fn clip_mem_mb(&self) -> Option<(f32, f32, f32)> {
        let c = self.clip.as_ref()?;
        let mb = 1.0 / 1048576.0;
        let fixed = c.levels.len() * (c.levels[0].page.len() * 8 + c.levels[0].dense.len() * 2);
        Some((fixed as f32 * mb, ((c.cap as usize - c.free.len()) * BRICK_BYTES) as f32 * mb, (c.cap as usize * BRICK_BYTES) as f32 * mb))
    }

    /// The brick cache's memory cap, MB: at most the pool allocated at the start (ClipCfg::cap_mb). Lowering it
    /// evicts bricks (Clip::fill's order); raising it lets more fill.
    pub fn set_cap_mb(&mut self, mb: f32) {
        let Some(c) = self.clip.as_mut() else { return };
        let cap = cap_slots(mb).min(c.slots);
        if cap != c.cap {
            c.set_cap(cap);
        }
    }
}

/// frames between update-cost reports
const STATS_FRAMES: u32 = 240;
/// the update's steps, timed apart in the report: scroll (dirty_bricks, clear_brick), the pending queue, classify (and
/// applying the classes), the cache fill, refine, the dense and page uploads, the composite jobs' field pages and upload
const PHASES: [&str; 7] = ["scroll", "queue", "classify", "fill", "refine", "upload", "jobs"];
/// workgroups along a dispatch axis (WebGPU's maxComputeWorkgroupsPerDimension)
const MAX_WG: u32 = 65535;
/// pool slots along x and y (sdf_clip.wgsl clip_slot)
const POOL_XY: u32 = 64;
/// a slot's bytes (9³ RG8Unorm texels)
const BRICK_BYTES: usize = 9 * 9 * 9 * 2;
/// the brick cache's memory cap by default, MB (`--clip-mb`, setting clipMB)
pub const CLIP_MB: f32 = 128.0;
/// The slots a cap of mb MB holds.
fn cap_slots(mb: f32) -> u32 {
    (mb.max(0.0) as f64 * 1048576.0 / BRICK_BYTES as f64) as u32
}
/// a slot's owner word: level << 28 | kind (0 static, 1 movers) << 27 | page; none
const NO_OWNER: u32 = u32::MAX;
fn owner_word(li: usize, kind: u32, e: u32) -> u32 {
    (li as u32) << 28 | kind << 27 | e
}
/// a page word without a slot yet: the next coarser level answers (sdf_clip.wgsl CLIP_UNFILLED)
const CLIP_UNFILLED: u32 = NO_SLOT | 0x7fff;
/// slots filled a frame at most with a budget
const FILL_PER_FRAME: usize = 4096;
/// jobs a composite dispatch writes into the staging buffer (a multiple of STAGE_LANES)
const CHUNK_JOBS: u32 = 1200;
/// jobs side by side in the staging buffer's 256-byte rows (20 bytes each: clip_composite.wgsl STAGE_LANES)
const STAGE_LANES: u32 = 12;
/// a group of STAGE_LANES jobs' bytes in the staging buffer: 81 rows of 256
const STAGE_GROUP: u64 = 81 * 256;
/// the composite uniforms' stride (dynamic offsets: WebGPU's minUniformBufferOffsetAlignment)
const COMP_U_STRIDE: u64 = 256;
/// composited distances are clamped to CAP voxels (at least the band plus a brick's half diagonal), so the instances
/// listed for a brick are those within CAP voxels of it; a moved mover dirties the bricks within CAP voxels of its
/// old and new bounds (pose_dist)
const CAP: f32 = 10.0;
/// from a dense sample to the farthest of the brick's voxels nearest it (the 9³ voxels split in 2³ blocks around the
/// samples: at most 2½ voxels per axis)
const DENSE_REACH: f32 = 4.3302;
/// bricks refined at once (in parallel)
const ROUGH_CHUNK: usize = 256;
/// Nominal CPU cost of filling one brick a scroll took in, µs on one thread (classify with rough dense samples, and
/// its page)
pub const CLASSIFY_US: f64 = 15.0;
/// Nominal CPU cost of refining one brick's rough dense samples, µs on one thread (the frame's budget is counted in
/// bricks at this cost, solver::FRAME_CPU_MS)
pub const REFINE_US: f64 = 7.0;

/// The refinement's part of the clipmap's budget: it only lengthens rays' steps, so it runs behind everything else.
const REFINE_SHARE: f64 = 0.25;

/// An empty brick whose dense samples are still bounds from its centre (classify `rough`), refined coarse levels
/// first, each level's layers of bricks outward from the camera's (when they were filled), so that a frame's bricks
/// lie together and little of the texture is uploaded: level, layers from the camera's, its distance from the view's
/// bits (positive floats order as their bits), world brick, the centre's nearest instance.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct Rough {
    li: usize,
    layer: std::cmp::Reverse<i32>,
    near: std::cmp::Reverse<u32>,
    b: [i32; 3],
    k: usize,
}

/// A brick to recomposite: its level, world brick, and whether its static instances are (else only its movers).
struct Dirty {
    li: usize,
    b: IVec3,
    stat: bool,
}

/// A rigid mover in the clipmap: its instance and its bounds at this frame's pose.
struct Rigid {
    inst: usize,
    at: MovedPose,
}

/// world brick b's page (toroidal), x fastest
fn page_index(b: IVec3) -> usize {
    let s = b.rem_euclid(IVec3::splat(NB));
    (s.x + NB * (s.y + NB * s.z)) as usize
}

/// The box of brick b's voxel centres (with its neighbours' first layer, as its slot holds them) at voxel h.
fn brick_box(b: IVec3, h: f32) -> (Vec3, Vec3) {
    ((b.as_vec3() * 8.0 + 0.5) * h, (b.as_vec3() * 8.0 + 8.5) * h)
}

/// Brick b's centre at voxel h.
fn brick_centre(b: IVec3, h: f32) -> Vec3 {
    (b.as_vec3() * 8.0 + 4.5) * h
}

/// Brick b's dense sample j (x fastest): sample 2b + k sits at voxel 8b + 4k + 1½ (centre (4j + 2)·h).
fn dense_sample(b: IVec3, j: usize, h: f32) -> Vec3 {
    let k = IVec3::new(j as i32 & 1, (j as i32 >> 1) & 1, j as i32 >> 2);
    ((b * 8 + k * 4).as_vec3() + 2.0) * h
}

/// From p to the box (0 inside it).
fn box_dist(p: Vec3, (lo, hi): (Vec3, Vec3)) -> f32 {
    (p - p.clamp(lo, hi)).length()
}

/// At most the distance from a mover's bounds to the box: to its sphere, or the gaps between the two boxes along the
/// mover's axes or the world's (along any three perpendicular axes, the length of the gaps bounds the distance).
fn pose_dist(m: &MovedPose, (lo, hi): (Vec3, Vec3)) -> f32 {
    let sphere = box_dist(Vec3::from(m.c), (lo, hi)) - m.r;
    let (d, e, h) = (0.5 * (lo + hi) - Vec3::from(m.bc), 0.5 * (hi - lo), Vec3::from(m.h));
    let ax = m.ax.map(Vec3::from);
    let own = Vec3::from_array(ax.map(|a| d.dot(a).abs() - e.dot(a.abs()))) - h;
    let world = d.abs() - e - (ax[0].abs() * h.x + ax[1].abs() * h.y + ax[2].abs() * h.z);
    sphere.max(own.max(Vec3::ZERO).length()).max(world.max(Vec3::ZERO).length())
}

/// world dense sample j's element of Level::dense (toroidal), x fastest
fn dense_index(j: IVec3) -> usize {
    let s = j.rem_euclid(IVec3::splat(DENSE));
    (s.x + DENSE * (s.y + DENSE * s.z)) as usize
}

impl Clip {
    /// Page word k (0 static, 1 movers) of level li's page e, to be uploaded with the frame.
    fn set_word(&mut self, li: usize, k: usize, e: u32, w: u32) {
        let lv = &mut self.levels[li];
        let words = if k == 0 { &mut lv.page } else { &mut lv.mpage };
        if words[e as usize] != w {
            words[e as usize] = w;
            lv.dirty_z[k] |= 1u64 << (e / (NB * NB) as u32);
            if w == CLIP_UNFILLED {
                self.fill_stale = true;
            }
        }
    }

    /// Frees the slot of page word w (its owner's page is set by the caller).
    fn release(&mut self, w: u32) {
        let slot = w & !LIGHT;
        self.owner[slot as usize] = NO_OWNER;
        if slot < self.cap {
            self.free.push(slot);
        }
        self.fill_stale = true;
    }

    /// The page brick b of level li takes in its window: the brick it replaces gives up its slots and wants, and until
    /// it is classified and filled its words read CLIP_UNFILLED and its dense samples 0.
    fn clear_brick(&mut self, li: usize, b: IVec3) {
        let e = page_index(b) as u32;
        for k in 0..2 {
            let w = if k == 0 { self.levels[li].page[e as usize] } else { self.levels[li].mpage[e as usize] };
            if w & NO_SLOT == 0 {
                self.release(w);
            }
            self.set_word(li, k, e, CLIP_UNFILLED);
        }
        let lv = &mut self.levels[li];
        lv.want.remove(&e);
        lv.mwant.remove(&e);
        for k in 0..8 {
            lv.dense[dense_index(2 * b + IVec3::new(k & 1, (k >> 1) & 1, k >> 2))] = 0;
        }
        lv.dense_written(b);
    }

    /// A composite job: brick b of level li into slot w (page word: the slot, maybe with LIGHT), listing `list`.
    fn job(&mut self, li: usize, b: IVec3, w: u32, list: &[i32]) {
        let slot = w & !LIGHT;
        self.jobs.push([b.x, b.y, b.z, li as i32, slot as i32, self.lists.len() as i32, list.len() as i32, 0]);
        self.lists.extend_from_slice(list);
    }

    /// A slot owner's rank (lower first to fill, higher first to evict): the coarsest level first, then within a level
    /// the brick's distance from the view frustum (`score`, its bits ordering as the non-negative floats do).
    fn rank(&self, view: &ClipView, li: usize, b: IVec3) -> u64 {
        let h = self.levels[li].h;
        let tier = (self.levels.len() - 1 - li) as u64;
        tier << 32 | score(view, brick_centre(b, h), 4.0 * 3f32.sqrt() * h).to_bits() as u64
    }

    /// The brick cache: slots to the bricks waiting for one (wants whose page reads CLIP_UNFILLED), at most `max` a
    /// frame, in rank order; with no slot free a brick takes the slot of the resident brick of the highest rank, if
    /// that is higher than its own. It runs when the view, the waiting bricks, the free slots or the cap changed (or
    /// the last ran out of `max`). Returns the slots filled and the bricks still waiting.
    fn fill(&mut self, view: &ClipView, max: usize) -> (usize, usize) {
        if !self.fill_stale && (self.n_waiting == 0 || self.fill_view == Some(*view)) {
            return (0, self.n_waiting);
        }
        self.fill_view = Some(*view);
        let mut wait: Vec<(usize, u32, u32, IVec3)> = vec![];
        for (li, lv) in self.levels.iter().enumerate() {
            for (k, wants, words) in [(0u32, &lv.want, &lv.page), (1, &lv.mwant, &lv.mpage)] {
                wait.extend(wants.iter().filter(|(e, _)| words[**e as usize] == CLIP_UNFILLED).map(|(&e, w)| (li, k, e, w.b)));
            }
        }
        // the best `max` waiting, in rank order
        let mut cand: Vec<(u64, usize)> = wait.par_iter().enumerate().map(|(i, c)| (self.rank(view, c.0, c.3), i)).collect();
        let take = max.min(cand.len());
        if take < cand.len() {
            cand.select_nth_unstable(take);
            cand.truncate(take);
        }
        cand.sort_unstable();
        // the residents of the highest rank, as many as the slots short, highest first
        let short = take.saturating_sub(self.free.len());
        let mut victims: Vec<(u64, u32)> = vec![];
        if short > 0 {
            victims = (0..self.cap)
                .into_par_iter()
                .filter(|&s| self.owner[s as usize] != NO_OWNER)
                .map(|s| (self.rank(view, (self.owner[s as usize] >> 28) as usize, self.slot_b[s as usize]), s))
                .collect();
            let by_desc = |a: &(u64, u32), b: &(u64, u32)| b.cmp(a);
            if short < victims.len() {
                victims.select_nth_unstable_by(short, by_desc);
                victims.truncate(short);
            }
            victims.sort_unstable_by(by_desc);
        }
        let mut vi = 0;
        let mut n = 0;
        for &(r, i) in &cand {
            let (li, k, e, b) = wait[i];
            let slot = match self.free.pop() {
                Some(s) => s,
                None => {
                    let Some(&(vr, s)) = victims.get(vi) else { break };
                    if vr <= r {
                        break;
                    }
                    vi += 1;
                    self.evict(s);
                    s
                }
            };
            let want = self.want_of(li, k, e);
            let (light, list) = (want.light, want.list.clone());
            let w = slot | if light { LIGHT } else { 0 };
            self.owner[slot as usize] = owner_word(li, k, e);
            self.slot_b[slot as usize] = b;
            self.set_word(li, k as usize, e, w);
            self.job(li, b, w, &list);
            n += 1;
        }
        // a fill that stopped at `max` goes on next frame; the bricks its evictions unfilled rank after every resident
        self.fill_stale = n == max;
        self.n_waiting = wait.len() - n + vi;
        (n, self.n_waiting)
    }

    /// The pending queue anew: one entry per page `pend` marks, in the order of `view`.
    fn rebuild_pending(&mut self, view: &ClipView) {
        let mut v: Vec<Pending> = vec![];
        for (li, lv) in self.levels.iter().enumerate() {
            v.par_extend(lv.pend.par_iter().enumerate().filter(|(_, p)| **p).map(|(e, _)| {
                let b = lv.brick_at(e);
                let s = score(view, brick_centre(b, lv.h), 4.0 * 3f32.sqrt() * lv.h);
                Pending { li, near: std::cmp::Reverse(s.to_bits()), b: b.to_array() }
            }));
        }
        self.pending = v.into();
    }

    /// The want of a slot owner (level, kind, page).
    fn want_of(&self, li: usize, k: u32, e: u32) -> &Want {
        let lv = &self.levels[li];
        if k == 0 { &lv.want[&e] } else { &lv.mwant[&e] }
    }

    /// Slot s's brick gives it up: its page reads CLIP_UNFILLED until a slot is free for it again.
    fn evict(&mut self, s: u32) {
        let o = std::mem::replace(&mut self.owner[s as usize], NO_OWNER);
        let (li, k, e) = ((o >> 28) as usize, o >> 27 & 1, o & ((1 << 27) - 1));
        self.set_word(li, k as usize, e, CLIP_UNFILLED);
        self.evicted += 1;
    }

    /// A new cap (at most the pool's slots): the slots past it are evicted, the free list holds those below it, and
    /// the next fills rank the evicted bricks against the residents.
    fn set_cap(&mut self, cap: u32) {
        for s in cap..self.cap {
            if self.owner[s as usize] != NO_OWNER {
                self.evict(s);
            }
        }
        self.cap = cap;
        self.free = (0..cap).rev().filter(|&s| self.owner[s as usize] == NO_OWNER).collect();
        self.fill_stale = true;
    }

    /// The bricks to recomposite: those a level's window scrolls into (all of them when `force`; the static
    /// instances and the movers), and those within CAP voxels of a moved mover's bounds in a window
    /// (the movers only).
    fn dirty_bricks(&mut self, cam: Vec3, moved: &[MovedPose], force: bool) -> Vec<Dirty> {
        let mut out: Vec<Dirty> = vec![];
        for li in 0..self.levels.len() {
            let lv = &mut self.levels[li];
            let marks = &mut self.marks[li * (NB * NB * NB) as usize..(li + 1) * (NB * NB * NB) as usize];
            let mut add = |b: IVec3, stat: bool, out: &mut Vec<Dirty>| {
                let e = page_index(b);
                if marks[e] == u32::MAX {
                    marks[e] = out.len() as u32;
                    out.push(Dirty { li, b, stat });
                } else {
                    out[marks[e] as usize].stat |= stat;
                }
            };
            let start = out.len();
            // re-centre (by whole bricks) when the camera is more than two bricks off the window's centre
            let c = cam / (8.0 * lv.h);
            let centre = |v: f32| (v - NB as f32 / 2.0).round() as i32;
            let o2 = match lv.o {
                _ if lv.pinned.is_some() => lv.pinned.unwrap(),
                Some(mut o) if !force => {
                    for k in 0..3 {
                        if (c[k] - (o[k] as f32 + NB as f32 / 2.0)).abs() > 2.0 {
                            o[k] = centre(c[k]);
                        }
                    }
                    o
                }
                _ => IVec3::new(centre(c.x), centre(c.y), centre(c.z)),
            };
            let old = if force { None } else { lv.o };
            lv.o = Some(o2);
            if old != Some(o2) {
                // the dense texture is laid out from the window's corner: all of it moves
                lv.dense_dirty.fill(ALL_DIRTY);
                let n = IVec3::splat(NB);
                for z in 0..NB {
                    for y in 0..NB {
                        for x in 0..NB {
                            let b = o2 + IVec3::new(x, y, z);
                            if old.is_none_or(|o| (b - o).cmplt(IVec3::ZERO).any() || (b - o).cmpge(n).any()) {
                                add(b, true, &mut out);
                            }
                        }
                    }
                }
            }
            // CAP voxels, and one for the voxels a brick shares with its lower neighbours
            let reach = (CAP + 1.0) * lv.h;
            for m in moved {
                let (ctr, rad) = (Vec3::from(m.c), m.r);
                // brick b holds the points (8b + ½ .. 8b + 8½)·h
                let lo = (((ctr - rad - reach) / lv.h - 0.5) / 8.0).floor().as_ivec3().max(o2);
                let hi = (((ctr + rad + reach) / lv.h - 0.5) / 8.0).floor().as_ivec3().min(o2 + NB - 1);
                for z in lo.z..=hi.z {
                    for y in lo.y..=hi.y {
                        for x in lo.x..=hi.x {
                            let b = IVec3::new(x, y, z);
                            if pose_dist(m, brick_box(b, lv.h)) <= reach {
                                add(b, false, &mut out);
                            }
                        }
                    }
                }
            }
            for d in &out[start..] {
                marks[page_index(d.b)] = u32::MAX;
            }
        }
        out
    }

    /// Refines the rough dense samples of up to n bricks (`rough`, in its order), in chunks of ROUGH_CHUNK; a brick its
    /// level's window has left meanwhile is passed by (its samples are another brick's now, or will be).
    fn refine(&mut self, lib: &FieldLib, mut n: usize) {
        while !self.rough.is_empty() && n > 0 {
            let m = ROUGH_CHUNK.min(n);
            n -= m;
            let chunk: Vec<(usize, IVec3, usize)> = std::iter::from_fn(|| self.rough.pop()).take(m).map(|r| (r.li, IVec3::from_array(r.b), r.k)).collect();
            let holds = |li: usize, b: IVec3| self.levels[li].o.is_some_and(|o| (b - o).cmpge(IVec3::ZERO).all() && (b - o).cmplt(IVec3::splat(NB)).all());
            let ds: Vec<Option<[f32; 8]>> = chunk.par_iter().map(|&(li, b, k)| holds(li, b).then(|| self.dense_samples(lib, li, b, Some(k)))).collect();
            for (&(li, b, _), ds) in chunk.iter().zip(ds) {
                let Some(ds) = ds else { continue };
                let lv = &mut self.levels[li];
                for (k, v) in ds.into_iter().enumerate() {
                    lv.dense[dense_index(2 * b + IVec3::new(k as i32 & 1, (k as i32 >> 1) & 1, k as i32 >> 2))] = f16_bound(v);
                }
                lv.dense_written(b);
            }
        }
    }

    /// A dirty brick of level li. Its static instances (when `stat`): their union's distance at its 8 dense samples,
    /// and stored (those within CAP voxels of it listed) when a sample is within DENSE_REACH + BAND voxels of the
    /// surface, else their distance at its centre. Its movers: those whose bounds come within CAP voxels of it.
    /// `rough` (the first fill, and every fill with a budget): a brick whose centre lies three DENSE_REACH and the band from the surface is empty
    /// (no sample comes within the band, even were the fields' slopes up to 2), and its samples take the bound that
    /// slope gives from the centre, the third value naming the centre's nearest instance to refine them from
    /// (`dense_samples`).
    fn classify(&self, lib: &FieldLib, rigid: &[Rigid], d: &Dirty, rough: bool) -> (Option<Static>, Vec<i32>, Option<usize>) {
        let h = self.levels[d.li].h;
        let cap = CAP * h;
        let bx = brick_box(d.b, h);
        let movers = rigid.iter().filter(|m| pose_dist(&m.at, bx) <= cap).map(|m| m.inst as i32).collect();
        let (lo, hi) = (bx.0 - cap, bx.1 + cap);
        if !d.stat {
            return (None, movers, None);
        }
        // the fields read as the composite reads them, from the level's mip
        let cc = brick_centre(d.b, h);
        let (dc, kc) = self.bvh.nearest_item(cc, |k| lib.inst_value_mip(self.statics[k], cc, d.li), f32::INFINITY);
        if let Some(k) = kc.filter(|_| rough && dc.abs() >= (3.0 * DENSE_REACH + BAND) * h) {
            let ds = std::array::from_fn(|j| dc.signum() * (dc.abs() - 2.0 * (dense_sample(d.b, j, h) - cc).length()));
            return (Some((Brick::Empty(dc), ds)), movers, Some(k));
        }
        let ds = self.dense_samples(lib, d.li, d.b, kc);
        if ds.iter().all(|v| v.abs() >= (DENSE_REACH + BAND) * h) {
            return (Some((Brick::Empty(dc), ds)), movers, None);
        }
        let mut list = vec![];
        self.bvh.overlap(lo, hi, |k| list.push(self.statics[k] as i32));
        let light = list.iter().any(|&i| self.light[i as usize]);
        (Some((Brick::Band(list, light), ds)), movers, None)
    }

    /// Brick b of level li: the static instances' distance at its 8 dense samples (x fastest). From kc, its centre's
    /// nearest instance: where that is outside, its value at a sample bounds the least there, so only the instances
    /// whose boxes come that near a sample can lower it, and one search about the centre finds those of all 8. A sample
    /// inside a solid is searched for alone (a search stops at its first solid, so its order counts).
    fn dense_samples(&self, lib: &FieldLib, li: usize, b: IVec3, kc: Option<usize>) -> [f32; 8] {
        let h = self.levels[li].h;
        let val = |k: usize, c: Vec3| lib.inst_value_mip(self.statics[k], c, li);
        let at: [Vec3; 8] = std::array::from_fn(|j| dense_sample(b, j, h));
        let Some(kc) = kc else { return at.map(|c| self.bvh.nearest(c, |k| val(k, c), f32::INFINITY)) };
        let mut best = at.map(|c| val(kc, c));
        let seed = best;
        let cc = brick_centre(b, h);
        let reach = (0..8).map(|j| best[j].max(0.0) + (at[j] - cc).length()).fold(0.0, f32::max);
        self.bvh.within(cc, reach, |k, bx| {
            if k != kc {
                for (c, v) in at.iter().zip(&mut best) {
                    if *v > 0.0 && box_dist(*c, bx) < *v {
                        *v = v.min(val(k, *c));
                    }
                }
            }
        });
        std::array::from_fn(|j| match best[j] {
            v if v > 0.0 => v,
            _ => self.bvh.nearest(at[j], |k| val(k, at[j]), if seed[j] > 0.0 { seed[j] } else { f32::INFINITY }),
        })
    }

    /// This frame's jobs, lists and per-chunk uniforms to the GPU (buffers grow to fit).
    fn upload_jobs(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let jb = (self.jobs.len() * 32) as u64;
        let lb = (self.lists.len().max(1) * 4) as u64;
        let chunks = self.jobs.len().div_ceil(CHUNK_JOBS as usize);
        let mut rebind = self.g1.is_none();
        if self.comp_u.size() < chunks as u64 * COMP_U_STRIDE {
            self.comp_u = comp_u_buffer(device, chunks.next_power_of_two());
            rebind = true;
        }
        if self.jobs_buf.size() < jb {
            self.jobs_buf = storage_zeroed(device, "clip jobs", jb.next_power_of_two());
            rebind = true;
        }
        if self.list_buf.size() < lb {
            self.list_buf = storage_zeroed(device, "clip lists", lb.next_power_of_two());
            rebind = true;
        }
        if rebind {
            let u = wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &self.comp_u, offset: 0, size: wgpu::BufferSize::new(std::mem::size_of::<CompU>() as u64) });
            self.g1 = Some(bind_group(device, "clip composite g1", &self.l1, &[u, self.jobs_buf.as_entire_binding(), self.list_buf.as_entire_binding(), self.stage.as_entire_binding()]));
        }
        queue.write_buffer(&self.jobs_buf, 0, bytemuck::cast_slice(&self.jobs));
        if !self.lists.is_empty() {
            queue.write_buffer(&self.list_buf, 0, bytemuck::cast_slice(&self.lists));
        }
        let mut cu = CompU::zeroed();
        for (l, lv) in self.levels.iter().enumerate() {
            cu.lv[l] = [lv.h, CAP * lv.h, 0.0, 0.0];
        }
        let mut bytes = vec![0u8; chunks * COMP_U_STRIDE as usize];
        for c in 0..chunks {
            let first = c as u32 * CHUNK_JOBS;
            cu.pool = [0, 0, (self.jobs.len() as u32 - first).min(CHUNK_JOBS), first];
            let at = c * COMP_U_STRIDE as usize;
            bytes[at..at + std::mem::size_of::<CompU>()].copy_from_slice(bytemuck::bytes_of(&cu));
        }
        queue.write_buffer(&self.comp_u, 0, &bytes);
    }
}

/// The composite's uniforms for n chunks, COMP_U_STRIDE apart (a dynamic offset each).
fn comp_u_buffer(device: &wgpu::Device, n: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("clip composite u"),
        size: n.max(1) as u64 * COMP_U_STRIDE,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn tex3d_desc(label: &str, dims: [u32; 3], format: wgpu::TextureFormat, extra: wgpu::TextureUsages) -> wgpu::TextureDescriptor<'_> {
    wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: dims[0], height: dims[1], depth_or_array_layers: dims[2] },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | extra,
        view_formats: &[],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The boxes a frame uploads bring the texture (laid out from the window's corner) to the samples as they stand,
    /// also where the window's rows wrap around the toroidal store, and hold little beside the bricks written.
    #[test]
    fn dense_uploads_hold_what_was_written() {
        let o = IVec3::new(-37, 5, 60);
        let mut lv = Level {
            h: 0.1,
            o: Some(o),
            pinned: None,
            page: vec![],
            mpage: vec![],
            dirty_z: [0; 2],
            dense: vec![0; (DENSE * DENSE * DENSE) as usize],
            dense_dirty: vec![ALL_DIRTY; NB as usize],
            want: Default::default(),
            mwant: Default::default(),
            pend: vec![],
        };
        let mut tex = vec![u16::MAX; lv.dense.len()];
        let upload = |lv: &mut Level, tex: &mut [u16]| {
            let mut n = 0;
            for (lo, hi) in lv.take_dense_dirty() {
                let (lo2, hi2) = (2 * lo, 2 * hi);
                let mut t = lv.dense_texels(lo, hi).into_iter();
                for z in lo2.z..hi2.z {
                    for y in lo2.y..hi2.y {
                        for x in lo2.x..hi2.x {
                            tex[(x + DENSE * (y + DENSE * z)) as usize] = t.next().unwrap();
                            n += 1;
                        }
                    }
                }
                assert!(t.next().is_none());
            }
            n
        };
        assert_eq!(upload(&mut lv, &mut tex), DENSE * DENSE * DENSE);
        let mut v = 0;
        for bricks in [vec![IVec3::ZERO], (0..NB).map(|y| IVec3::new(NB - 1, y, 7)).collect(), vec![IVec3::new(3, 9, 20), IVec3::new(50, 60, 21), IVec3::new(4, 9, 22)]] {
            for &p in &bricks {
                for k in 0..8 {
                    v += 1;
                    lv.dense[dense_index(2 * (o + p) + IVec3::new(k & 1, k >> 1 & 1, k >> 2))] = v;
                }
                lv.dense_written(o + p);
            }
            assert_eq!(upload(&mut lv, &mut tex), 8 * bricks.len() as i32);
            for z in 0..DENSE {
                for y in 0..DENSE {
                    for x in 0..DENSE {
                        assert_eq!(tex[(x + DENSE * (y + DENSE * z)) as usize], lv.dense[dense_index(2 * o + IVec3::new(x, y, z))]);
                    }
                }
            }
        }
        assert_eq!(upload(&mut lv, &mut tex), 0);
    }
}
