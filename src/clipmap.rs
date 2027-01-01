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
//! slots go to the coarsest level's bricks first, then to those nearest the eye (`rank`), and a brick without one
//! (not filled yet, or evicted) reads CLIP_UNFILLED, where lookups take the next coarser level.
//! Each level also has a dense grid of the static distance at every fourth voxel (DENSE³ samples over the window,
//! two per brick axis, with no indirection): rays read it with the brick's page, and step on its trilinear read,
//! a bound once its interpolation error is taken off, where that beats the brick's own bound or, for a stored
//! brick, its distances' cap (CAP).
//! Each frame the CPU finds the bricks a scrolled window enters, decides from the instances' CPU fields which need a
//! slot (clip_static.rs; a few blocks a frame), lists for each the instances that come within the cap of it (BVH over
//! the static instance boxes), and the GPU composites those bricks: per voxel the least distance over the listed
//! instances (clip_composite.wgsl). The rigid movers have bricks of their own, with page words and a pool beside the
//! static ones (clip_movers.rs). The cost follows what changed; memory follows the level count and NB.

use bevy::math::{IVec3, Mat3, Vec3};
use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;
use std::sync::Arc;

use crate::bake::FxMap;
use crate::clip_movers::{bones, MoverBricks, Rigid, MV_LAYERS, MV_SLOTS, MV_XY};
use crate::skin::{Body, PosedBone};
use crate::clip_static::{brick_bit, Block, Brick, Filled, Filler, Statics, BLOCK};
use crate::field_pool::FieldPool;
use crate::fields::{inv_rigid, world_box, FieldLib, MeshSrc};
use crate::sharp::Faces;
use crate::schedule::MovedPose;
use crate::gpu_util::*;
use crate::perf::GpuTimer;
use crate::scenes::{Pose, SceneTime};

/// voxels per level window axis, and bricks
pub const CLIP_N: i32 = 512;
pub const NB: i32 = CLIP_N / 8;
/// most levels
pub const MAXL: usize = 8;
/// a brick is stored where a point of it may come within BAND voxels of a surface
pub const BAND: f32 = 2.0;
/// a movers' page word where none comes within the cap of the brick (sdf_clip.wgsl CLIP_EMPTY)
pub const EMPTY: u32 = u32::MAX;
/// set in a page word without a slot (slots stay below LIGHT)
pub const NO_SLOT: u32 = 1 << 31;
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

/// f16 bits as a number (an i16's bits) that grows with the value, and back.
fn ordered(h: u16) -> u16 {
    if h >> 15 == 1 { !(h & 0x7fff) } else { h }
}
fn unordered(v: u16) -> u16 {
    if v >> 15 == 1 { 0x8000 | !v } else { v }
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
    /// 1 / texels per axis of the brick pool, 1 / layers of the movers' (sdf_clip.wgsl clip_mv)
    clip_pool: [f32; 4],
    /// dense samples: 1 / texels per axis, samples per window axis
    clip_dense: [f32; 4],
    f_off: [i32; 4],
    f_pool: [f32; 4],
    /// mesh movers (at most 8), with the skinned meshes' bodies after them, -, 1 if one is a direct light
    mv_n: [u32; 4],
    mv: [[f32; 4]; 5 * MAXMV],
    glow: [[f32; 4]; crate::skin::MAX_BODIES * crate::skin::MAX_BONES],
}

/// Mirrors `CompU` in shaders/clip_composite.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CompU {
    lv: [[f32; 4]; MAXL],
    /// -, the first bone's job, the chunk's jobs, its first job
    pool: [u32; 4],
}

pub struct ClipCfg {
    pub h0: f32,
    pub levels: usize,
    /// mesh movers composited into the clipmap (default) or only evaluated directly
    pub movers_in_clip: bool,
    /// the slots hold their corners' records (sharp.rs)
    pub sharp: bool,
    pub cam0: Vec3,
    /// the static instances' world box
    pub world: (Vec3, Vec3),
    /// the brick cache's memory cap, MB (None: render.rs puts the GPU's `default_cap_mb` or `web_cap_mb` here)
    pub cap_mb: Option<f32>,
    /// the web: the cache's texture, created ahead (render.rs PoolWait), and the cap it is for
    pub pool: Option<(wgpu::Texture, f32)>,
}

/// The window of a level of voxel h holding the box `world` (with two bricks to spare on each side), if it can:
/// its origin (world bricks).
fn holding_window(h: f32, world: (Vec3, Vec3)) -> Option<IVec3> {
    let b = 8.0 * h;
    let (lo, hi) = ((world.0 / b).floor().as_ivec3() - 2, (world.1 / b).floor().as_ivec3() + 2);
    // bricks lo ..= hi, centred in [o, o + NB)
    ((hi - lo).max_element() < NB).then(|| (lo + hi + 1 - NB).div_euclid(IVec3::splat(2)))
}

/// The origin, along an axis, of the window centred (to a brick) on brick coordinate c.
fn centred(c: f32) -> i32 {
    (c - NB as f32 / 2.0).round() as i32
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
    /// the pixels' shadow marches beside it read its own field (sdf_clip.wgsl `mover_fine`): it holds a thin shell, in voxels at most
    /// half the clipmap's (`set_fine`)
    pub fine: bool,
    /// it holds emitters (scenes/emitters.rs)
    pub glows: bool,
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
    pub fn new(field: usize, inst: usize, mat: f32, light: bool, glows: bool, pose: fn(&SceneTime) -> Pose) -> Self {
        Self { field, inst, mat, light, fine: false, glows, pose, on: false, key: None, inv: [[0.0; 4]; 3], bmin: Vec3::ZERO, bmax: Vec3::ZERO, at: None }
    }
    /// Decides `fine`, for a clipmap of finest voxel h0 that holds the movers.
    pub fn set_fine(&mut self, lib: &FieldLib, h0: f32) {
        self.fine = !self.light && 2.0 * lib.fields[self.field].h <= h0 && lib.has_shell(self.field);
    }
}

/// Built by sdf.rs, consumed by `FieldGpu::new`.
pub struct FieldsInit {
    pub lib: Arc<FieldLib>,
    pub clip: Option<ClipCfg>,
    pub movers: Vec<MeshMover>,
    /// the skinned meshes' bodies
    pub bodies: Vec<Body>,
    /// per field of the library, its triangles (None: it has none), taken by `fill_first` for
    pub meshes: Vec<Option<MeshSrc>>,
    /// what the composite makes the slots' corners from
    pub faces: Faces,
    /// the clipmap's levels round the start camera (`fill_first`), and the static instances they were filled from
    pub first: Option<(Arc<Statics>, Vec<Level>)>,
}

impl FieldsInit {
    /// The brick cache for a cap of mb MB (`try_pool`), once the levels are filled.
    #[cfg(target_arch = "wasm32")]
    pub fn try_pool(&self, device: &wgpu::Device, mb: f32) -> (wgpu::Texture, impl Future<Output = bool> + use<>) {
        let (_, levels) = self.first.as_ref().expect("FieldsInit::fill_first");
        try_pool(device, pool_slots(mb, need(levels), device.limits().max_texture_dimension_3d))
    }

    /// The clipmap's CPU side, every brick of its windows round the start camera filled: a few seconds of one thread for
    /// a large scene, so it belongs to the scene's build, which on the web gives way to the page at each `pause`.
    /// `lights`: which static material ids are direct lights (solver.rs static_lights; ids past it count as lights, and
    /// an id 0 that is one flags every brick). `geometry`: the hash of the instances and their fields (sdf.rs
    /// `ClipPlan::hash_geometry`), which names the fill stored ahead (stored.rs).
    pub async fn fill_first(&mut self, lights: &[bool], geometry: Option<blake3::Hash>, pause: &impl AsyncFn()) {
        let Some(cfg) = &self.clip else { return };
        for m in std::mem::take(&mut self.meshes) {
            self.faces.add(m.as_ref());
            pause().await;
        }
        let lib = &self.lib;
        let light: Vec<bool> = lib.instances.iter().map(|i| lights.first() != Some(&false) || lib.mats(i.field).iter().any(|&m| lights.get(m as usize) != Some(&false))).collect();
        let name = geometry.map(|g| cfg.fill_name(&g, &light));
        let statics = Arc::new(Statics::new(lib.clone(), cfg.h0, light));
        let fill = async || {
            let mut levels = vec![];
            for li in 0..cfg.levels {
                let mut lv = Level::new(cfg, li);
                for blocks in lv.blocks(li).chunks(BLOCKS_AT_ONCE) {
                    for f in statics.fill(blocks) {
                        for (b, brick, ds) in f.bricks {
                            lv.put(b, brick, ds);
                        }
                    }
                    pause().await;
                }
                levels.push(lv);
            }
            levels
        };
        let read = async |b: &[u8]| Level::all_from(cfg, b, pause).await;
        let levels = crate::stored::or("clipmap's first fill", name, read, fill, |l| l.iter().flat_map(Level::bytes).collect()).await;
        self.first = Some((statics, levels));
    }
}

/// The first fill and the version of the code that computes it. Any change to what `FieldsInit::fill_first` gives for the
/// same inputs, or to `Level::bytes`, changes it (the test `fill_output` holds a hash of one fill's, so a change that
/// does not fails).
const FILL: &str = "clipmap fill 1";

impl ClipCfg {
    /// The name (stored.rs) of the first fill of instances of this `geometry`, `light` per instance.
    fn fill_name(&self, geometry: &blake3::Hash, light: &[bool]) -> crate::stored::Name {
        let light: Vec<u32> = light.iter().map(|&l| l as u32).collect();
        crate::stored::Name::new(FILL)
            .hash(geometry)
            .f32s(&[&[self.h0][..], &self.cam0.to_array(), &self.world.0.to_array(), &self.world.1.to_array()].concat())
            .u32s(&[self.levels as u32, light.len() as u32])
            .u32s(&light)
    }
}

pub struct Level {
    h: f32,
    /// window origin (world bricks)
    o: IVec3,
    /// the origin of a window that holds every static instance: the level stays there
    pinned: Option<IVec3>,
    /// per page (toroidal: world brick b at b mod NB, x fastest), the static instances: their pool slot, or NO_SLOT
    /// with their distance at the brick's centre in the low 16 bits (f16, rounded towards zero)
    page: Vec<u32>,
    /// per page, the movers (clip_movers.rs): their slot in the movers' pool, EMPTY or CLIP_UNFILLED
    mpage: Vec<u32>,
    /// per page kind (static, movers), the page layers (z mod NB) written since the last upload, one bit each
    dirty_z: [u64; 2],
    /// the static instances' distance at dense sample j (world, centre (4j + 2)·h) at j mod DENSE (f16 bits, rounded
    /// towards zero); brick b holds samples 2b + {0, 1}³
    dense: Vec<u16>,
    /// the blocks (BLOCK³ pages, x fastest) with samples written since the last upload: per z and y a bit per x
    dense_dirty: [[u16; BLOCKS]; BLOCKS],
    /// per page, the band bricks' static instances (a slot's composite lists them), resident or waiting for a slot
    want: FxMap<u32, Want>,
    /// per block of pages (`block_cell`) a bit per page (`brick_bit`): its brick's static part is still to be filled
    /// (`Clip::pending`, `Clip::filler`). Such a page reads CLIP_UNFILLED, its dense samples 0, and it wants nothing
    pend: Vec<u64>,
}

/// blocks of pages per window axis
const BLOCKS: usize = (NB / BLOCK) as usize;

impl Level {
    /// Level li with its window round the start camera, every brick of it still to be filled.
    fn new(cfg: &ClipCfg, li: usize) -> Self {
        let n = (NB * NB * NB) as usize;
        let h = cfg.h0 * 2f32.powi(li as i32);
        let pinned = holding_window(h, cfg.world);
        Self {
            h,
            o: pinned.unwrap_or_else(|| (cfg.cam0 / (8.0 * h)).to_array().map(centred).into()),
            pinned,
            page: vec![CLIP_UNFILLED; n],
            mpage: vec![EMPTY; n],
            dirty_z: [u64::MAX; 2],
            dense: vec![0; (DENSE * DENSE * DENSE) as usize],
            dense_dirty: [[u16::MAX; BLOCKS]; BLOCKS],
            want: Default::default(),
            pend: vec![u64::MAX; BLOCKS * BLOCKS * BLOCKS],
        }
    }

    /// The level with every brick filled, for `all_from`, in a form that deflates well: neighbouring distances differ
    /// little. The dense samples, as differences from what their neighbours before them give (Lorenzo); the empty pages'
    /// distances, from the mean of the brick's samples; the band bricks in the pages' order: the pages from one to the
    /// next, the instances' count and whether one may be a light, the instances.
    fn bytes(&self) -> Vec<u8> {
        let n = DENSE as usize;
        let at = |x: usize, y: usize, z: usize| if x.min(y).min(z) == 0 { 0 } else { ordered(self.dense[x - 1 + n * (y - 1 + n * (z - 1))]) };
        let dense = (0..n * n * n).map(|i| {
            let (x, y, z) = (i % n + 1, i / n % n + 1, i / (n * n) + 1);
            (0..8).fold(0u16, |r, k| {
                let v = at(x - (k & 1), y - (k >> 1 & 1), z - (k >> 2));
                if (k as u32).count_ones() % 2 == 0 { r.wrapping_add(v) } else { r.wrapping_sub(v) }
            })
        });
        let page = self.page.iter().enumerate().map(|(e, &w)| if w == CLIP_UNFILLED { 0 } else { ordered(w as u16).wrapping_sub(self.dense_mean(e)) });
        let mut out = vec![];
        for diffs in [dense.collect::<Vec<_>>(), page.collect()] {
            let z: Vec<u16> = diffs.into_iter().map(|d| (d << 1) ^ ((d as i16 >> 15) as u16)).collect();
            out.extend(z.iter().map(|z| *z as u8));
            out.extend(z.iter().map(|z| (*z >> 8) as u8));
        }
        let mut band: Vec<_> = self.want.iter().collect();
        band.sort_by_key(|w| *w.0);
        let mut words = vec![band.len() as u32];
        let mut last = 0;
        for (&e, w) in band {
            words.extend([e - last, (w.list.len() as u32) << 1 | w.light as u32]);
            words.extend(w.list.iter().map(|&i| i as u32));
            last = e;
        }
        out.extend(words.into_iter().flat_map(u32::to_le_bytes));
        out
    }

    /// The levels of `cfg` from the `bytes` of each, one after the other; None if they aren't those.
    async fn all_from(cfg: &ClipCfg, mut b: &[u8], pause: &impl AsyncFn()) -> Option<Vec<Self>> {
        let mut levels = vec![];
        for li in 0..cfg.levels {
            let mut lv = Self::new(cfg, li);
            lv.fill_from(&mut b, pause).await?;
            levels.push(lv);
        }
        b.is_empty().then_some(levels)
    }

    /// Every brick of a new level, from the front of `b`, which goes on past them.
    async fn fill_from(&mut self, b: &mut &[u8], pause: &impl AsyncFn()) -> Option<()> {
        let diff = |lo: u8, hi: u8| {
            let z = u16::from_le_bytes([lo, hi]);
            (z >> 1) ^ 0u16.wrapping_sub(z & 1)
        };
        let n = DENSE as usize;
        let (lo, hi) = (b.split_off(..n * n * n)?, b.split_off(..n * n * n)?);
        // the layer below, and in the layer the sums of the rows before
        let mut below = vec![0u16; n * n];
        for z in 0..n {
            let mut rows = vec![0u16; n];
            for y in 0..n {
                let mut row = 0u16;
                for x in 0..n {
                    let i = x + n * (y + n * z);
                    row = row.wrapping_add(diff(lo[i], hi[i]));
                    rows[x] = rows[x].wrapping_add(row);
                    let v = &mut below[x + n * y];
                    *v = v.wrapping_add(rows[x]);
                    self.dense[i] = unordered(*v);
                }
            }
            pause().await;
        }
        let (lo, hi) = (b.split_off(..self.page.len())?, b.split_off(..self.page.len())?);
        for e in 0..self.page.len() {
            self.page[e] = NO_SLOT | unordered(diff(lo[e], hi[e]).wrapping_add(self.dense_mean(e))) as u32;
            if e % 4096 == 0 {
                pause().await;
            }
        }
        let mut word = || Some(u32::from_le_bytes(b.split_off(..4)?.try_into().unwrap()));
        let mut e = 0;
        for k in 0..word()? {
            e += word()?;
            let w = word()?;
            let list = (0..w >> 1).map(|_| word().map(|i| i as i32)).collect::<Option<_>>()?;
            *self.page.get_mut(e as usize)? = CLIP_UNFILLED;
            self.want.insert(e, Want { b: self.brick(e), list, light: w & 1 == 1 });
            if k % 1024 == 0 {
                pause().await;
            }
        }
        self.pend.fill(0);
        Some(())
    }

    /// The mean of the dense samples of the brick at page e, as `ordered` numbers.
    fn dense_mean(&self, e: usize) -> u16 {
        let e = e as i32;
        let s = 2 * IVec3::new(e % NB, e / NB % NB, e / (NB * NB));
        let sum: i32 = (0..8).map(|k| ordered(self.dense[dense_index(s + IVec3::new(k & 1, k >> 1 & 1, k >> 2))]) as i16 as i32).sum();
        (sum >> 3) as u16
    }

    /// Block b of this level, li, with its bricks still to be filled, if there are any.
    fn block(&self, li: usize, b: IVec3) -> Option<Block> {
        let mask = self.pend[block_cell(b)] & held(self.o, b);
        (mask != 0).then_some(Block { li, b, mask })
    }

    /// This level's, li's, blocks with bricks still to be filled.
    fn blocks(&self, li: usize) -> Vec<Block> {
        window_blocks(self.o).filter_map(|b| self.block(li, b)).collect()
    }

    /// Moves the window of this level, li, to origin o; the bricks it takes in.
    fn scroll(&mut self, li: usize, o: IVec3) -> Vec<Block> {
        let from = std::mem::replace(&mut self.o, o);
        let new = |b| Block { li, b, mask: held(o, b) & !held(from, b) };
        window_blocks(o).map(new).filter(|b| b.mask != 0).collect()
    }

    /// The pages `bl`'s bricks take in the window: the bricks they replace give up their wants and slots (page words, to
    /// `freed`), and until the new ones are filled the pages read CLIP_UNFILLED (the next coarser level answers) and
    /// their dense samples 0 (a read beside them, interpolating them, bounds the distance by less). Returns how many
    /// pages were filled.
    fn clear(&mut self, bl: &Block, freed: &mut Vec<u32>) -> usize {
        let cell = block_cell(bl.b);
        let mut mask = bl.mask & !self.pend[cell];
        self.pend[cell] |= bl.mask;
        if mask == 0 {
            return 0;
        }
        let n = mask.count_ones() as usize;
        self.dense_written(bl.b * BLOCK);
        while mask != 0 {
            let k = mask.trailing_zeros() as i32;
            mask &= mask - 1;
            let p = (bl.b * BLOCK + IVec3::new(k % BLOCK, k / BLOCK % BLOCK, k / (BLOCK * BLOCK))).rem_euclid(IVec3::splat(NB));
            let e = page_index(p) as u32;
            let w = self.page[e as usize];
            if w & NO_SLOT == 0 {
                freed.push(w);
            }
            if w & NO_SLOT == 0 || w == CLIP_UNFILLED {
                self.want.remove(&e);
            }
            self.set_word(0, e, CLIP_UNFILLED);
            for k in 0..4 {
                let i = dense_index(2 * p + IVec3::new(0, k & 1, k >> 1));
                self.dense[i..i + 2].fill(0);
            }
        }
        n
    }

    /// The pages in a block's row from page e, a multiple of BLOCK, whose bricks are still to be filled, a bit each.
    fn row_waits(&self, e: usize) -> u64 {
        let (n, b) = (NB as usize, BLOCK as usize);
        let (x, y, z) = (e % n, e / n % n, e / (n * n));
        self.pend[x / b + BLOCKS * (y / b + BLOCKS * (z / b))] >> (b * (y % b + b * (z % b))) & ((1 << b) - 1)
    }

    /// Page e's brick is still to be filled.
    fn waits(&self, e: usize) -> bool {
        let x = e % BLOCK as usize;
        self.row_waits(e - x) >> x & 1 == 1
    }

    /// Brick b's static part, if the window still waits for it: whether the brick needs a slot now.
    fn put(&mut self, b: IVec3, brick: Brick, ds: [f32; 8]) -> Option<bool> {
        let (e, cell) = (page_index(b), block_cell(b.div_euclid(IVec3::splat(BLOCK))));
        if !self.holds(b) || self.pend[cell] & brick_bit(b) == 0 {
            return None;
        }
        self.pend[cell] &= !brick_bit(b);
        for (k, v) in ds.into_iter().enumerate() {
            self.dense[dense_index(2 * b + IVec3::new(k as i32 & 1, (k as i32 >> 1) & 1, k as i32 >> 2))] = f16_bound(v);
        }
        self.dense_written(b);
        match brick {
            Brick::Empty(dc) => {
                self.set_word(0, e as u32, empty_page(dc));
                Some(false)
            }
            Brick::Band(list, light) => {
                self.want.insert(e as u32, Want { b, list, light });
                Some(true)
            }
        }
    }

    /// Dense samples written for brick b: its block is uploaded with the frame.
    fn dense_written(&mut self, b: IVec3) {
        let s = b.rem_euclid(IVec3::splat(NB)) / BLOCK;
        self.dense_dirty[s.z as usize][s.y as usize] |= 1 << s.x;
    }

    /// The boxes of dense samples (texels: lowest, one past the highest) that hold those written since the last call.
    fn take_dense_dirty(&mut self) -> Vec<(IVec3, IVec3)> {
        // boxes of blocks: in each layer the rows' runs, joined with the same run of the rows after and of the layer before
        let mut out: Vec<(IVec3, IVec3)> = vec![];
        for z in 0..BLOCKS {
            let mut rows = std::mem::take(&mut self.dense_dirty[z]);
            for y in 0..BLOCKS {
                while rows[y] != 0 {
                    let x0 = rows[y].trailing_zeros();
                    let n = (rows[y] >> x0).trailing_ones();
                    let run = (((1u32 << n) - 1) << x0) as u16;
                    let y1 = (y..BLOCKS).find(|&k| rows[k] & run != run).unwrap_or(BLOCKS);
                    rows[y..y1].iter_mut().for_each(|r| *r &= !run);
                    let (lo, hi) = (IVec3::new(x0 as i32, y as i32, z as i32), IVec3::new((x0 + n) as i32, y1 as i32, z as i32 + 1));
                    match out.iter_mut().find(|b| b.1.z == lo.z && b.0.truncate() == lo.truncate() && b.1.truncate() == hi.truncate()) {
                        Some(b) => b.1.z = hi.z,
                        None => out.push((lo, hi)),
                    }
                }
            }
        }
        out.iter().map(|b| (b.0 * 2 * BLOCK, b.1 * 2 * BLOCK)).collect()
    }

    /// The world brick at page e of the window.
    fn brick(&self, e: u32) -> IVec3 {
        let (e, o) = (e as i32, self.o);
        o + (IVec3::new(e % NB, e / NB % NB, e / (NB * NB)) - o).rem_euclid(IVec3::splat(NB))
    }

    /// Page word k (0 static, 1 movers) of page e, to be uploaded with the frame; whether it changed.
    fn set_word(&mut self, k: usize, e: u32, w: u32) -> bool {
        let words = if k == 0 { &mut self.page } else { &mut self.mpage };
        let new = words[e as usize] != w;
        if new {
            words[e as usize] = w;
            self.dirty_z[k] |= 1u64 << (e / (NB * NB) as u32);
        }
        new
    }

    /// The window holds world brick b.
    fn holds(&self, b: IVec3) -> bool {
        (b - self.o).cmpge(IVec3::ZERO).all() && (b - self.o).cmplt(IVec3::splat(NB)).all()
    }
}

/// A brick that needs a slot: its world brick, the instances its composite lists, and whether one may be a direct light.
struct Want {
    b: IVec3,
    list: Vec<i32>,
    light: bool,
}

/// The view the clipmap serves (FieldGpu::prepare): the eye, which the cache ranks bricks by, and the outward unit
/// normals and offsets of the frustum's side planes and of the plane through the eye facing back (n · p + d > 0
/// outside); none: the eye alone.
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

/// From the view frustum to a sphere about c (0 inside).
pub fn score(v: &ClipView, c: Vec3, r: f32) -> f32 {
    let d = match &v.planes {
        Some(ps) => ps.iter().map(|(n, d)| n.dot(c) + d).fold(f32::MIN, f32::max),
        None => (c - v.eye).length(),
    };
    (d - r).max(0.0)
}

/// A brick's place in the cache's order (lower first to fill, higher first to evict), of nl levels: the coarsest level's
/// first, which every place falls back on; then by the distance from the eye in voxels of the brick's level. So a cache
/// too small for all of them ends every level's detail at the same number of its voxels from the eye, where a voxel has
/// about the same size on the screen, whichever way the view looks: what casts a shadow or bounces light into it is as
/// often outside. The brick a level up that holds a brick comes before it (half as many voxels away or fewer), so
/// detail is only ever given up from the finest level down.
pub fn rank(eye: Vec3, nl: usize, li: usize, h: f32, b: IVec3) -> u64 {
    // (half a voxel wider than the brick, so that a coarser brick's sphere holds those of the bricks inside it)
    let (c, r) = (brick_centre(b, h), 4.5 * 3f32.sqrt() * h);
    let far = ((c - eye).length() - r).max(0.0) / h;
    let up = nl - 1 - li;
    ((up > 0) as u64) << 40 | (far.to_bits() as u64) << 8 | up as u64
}

/// A block (clip_static.rs `Block`) with bricks a scroll took in, waiting for its turn: coarse levels first, each
/// level's blocks nearest the camera (when they entered) first.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct Pending {
    li: usize,
    near: std::cmp::Reverse<u32>,
    b: [i32; 3],
}

impl Pending {
    fn new(li: usize, b: IVec3, h: f32, view: &ClipView) -> Self {
        let half = 4.0 * BLOCK as f32 * h;
        let s = score(view, brick_box(b * BLOCK, h).0 + half, 3f32.sqrt() * half);
        Self { li, near: std::cmp::Reverse(s.to_bits()), b: b.to_array() }
    }
}

/// The cache's search with a budget (`Clip::fill_some`): waiting bricks (rank, owner_word) and residents (rank, slot).
struct Search {
    /// the part the next frame takes (SEARCH_PARTS: none runs)
    part: usize,
    /// what the parts so far found and how many bricks they saw waiting
    found: (Vec<(u64, u32)>, Vec<(u64, u32)>),
    waiting: usize,
    /// they were more than it keeps
    more: bool,
    /// the last search's, being exchanged
    next: (Vec<(u64, u32)>, Vec<(u64, u32)>),
}

impl Default for Search {
    fn default() -> Self {
        Self { part: SEARCH_PARTS, found: Default::default(), waiting: 0, more: false, next: Default::default() }
    }
}

struct Clip {
    levels: Vec<Level>,
    /// the static instances, and what fills the bricks scrolls took in from them
    statics: Arc<Statics>,
    filler: Filler,
    page_tex: wgpu::Texture,
    page_view: wgpu::TextureView,
    /// the levels' dense samples: R16Float, DENSE² × (DENSE + 1) per level, laid out as Level::dense, with the first
    /// layer again after the last: trilinear reads filter in hardware, across the store's edge in x and y by the
    /// sampler's repeat
    dense_tex: wgpu::Texture,
    dense_view: wgpu::TextureView,
    /// brick pool (RG8Unorm, POOL_XY² slots a layer of 9 texels)
    pool: (wgpu::Texture, wgpu::TextureView),
    /// slots allocated: the pool's size, the cap's at the start or what the scene can need if that is less
    slots: u32,
    /// slots in use at most: the cap; and the start's
    cap: u32,
    cap0: u32,
    /// per slot, its brick (owner_word) or NO_OWNER, and that brick's world brick
    owner: Vec<u32>,
    slot_b: Vec<IVec3>,
    /// the view of the last fill, whether something changed since (Clip::fill), and the bricks it left waiting
    fill_eye: Option<Vec3>,
    fill_stale: bool,
    n_waiting: usize,
    search: Search,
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
    /// the rigid movers' bricks (none: they are only evaluated directly), their pool (RGBA8Unorm, MV_XY² slots a layer
    /// of 9 texels) and what composites them
    movers: Option<MoverBricks>,
    mv_view: wgpu::TextureView,
    mv_pipe: Pipe<wgpu::ComputePipeline>,
    /// the slots' corners (sharp.rs): REC_TEXELS texels a slot, REC_ROW slots a row, the pool's, then the movers' pool's; and
    /// the triangles the composite makes them from (None: without the setting `sharp`)
    rec_view: wgpu::TextureView,
    #[cfg(test)]
    recs: wgpu::Texture,
    faces: Option<wgpu::Buffer>,
    /// the skinned meshes' bones at this frame's pose (PosedBone::rows)
    bones: Vec<[[f32; 4]; 4]>,
    /// this frame's composite jobs of static bricks: (world brick, level), (slot, list offset, count, 0)
    jobs: Vec<[i32; 8]>,
    lists: Vec<i32>,
    /// evictions since the last report
    evicted: usize,
    /// update cost since the last report: frames, CPU ms (sum, max), bricks scrolled in, slots filled, movers' bricks
    /// composited
    stats: (u32, f64, f64, usize, usize, usize),
    /// since the last report, the slowest frame's CPU ms per step (PHASES) and their sums
    slowest: [f64; PHASES.len()],
    phases: [f64; PHASES.len()],
    /// env CLIP_STATS: report it and the averages (`stats`)
    print_stats: bool,
    /// the blocks holding bricks scrolls took in, filled a budget a frame (`fill_pending`); one whose bricks were
    /// filled meanwhile or left the window (or listed twice) is passed by, and the queue is rebuilt in the current
    /// view's order when it has doubled since the last time
    pending: std::collections::BinaryHeap<Pending>,
    /// its length when it was last rebuilt
    pending0: usize,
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
    /// the skinned meshes' bodies (skin.rs), their bones at this frame's pose and their bounds there
    bodies: Vec<(Body, Vec<PosedBone>, Option<MovedPose>)>,
    clip: Option<Clip>,
    pub last: String,
    /// the last update's ms per step (PHASES)
    pub parts: [f64; PHASES.len()],
    /// the movers that moved this frame (prepare): per mover its bounds at the last frame's pose and at this frame's
    /// (where it turned on or off, at the pose it has)
    pub moved: Vec<MovedPose>,
    /// a skinned mesh's body moved this frame: the shadow factors follow it at once, the probes in their turns
    pub body_moved: bool,
}

/// A mover's bounds at a pose (rigid: rotation `rot`, then translation `pos`): its bounding sphere and its box.
fn moved_pose(f: &crate::fields::Field, rot: Mat3, pos: Vec3, glows: bool) -> MovedPose {
    MovedPose {
        c: (rot * f.ctr + pos).to_array(),
        r: f.rad,
        bc: (rot * (0.5 * (f.lo + f.hi)) + pos).to_array(),
        ax: [rot.x_axis.to_array(), rot.y_axis.to_array(), rot.z_axis.to_array()],
        h: (0.5 * (f.hi - f.lo)).to_array(),
        glows: glows as u32 as f32,
    }
}

/// A body's bounds: the box of its bones, and the sphere about it.
fn body_pose(b: &[PosedBone]) -> MovedPose {
    let (lo, hi) = b.iter().map(|b| b.bounds()).fold((Vec3::MAX, Vec3::MIN), |(l, h), b| (l.min(b.0), h.max(b.1)));
    let (c, h) = ((0.5 * (lo + hi)).to_array(), 0.5 * (hi - lo));
    MovedPose { c, r: h.length(), bc: c, ax: Mat3::IDENTITY.to_cols_array_2d(), h: h.to_array(), glows: 0.0 }
}

fn rot_key(r: Mat3) -> [f32; 9] {
    r.to_cols_array()
}

impl FieldGpu {
    /// `samp` = group-0 sampler (binding 7). Without fields: 1×1 dummies.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, init: Option<FieldsInit>, samp: &wgpu::Sampler) -> Self {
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
                bodies: vec![],
                clip: None,
                last: String::new(),
                parts: Default::default(),
                moved: vec![],
                body_moved: false,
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
            // (they are in the clipmap or nowhere)
            bodies: init.bodies.into_iter().filter(|_| init.clip.as_ref().is_some_and(|c| c.movers_in_clip)).map(|b| (b, vec![], None)).collect(),
            clip: None,
            last: String::new(),
            parts: Default::default(),
            moved: vec![],
            body_moved: false,
        };
        // the pages that stay resident (the movers' fields, every field's coarsest level; all when they fit)
        s.fpool.as_mut().unwrap().upload(queue, &lib, &s.data);
        if let Some(cfg) = init.clip {
            let nl = cfg.levels.min(MAXL);
            // the static pages of levels 0..nl, then the movers'
            let page_tex = device.create_texture(&tex3d_desc("clip pages", [NB as u32, NB as u32, (2 * NB as usize * nl) as u32], wgpu::TextureFormat::R32Uint, READ_BACK));
            let dense_tex = device.create_texture(&tex3d_desc("clip dense", [DENSE as u32, DENSE as u32, ((DENSE as usize + 1) * nl) as u32], wgpu::TextureFormat::R16Float, READ_BACK));
            let l0 = layout(
                device,
                "clip composite g0",
                &[sampler_entry(7), uniform_entry(15), tex3d_entry(16, wgpu::TextureSampleType::Float { filterable: true }), storage_entry(17, true)],
            );
            // (with their corners' records the slots need the fields' triangles and the records' texture)
            let rec_out = wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: REC_FORMAT, view_dimension: wgpu::TextureViewDimension::D2 },
                count: None,
            };
            let mut e1 = vec![
                dyn_uniform_entry(0, std::mem::size_of::<CompU>() as u64),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: MV_FORMAT, view_dimension: wgpu::TextureViewDimension::D3 },
                    count: None,
                },
            ];
            if cfg.sharp {
                e1.extend([storage_entry(5, true), rec_out]);
            }
            let l1 = layout(device, "clip composite g1", &e1);
            let sharp = cfg.sharp;
            let code = move || match sharp {
                true => format!("{}\n{}\n{}", src("fields.wgsl"), src("clip_composite.wgsl"), src("clip_sharp.wgsl")),
                false => format!("{}\n{}", src("fields.wgsl"), src("clip_composite.wgsl")),
            };
            let pipe = compute_pipeline_entry(device, "clip composite", code, if sharp { "sharp" } else { "main" }, &[&l0, &l1]);
            let mv_pipe = compute_pipeline_entry(device, "clip movers", code, if sharp { "sharp_movers" } else { "movers" }, &[&l0, &l1]);
            let movers = (cfg.movers_in_clip && !(s.movers.is_empty() && s.bodies.is_empty())).then(|| MoverBricks::new(nl));
            let mv_dims = if movers.is_some() { [9 * MV_XY, 9 * MV_XY, 9 * MV_LAYERS] } else { [1; 3] };
            let mv_view = device.create_texture(&tex3d_desc("clip mover bricks", mv_dims, MV_FORMAT, wgpu::TextureUsages::STORAGE_BINDING)).create_view(&Default::default());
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
            let (statics, levels) = init.first.expect("FieldsInit::fill_first");
            s.uni.clip = [nl as f32, NB as f32, 0.0, CAP];
            s.uni.clip_dense = [1.0 / DENSE as f32, 1.0 / DENSE as f32, 1.0 / ((DENSE as usize + 1) * nl) as f32, DENSE as f32];
            let (pool_tex, cap_mb) = cfg.pool.unwrap_or_else(|| new_pool(device, cfg.cap_mb.unwrap_or(CLIP_MB), need(&levels)));
            let slots = pool_tex.depth_or_array_layers() / 9 * POOL_XY * POOL_XY;
            s.uni.clip_pool = pool_scale(slots);
            s.uni.clip[2] = slots as f32;
            let rows = (slots + if movers.is_some() { MV_SLOTS as u32 } else { 0 }).div_ceil(REC_ROW);
            let recs = device.create_texture(&match sharp {
                true => rec_desc(REC_ROW, rows, wgpu::TextureUsages::STORAGE_BINDING | READ_BACK),
                false => rec_desc(1, 1, wgpu::TextureUsages::empty()),
            });
            let faces = sharp.then(|| storage_init(device, "clip faces", &init.faces.data()));
            if let Some(f) = &faces {
                println!("SDF clipmap corners: records {:.1} MB, triangles {:.1} MB", (REC_ROW * REC_TEXELS * 16 * rows) as f32 / 1048576.0, f.size() as f32 / 1048576.0);
            }
            let cap = cap_slots(cap_mb).min(slots);
            s.clip = Some(Clip {
                levels,
                filler: Filler::new(statics.clone()),
                statics,
                page_view: page_tex.create_view(&Default::default()),
                page_tex,
                dense_view: dense_tex.create_view(&Default::default()),
                dense_tex,
                pool: (pool_tex.clone(), pool_tex.create_view(&Default::default())),
                slots,
                cap,
                cap0: cap,
                owner: vec![NO_OWNER; slots as usize],
                slot_b: vec![IVec3::ZERO; slots as usize],
                fill_eye: None,
                fill_stale: true,
                n_waiting: 0,
                search: Default::default(),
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
                movers,
                mv_view,
                rec_view: recs.create_view(&Default::default()),
                #[cfg(test)]
                recs,
                faces,
                mv_pipe,
                bones: vec![],
                jobs: vec![],
                lists: vec![],
                evicted: 0,
                stats: (0, 0.0, 0.0, 0, 0, 0),
                slowest: [0.0; PHASES.len()],
                phases: [0.0; PHASES.len()],
                print_stats: std::env::var_os("CLIP_STATS").is_some(),
                pending: Default::default(),
                pending0: 0,
                n_pend: 0,
            });
            s.lib = Some(lib);
            // initial poses, and slots for the bricks around the start camera
            s.prepare(device, queue, &SceneTime { time_ms: 0.0, light_on: true, poses: vec![], joints: vec![] }, ClipView { eye: cfg.cam0, planes: None }, None);
            let (pages, used, cap) = s.clip_mem_mb().unwrap();
            println!("SDF clipmap memory: page table {pages:.1} MB, brick pool {used:.1} of {cap:.1} MB in use ({}; by level {})", s.last, s.clip.as_ref().unwrap().by_level());
            println!("{}; CPU {:.1} MB of pages decoded", s.fpool.as_ref().unwrap().report(), s.lib.as_ref().unwrap().cache_bytes() as f32 / 1048576.0);
        } else {
            s.lib = Some(lib);
        }
        s
    }

    pub fn has_clip(&self) -> bool {
        self.clip.is_some()
    }

    /// Per frame, before the solver: mesh-mover poses and the movers' bricks; the clipmap's window scrolls, the bricks to
    /// composite, and the brick cache's slots (`fill`, ranked from its eye). `budget_us`: the frame's CPU budget for the
    /// work a move brings in (solver::FRAME_CPU_MS): the bricks scrolls took in are filled over the next frames
    /// (`fill_pending`; until then the coarser levels answer there), and the cache's slots are searched and exchanged
    /// over frames (`fill_some`). None: every brick on the frame it enters, every slot the cap allows filled.
    pub fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, t: &SceneTime, view: ClipView, budget_us: Option<f64>) {
        let Some(lib) = self.lib.clone() else { return };
        let cam = view.eye;
        // mesh movers -> instances (+ the direct-evaluation uniform block); which of them moved
        let mut moved = vec![false; self.movers.len()];
        self.moved.clear();
        // MOVED_NOW=0: report no motion (A/B): the probes and shadow factors it updates at once then
        // catch up through their change detection and history as they would for a still object
        let track = std::env::var("MOVED_NOW").map_or(true, |v| v != "0");
        for (k, mv) in self.movers.iter_mut().enumerate() {
            let p = (mv.pose)(t);
            let key = (p.pos, rot_key(p.rot), p.on);
            let f = &lib.fields[mv.field];
            let (c, r) = (f.ctr, f.rad);
            if mv.key != Some(key) {
                match mv.key {
                    _ if !track => {}
                    Some((pos0, rot0, on0)) if on0 || p.on => {
                        let rot0 = Mat3::from_cols_array(&rot0);
                        if on0 {
                            self.moved.push(moved_pose(f, rot0, pos0, mv.glows));
                        }
                        if p.on {
                            self.moved.push(moved_pose(f, p.rot, p.pos, mv.glows));
                        }
                    }
                    _ if p.on => self.moved.push(moved_pose(f, p.rot, p.pos, mv.glows)),
                    _ => {}
                }
                mv.at = Some(moved_pose(f, p.rot, p.pos, mv.glows));
                mv.inv = inv_rigid(p.rot, p.pos);
                (mv.bmin, mv.bmax) = world_box(p.rot, p.pos, f.lo, f.hi);
                mv.on = p.on;
                mv.key = Some(key);
                moved[k] = true;
                let d = [mv.inv[0], mv.inv[1], mv.inv[2], [mv.field as f32, 1.0, 0.0, 0.0]];
                self.inst_data[4 * mv.inst..4 * mv.inst + 4].copy_from_slice(&d);
            }
            let wc = p.rot * c + p.pos;
            self.uni.mv[5 * k] = mv.inv[0];
            self.uni.mv[5 * k + 1] = mv.inv[1];
            self.uni.mv[5 * k + 2] = mv.inv[2];
            self.uni.mv[5 * k + 3] = [wc.x, wc.y, wc.z, if mv.on { r } else { -1.0 }];
            self.uni.mv[5 * k + 4] = [mv.field as f32, mv.mat, mv.light as u32 as f32, mv.fine as u32 as f32];
        }
        // the skinned meshes' bodies, after the movers
        let n_mv = self.movers.len();
        self.uni.mv_n[1] = (n_mv + self.bodies.len()) as u32;
        self.body_moved = false;
        // (the bodies' own materials follow one another: skin.rs materials)
        self.uni.mv_n[2] = self.bodies.iter().find(|b| b.0.own_mats).map_or(0, |b| b.0.mat);
        let mut glows = 0;
        let m = if self.bodies.is_empty() { vec![] } else { crate::scenes::gltf_scene::skin_matrices(t) };
        for (k, (body, was, at)) in self.bodies.iter_mut().enumerate() {
            let now: Vec<PosedBone> = body.bones.iter().map(|b| b.at(&m)).collect();
            let step = now.iter().zip(&*was).map(|(b, w)| b.moved(w)).fold(0.0, f32::max);
            if body.own_mats {
                for (b, x) in now.iter().zip(&body.bones) {
                    self.uni.glow[glows] = (b.rot * x.glow.truncate()).extend(x.glow.w).to_array();
                    glows += 1;
                }
            }
            if now != *was {
                let to = body_pose(&now);
                self.body_moved = track;
                (*was, *at) = (now, Some(to));
                moved.push(true);
            } else {
                moved.push(false);
            }
            let b = at.unwrap();
            self.uni.mv[5 * (n_mv + k)] = [body.drawn[0] as f32, body.drawn[1] as f32, 0.0, 0.0];
            self.uni.mv[5 * (n_mv + k) + 3] = [b.c[0], b.c[1], b.c[2], b.r];
            self.uni.mv[5 * (n_mv + k) + 4] = [if body.own_mats { body.bones.len() as f32 - 1.0 } else { 0.0 }, body.mat as f32, 0.0, if track { step } else { 0.0 }];
        }
        if moved[..n_mv].contains(&true) {
            queue.write_buffer(&self.data, 0, bytemuck::cast_slice(&self.inst_data));
        }
        if let Some(clip) = self.clip.as_mut() {
            let t0 = bevy::platform::time::Instant::now();
            let mut ph = [0.0f64; PHASES.len()];
            let mut lap = bevy::platform::time::Instant::now();
            let mut mark = |ph: &mut [f64; PHASES.len()], k: usize| {
                let t = bevy::platform::time::Instant::now();
                ph[k] += (t - lap).as_secs_f64() * 1e3;
                lap = t;
            };
            let mut now = clip.scroll(cam, budget_us.is_some());
            mark(&mut ph, 0);
            // the bricks a scroll took in wait their turn, but the coarsest level's (its fallback is no finer level's)
            let wait = budget_us.is_some();
            let nl = clip.levels.len();
            let mut n_dirty = now.iter().map(|b| b.mask.count_ones() as usize).sum::<usize>();
            if wait {
                now.retain(|b| {
                    if b.li < nl - 1 {
                        clip.pending.push(Pending::new(b.li, b.b, clip.levels[b.li].h, &view));
                    }
                    b.li == nl - 1
                });
                if clip.pending.len() > 2 * clip.pending0 + 4096 {
                    clip.rebuild_pending(&view);
                }
            } else if clip.n_pend > 0 {
                // these, and any still waiting from frames with a budget
                clip.rebuild_pending(&view);
                now = std::mem::take(&mut clip.pending).into_iter().filter_map(|p| clip.levels[p.li].block(p.li, IVec3::from_array(p.b))).collect();
            }
            mark(&mut ph, 1);
            for blocks in now.chunks(BLOCKS_AT_ONCE) {
                for f in clip.statics.fill(blocks) {
                    clip.put_static(f);
                }
            }
            if let Some(us) = budget_us.filter(|_| wait) {
                n_dirty += clip.fill_pending(us);
            }
            mark(&mut ph, 2);
            if let Some(mb) = clip.movers.as_mut() {
                // (not the lamps: sdf_clip.wgsl clip_mv)
                let mut rigid: Vec<Option<Rigid>> = self.movers.iter().zip(&moved).map(|(m, &moved)| m.at.filter(|_| m.on && !m.light).map(|at| Rigid { inst: m.inst as i32, n: 1, at, moved })).collect();
                clip.bones.clear();
                for ((body, now, at), &moved) in self.bodies.iter().zip(&moved[n_mv..]) {
                    let (inst, n) = bones(clip.bones.len(), now.len());
                    clip.bones.extend(now.iter().enumerate().map(|(i, b)| b.rows(body.bone_mat(i))));
                    rigid.push(at.map(|at| Rigid { inst, n, at, moved }));
                }
                let lv: Vec<(f32, IVec3)> = clip.levels.iter().map(|l| (l.h, l.o)).collect();
                mb.update(&lv, &rigid, view.eye, |li, e, w| {
                    clip.levels[li].set_word(1, e as u32, w);
                });
            }
            mark(&mut ph, 3);
            // the cache: slots to the waiting bricks, in the order of `rank`
            let (n_band, waiting) = if wait { clip.fill_some(view.eye) } else { clip.fill(view.eye) };
            mark(&mut ph, 4);
            for (li, lv) in clip.levels.iter_mut().enumerate() {
                let o = lv.o;
                self.uni.clip_lv[li] = [lv.h, 8.0 * o.x as f32, 8.0 * o.y as f32, 8.0 * o.z as f32];
                for (lo, hi) in lv.take_dense_dirty() {
                    let n = (hi - lo).as_uvec3();
                    // its rows packed: wgpu's D3D12 takes a copy's layers to lie the copy's own height apart,
                    // whatever rows_per_image says
                    let mut texels: Vec<u16> = Vec::with_capacity((n.x * n.y * n.z) as usize);
                    for z in lo.z..hi.z {
                        for y in lo.y..hi.y {
                            texels.extend_from_slice(&lv.dense[dense_index(IVec3::new(lo.x, y, z))..][..n.x as usize]);
                        }
                    }
                    let write = |z: i32, depth: u32| {
                        queue.write_texture(
                            wgpu::TexelCopyTextureInfo {
                                texture: &clip.dense_tex,
                                mip_level: 0,
                                origin: wgpu::Origin3d { x: lo.x as u32, y: lo.y as u32, z: li as u32 * (DENSE as u32 + 1) + z as u32 },
                                aspect: wgpu::TextureAspect::All,
                            },
                            bytemuck::cast_slice(&texels),
                            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(2 * n.x), rows_per_image: Some(n.y) },
                            wgpu::Extent3d { width: n.x, height: n.y, depth_or_array_layers: depth },
                        );
                    };
                    write(lo.z, n.z);
                    if lo.z == 0 {
                        write(DENSE, 1);
                    }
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
            }
            let n_mv = clip.movers.as_ref().map_or(0, |m| m.jobs.len());
            if !clip.jobs.is_empty() || n_mv > 0 {
                clip.upload_jobs(device, queue);
            }
            mark(&mut ph, 6);
            self.parts = ph;
            let used = clip.cap as usize - clip.free.len();
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            let over = format!(" of {} ({waiting} bricks waiting for one, {} pending)", clip.cap, clip.n_pend);
            self.last = format!("{n_dirty} bricks dirty, {n_band} slots filled, {used} slots in use{over}, cpu {ms:.1} ms");
            // env CLIP_STATS: every STATS_FRAMES frames, the update's average cost (a line written takes a frame milliseconds)
            if clip.print_stats {
                if ms > clip.stats.2 {
                    clip.slowest = ph;
                }
                clip.phases.iter_mut().zip(ph).for_each(|(a, v)| *a += v);
                let levels = if clip.stats.0 + 1 == STATS_FRAMES { clip.by_level() } else { String::new() };
                let st = &mut clip.stats;
                *st = (st.0 + 1, st.1 + ms, st.2.max(ms), st.3 + n_dirty, st.4 + n_band, st.5 + n_mv);
                if st.0 == STATS_FRAMES {
                    let n = st.0 as f64;
                    println!(
                        "SDF clipmap updates: {} frames, cpu {:.2} ms avg ({}; {:.2} max: {}), {:.0} bricks dirty, {:.0} slots filled and {:.0} movers' bricks composited a frame, {} evicted, {used} slots in use{over}, by level {}",
                        st.0,
                        st.1 / n,
                        PHASES.iter().zip(clip.phases).map(|(p, v)| format!("{p} {:.2}", v / n)).collect::<Vec<_>>().join(", "),
                        st.2,
                        PHASES.iter().zip(clip.slowest).map(|(p, v)| format!("{p} {v:.1}")).collect::<Vec<_>>().join(", "),
                        st.3 as f64 / n,
                        st.4 as f64 / n,
                        st.5 as f64 / n,
                        clip.evicted,
                        levels
                    );
                    *st = (0, 0.0, 0.0, 0, 0, 0);
                    clip.evicted = 0;
                    clip.phases = Default::default();
                }
            }
        }
        queue.write_buffer(&self.u, 0, bytemuck::bytes_of(&self.uni));
    }

    /// Composite this frame's slots (before the solver): per chunk of CHUNK_JOBS jobs, the composite into the staging
    /// buffer, then each job's copy into its slot; and the movers' bricks, which the composite writes in place.
    pub fn encode(&mut self, enc: &mut wgpu::CommandEncoder, timer: &mut GpuTimer) {
        let Some(clip) = self.clip.as_mut() else { return };
        let Some(g1) = clip.g1.as_ref() else { return };
        let chunks = clip.jobs.len().div_ceil(CHUNK_JOBS as usize);
        if let (Some(mb), Some(pipe)) = (clip.movers.as_mut().filter(|m| !m.jobs.is_empty()), clip.mv_pipe.get()) {
            serial_barrier(enc);
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("clip movers"), timestamp_writes: timer.writes("clip movers") });
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &clip.g0, &[]);
            pass.set_bind_group(1, g1, &[(chunks as u64 * COMP_U_STRIDE) as u32]);
            pass.dispatch_workgroups(mb.jobs.len() as u32, 1, 1);
            mb.jobs.clear();
        }
        let (false, Some(pipe)) = (clip.jobs.is_empty(), clip.pipe.get()) else { return };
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

    /// group 0 bindings 5, 6 and 12 to 14 in clipmap mode: the brick pool, the page table, the dense samples, the
    /// movers' brick pool and the slots' corners
    pub fn clip_views(&self) -> Option<[wgpu::TextureView; 5]> {
        let c = self.clip.as_ref()?;
        Some([c.pool.1.clone(), c.page_view.clone(), c.dense_view.clone(), c.mv_view.clone(), c.rec_view.clone()])
    }

    /// (page table and dense samples, brick pool in use, the cap) MB
    pub fn clip_mem_mb(&self) -> Option<(f32, f32, f32)> {
        let c = self.clip.as_ref()?;
        let mb = 1.0 / 1048576.0;
        let fixed = c.levels.len() * (c.levels[0].page.len() * 8 + c.levels[0].dense.len() * 2);
        Some((fixed as f32 * mb, ((c.cap as usize - c.free.len()) * BRICK_BYTES) as f32 * mb, (c.cap as usize * BRICK_BYTES) as f32 * mb))
    }

    /// The brick cache's memory cap, MB (None: the start's): at most the pool allocated then (ClipCfg::cap_mb, or all
    /// the scene can need). Lowering it evicts bricks (Clip::fill's order); raising it lets more fill.
    pub fn set_cap_mb(&mut self, mb: Option<f32>) {
        let Some(c) = self.clip.as_mut() else { return };
        let cap = mb.map_or(c.cap0, |mb| cap_slots(mb).min(c.slots));
        if cap != c.cap {
            c.set_cap(cap);
        }
    }
}

/// frames between update-cost reports
const STATS_FRAMES: u32 = 240;
/// the update's steps, timed apart in the report: scroll (`Clip::scroll`), the pending queue, the bricks'
/// static part (put_static), the movers' bricks (clip_movers.rs), the cache fill, the dense and page uploads, the composite jobs'
/// field pages and upload
pub const PHASES: [&str; 7] = ["scroll", "queue", "bricks", "movers", "fill", "upload", "jobs"];
/// workgroups along a dispatch axis (WebGPU's maxComputeWorkgroupsPerDimension)
const MAX_WG: u32 = 65535;
/// pool slots along x and y (sdf_clip.wgsl clip_slot)
const POOL_XY: u32 = 64;
/// what the tests read back
const READ_BACK: wgpu::TextureUsages = if cfg!(test) { wgpu::TextureUsages::COPY_SRC } else { wgpu::TextureUsages::empty() };
/// a slot's bytes (9³ RG8Unorm texels; its corners' record, with the setting `sharp`, comes on top)
const BRICK_BYTES: usize = 9 * 9 * 9 * 2;
/// the brick cache's memory cap, MB, where the GPU's memory is unknown (`--clip-mb`, setting clipMB)
pub const CLIP_MB: f32 = 128.0;
/// The cap to try where the GPU has no room for one of mb MB (None: nothing less is worth trying).
pub fn fallback_mb(mb: f32) -> Option<f32> {
    [CLIP_MB, CLIP_MB / 2.0].into_iter().find(|&l| l < mb)
}
/// The cap by default on the web, which doesn't tell the GPU's memory: 256 MB, or CLIP_MB at least where the largest
/// buffer the GPU offers is smaller. (The page asks for CLIP_MB on touch devices and with the Low preset.)
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
pub fn web_cap_mb(l: &wgpu::Limits) -> f32 {
    let most = l.max_buffer_size.min(l.max_storage_buffer_binding_size as u64);
    (most as f64 / 1048576.0).clamp(CLIP_MB as f64, 256.0) as f32
}
/// The cap by default on a GPU with `memory` bytes: 1/32 of it, from CLIP_MB to 512 MB.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub fn default_cap_mb(memory: Option<u64>) -> f32 {
    memory.map_or(CLIP_MB, |b| (b as f64 / 32.0 / 1048576.0).clamp(CLIP_MB as f64, 512.0) as f32)
}
/// The slots a cap of mb MB holds.
fn cap_slots(mb: f32) -> u32 {
    (mb.max(0.0) as f64 * 1048576.0 / BRICK_BYTES as f64) as u32
}
/// The pool's slots for a cap of mb MB and a scene that can need `need`: whole layers of POOL_XY², at most the 3D
/// texture's depth `lim`.
fn pool_slots(mb: f32, need: u32, lim: u32) -> u32 {
    cap_slots(mb).min(need).div_ceil(POOL_XY * POOL_XY).clamp(1, lim / 9) * POOL_XY * POOL_XY
}
/// The texels of a pool of `slots`.
fn pool_dims(slots: u32) -> [u32; 3] {
    [9 * POOL_XY, 9 * POOL_XY, 9 * slots / (POOL_XY * POOL_XY)]
}
/// Its uniform, SdfU::clip_pool: one over each of them, and over the movers' pool's layers.
fn pool_scale(slots: u32) -> [f32; 4] {
    let [x, y, z] = pool_dims(slots).map(|v| 1.0 / v as f32);
    [x, y, z, 1.0 / MV_LAYERS as f32]
}
fn pool_texture(device: &wgpu::Device, slots: u32) -> wgpu::Texture {
    device.create_texture(&tex3d_desc("clip brick pool", pool_dims(slots), wgpu::TextureFormat::Rg8Unorm, READ_BACK))
}
/// A pool of `slots`, and whether the GPU had no room for it (the texture is no good then).
fn try_pool(device: &wgpu::Device, slots: u32) -> (wgpu::Texture, impl Future<Output = bool> + use<>) {
    let scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let tex = pool_texture(device, slots);
    let err = scope.pop();
    (tex, async move { err.await.is_some() })
}
/// The pool for a cap of mb MB and a scene that can need `need` slots, or for the next smaller (`fallback_mb`) while the
/// GPU has no room for it; and that cap. (The web can't wait for the answer here: render.rs PoolWait.)
#[cfg_attr(target_arch = "wasm32", allow(unused_mut))]
fn new_pool(device: &wgpu::Device, mut mb: f32, need: u32) -> (wgpu::Texture, f32) {
    let lim = device.limits().max_texture_dimension_3d;
    #[cfg(not(target_arch = "wasm32"))]
    while let Some(less) = fallback_mb(mb) {
        let (tex, failed) = try_pool(device, pool_slots(mb, need, lim));
        if !bevy::tasks::block_on(failed) {
            return (tex, mb);
        }
        println!("clipmap: no memory for a brick cache of {mb} MB, {less} MB instead");
        mb = less;
    }
    (pool_texture(device, pool_slots(mb, need, lim)), mb)
}
/// The most slots a scene can need: per level, the bricks it stores if its window holds the scene and so never moves,
/// else up to every brick of the window.
fn need(levels: &[Level]) -> u32 {
    levels.iter().map(|l| if l.pinned.is_some() { l.want.len() as u32 } else { (NB * NB * NB) as u32 }).sum()
}
/// the movers' brick pool: the distance and the material id of a slot in its first two channels (a format that
/// WebGPU lets a shader write)
const MV_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
/// the slots' corners: four words a texel, the texels a slot takes, the slots a row (fields.wgsl REC_ROW)
const REC_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Uint;
const REC_TEXELS: u32 = 24;
const REC_ROW: u32 = 128;
/// Their texture, of `rows` rows of `row` slots.
pub fn rec_desc(row: u32, rows: u32, extra: wgpu::TextureUsages) -> wgpu::TextureDescriptor<'static> {
    wgpu::TextureDescriptor {
        label: Some("clip corners"),
        size: wgpu::Extent3d { width: REC_TEXELS * row, height: rows, depth_or_array_layers: 1 },
        dimension: wgpu::TextureDimension::D2,
        ..tex3d_desc("", [1; 3], REC_FORMAT, extra)
    }
}
/// a slot's owner word: level << 28 | page; none
const NO_OWNER: u32 = u32::MAX;
fn owner_word(li: usize, e: u32) -> u32 {
    (li as u32) << 28 | e
}
/// a page word without a slot yet: the next coarser level answers (sdf_clip.wgsl CLIP_UNFILLED)
pub const CLIP_UNFILLED: u32 = NO_SLOT | 0x7fff;
/// with a budget, the frames a search of the cache takes (`Clip::fill_some`), the bricks and slots each keeps at most
/// for the exchange, and the slots filled a frame
const SEARCH_PARTS: usize = 16;
const SEARCH_KEEP: usize = 512;
const FILL_PER_FRAME: usize = 256;
/// jobs a composite dispatch writes into the staging buffer (a multiple of STAGE_LANES)
const CHUNK_JOBS: u32 = 1200;
/// jobs side by side in the staging buffer's 256-byte rows (20 bytes each: clip_composite.wgsl STAGE_LANES)
const STAGE_LANES: u32 = 12;
/// a group of STAGE_LANES jobs' bytes in the staging buffer: 81 rows of 256
const STAGE_GROUP: u64 = 81 * 256;
/// the composite uniforms' stride (dynamic offsets: WebGPU's minUniformBufferOffsetAlignment)
const COMP_U_STRIDE: u64 = 256;
/// composited distances are clamped to CAP voxels (at least the band plus a brick's half diagonal), so the instances
/// listed for a brick are those within CAP voxels of it
pub const CAP: f32 = 10.0;
/// from a dense sample to the farthest of the brick's voxels nearest it (the 9³ voxels split in 2³ blocks around the
/// samples: at most 2½ voxels per axis)
pub const DENSE_REACH: f32 = 4.3302;
/// blocks filled at once, before their bricks are put in place (what they hold until then is large); on the web, which
/// has one thread, few, as the first fill gives way to the page between them
const BLOCKS_AT_ONCE: usize = if cfg!(target_arch = "wasm32") { 8 } else { 512 };
/// Nominal CPU cost of filling one brick a scroll took in, µs, where the frame does it (the web)
const BRICK_US: f64 = 1.5;
/// The part of the frame's CPU budget that goes to those bricks there: the coarser levels answer until they are filled
const FILL_SHARE: f64 = 0.25;
/// Bricks a frame hands to the clipmap's thread at most, where there is one: what is ready is put in place on a later
/// frame, at a small part of a millisecond per thousand
const BRICKS_PER_FRAME: usize = 2048;

/// world brick b's page (toroidal), x fastest
pub fn page_index(b: IVec3) -> usize {
    let s = b.rem_euclid(IVec3::splat(NB));
    (s.x + NB * (s.y + NB * s.z)) as usize
}

/// block b's (BLOCK³ bricks, the lowest BLOCK times it) element of Level::pend (toroidal), x fastest
fn block_cell(b: IVec3) -> usize {
    let s = b.rem_euclid(IVec3::splat(BLOCKS as i32));
    (s.x + BLOCKS as i32 * (s.y + BLOCKS as i32 * s.z)) as usize
}

/// The bricks of block b in the window from origin o, a bit each (`brick_bit`).
fn held(o: IVec3, b: IVec3) -> u64 {
    let all = IVec3::splat(BLOCK);
    let (lo, hi) = ((o - b * BLOCK).clamp(IVec3::ZERO, all), (o + NB - b * BLOCK).clamp(IVec3::ZERO, all));
    if lo == IVec3::ZERO && hi == all {
        return u64::MAX;
    }
    if lo.cmpge(hi).any() {
        return 0;
    }
    let row = ((1u64 << (hi.x - lo.x)) - 1) << lo.x;
    let layer = (lo.y..hi.y).fold(0, |m, y| m | row << (BLOCK * y));
    (lo.z..hi.z).fold(0, |m, z| m | layer << (BLOCK * BLOCK * z))
}

/// The blocks with a brick in the window from origin o.
fn window_blocks(o: IVec3) -> impl Iterator<Item = IVec3> {
    let (lo, hi) = (o.div_euclid(IVec3::splat(BLOCK)), (o + NB - 1).div_euclid(IVec3::splat(BLOCK)));
    (lo.z..=hi.z).flat_map(move |z| (lo.y..=hi.y).flat_map(move |y| (lo.x..=hi.x).map(move |x| IVec3::new(x, y, z))))
}

/// The box of brick b's voxel centres (with its neighbours' first layer, as its slot holds them) at voxel h.
pub fn brick_box(b: IVec3, h: f32) -> (Vec3, Vec3) {
    ((b.as_vec3() * 8.0 + 0.5) * h, (b.as_vec3() * 8.0 + 8.5) * h)
}

/// Brick b's centre at voxel h.
pub fn brick_centre(b: IVec3, h: f32) -> Vec3 {
    (b.as_vec3() * 8.0 + 4.5) * h
}

/// Brick b's dense sample j (x fastest): sample 2b + k sits at voxel 8b + 4k + 1½ (centre (4j + 2)·h).
pub fn dense_sample(b: IVec3, j: usize, h: f32) -> Vec3 {
    let k = IVec3::new(j as i32 & 1, (j as i32 >> 1) & 1, j as i32 >> 2);
    ((b * 8 + k * 4).as_vec3() + 2.0) * h
}

/// world dense sample j's element of Level::dense (toroidal), x fastest
fn dense_index(j: IVec3) -> usize {
    let s = j.rem_euclid(IVec3::splat(DENSE));
    (s.x + DENSE * (s.y + DENSE * s.z)) as usize
}

impl Clip {
    /// The static page word of level li's page e, to be uploaded with the frame.
    fn set_word(&mut self, li: usize, e: u32, w: u32) {
        if self.levels[li].set_word(0, e, w) && w == CLIP_UNFILLED {
            self.fill_stale = true;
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

    /// A composite job: brick b of level li into slot w (page word: the slot, maybe with LIGHT), listing `list`.
    fn job(&mut self, li: usize, b: IVec3, w: u32, list: &[i32]) {
        let slot = w & !LIGHT;
        self.jobs.push([b.x, b.y, b.z, li as i32, slot as i32, self.lists.len() as i32, list.len() as i32, 0]);
        self.lists.extend_from_slice(list);
    }

    /// Brick b of level li's `rank`.
    fn rank(&self, eye: Vec3, li: usize, b: IVec3) -> u64 {
        rank(eye, self.levels.len(), li, self.levels[li].h, b)
    }

    /// Per level, the finest first: the bricks with a slot of those that need one.
    fn by_level(&self) -> String {
        let of = |lv: &Level| format!("{}/{}", lv.want.keys().filter(|&&e| lv.page[e as usize] & NO_SLOT == 0).count(), lv.want.len());
        self.levels.iter().map(of).collect::<Vec<_>>().join(" ")
    }

    /// `fill` with a budget: a search over SEARCH_PARTS frames, each ranking a part of the pages and of the slots and
    /// keeping the waiting bricks of the lowest rank and the residents of the highest; the frames after its end exchange
    /// them, FILL_PER_FRAME a frame, while the next one runs. Returns the slots filled and the bricks last found waiting.
    fn fill_some(&mut self, eye: Vec3) -> (usize, usize) {
        if self.search.part == SEARCH_PARTS && (self.fill_stale || self.n_waiting > 0 && self.fill_eye != Some(eye) || self.search.more && self.search.next.0.is_empty()) {
            self.search.part = 0;
            self.search.waiting = 0;
            self.search.more = false;
            self.fill_stale = false;
            self.fill_eye = Some(eye);
        }
        if self.search.part < SEARCH_PARTS {
            let i = self.search.part;
            let part = |n: usize| n * i / SEARCH_PARTS..n * (i + 1) / SEARCH_PARTS;
            let mut wait: Vec<(u64, u32)> = vec![];
            let n3 = (NB * NB * NB) as usize;
            for k in part(self.levels.len() * n3).step_by(BLOCK as usize) {
                let (li, e) = (k / n3, k % n3);
                let lv = &self.levels[li];
                let row = &lv.page[e..e + BLOCK as usize];
                if !row.contains(&CLIP_UNFILLED) {
                    continue;
                }
                let waits = lv.row_waits(e);
                for e in (0..row.len()).filter(|&x| row[x] == CLIP_UNFILLED && waits >> x & 1 == 0).map(|x| (e + x) as u32) {
                    wait.push((self.rank(eye, li, lv.brick(e)), owner_word(li, e)));
                }
            }
            self.search.waiting += wait.len();
            if wait.len() > SEARCH_KEEP {
                wait.select_nth_unstable(SEARCH_KEEP);
                wait.truncate(SEARCH_KEEP);
                self.search.more = true;
            }
            let mut held: Vec<(u64, u32)> = vec![];
            if self.free.len() < SEARCH_PARTS * SEARCH_KEEP {
                held.extend(part(self.cap as usize).filter(|&s| self.owner[s] != NO_OWNER).map(|s| (self.rank(eye, (self.owner[s] >> 28) as usize, self.slot_b[s]), s as u32)));
                if held.len() > SEARCH_KEEP {
                    let keep = held.len() - SEARCH_KEEP;
                    held.select_nth_unstable(keep);
                    held.drain(..keep);
                }
            }
            let sr = &mut self.search;
            sr.found.0.extend(wait);
            sr.found.1.extend(held);
            sr.part += 1;
            if sr.part == SEARCH_PARTS {
                sr.next = std::mem::take(&mut sr.found);
                // each popped from its end: the lowest rank to fill, the highest to evict
                sr.next.0.sort_unstable_by(|a, b| b.cmp(a));
                sr.next.1.sort_unstable();
                self.n_waiting = sr.waiting;
            }
        }
        let stale = self.fill_stale;
        let mut n = 0;
        while n < FILL_PER_FRAME {
            let Some((r, o)) = self.search.next.0.pop() else { break };
            let (li, e) = ((o >> 28) as usize, o & ((1 << 28) - 1));
            // (its window may have moved on since)
            let lv = &self.levels[li];
            if lv.page[e as usize] != CLIP_UNFILLED || lv.waits(e as usize) {
                continue;
            }
            let slot = self.free.pop().or_else(|| {
                let (vr, s) = self.search.next.1.pop()?;
                // (the slot may have another brick by now)
                let o = self.owner[s as usize];
                let now = if o == NO_OWNER { 0 } else { self.rank(eye, (o >> 28) as usize, self.slot_b[s as usize]) };
                (vr.min(now) > r).then(|| {
                    self.evict(s);
                    s
                })
            });
            let Some(slot) = slot else {
                self.search.next = Default::default();
                self.search.more = false;
                break;
            };
            self.give(slot, li, e);
            n += 1;
        }
        // an evicted brick waits, but ranks after those that stayed: no reason to search again
        self.fill_stale = stale;
        (n, self.n_waiting)
    }

    /// Slot `slot` to the waiting brick of level li's page e, and its composite job.
    fn give(&mut self, slot: u32, li: usize, e: u32) {
        let want = &self.levels[li].want[&e];
        let (b, light, list) = (want.b, want.light, want.list.clone());
        let w = slot | if light { LIGHT } else { 0 };
        self.owner[slot as usize] = owner_word(li, e);
        self.slot_b[slot as usize] = b;
        self.set_word(li, e, w);
        self.job(li, b, w, &list);
    }

    /// The brick cache: slots to the bricks waiting for one (wants whose page reads CLIP_UNFILLED) in rank order; with
    /// no slot free a brick takes the slot of the resident brick of the highest rank, if that is higher than its own.
    /// It runs when the eye, the waiting bricks, the free slots or the cap changed. Returns the slots filled and the
    /// bricks still waiting.
    fn fill(&mut self, eye: Vec3) -> (usize, usize) {
        if !self.fill_stale && (self.n_waiting == 0 || self.fill_eye == Some(eye)) {
            return (0, self.n_waiting);
        }
        self.fill_eye = Some(eye);
        let mut wait: Vec<(usize, u32, IVec3)> = vec![];
        for (li, lv) in self.levels.iter().enumerate() {
            wait.extend(lv.want.iter().filter(|(e, _)| lv.page[**e as usize] == CLIP_UNFILLED).map(|(&e, w)| (li, e, w.b)));
        }
        // the waiting, in rank order
        let mut cand: Vec<(u64, usize)> = wait.par_iter().enumerate().map(|(i, c)| (self.rank(eye, c.0, c.2), i)).collect();
        cand.par_sort_unstable();
        // the residents of the highest rank, as many as the slots short, highest first
        let short = cand.len().saturating_sub(self.free.len());
        let mut victims: Vec<(u64, u32)> = vec![];
        if short > 0 {
            victims = (0..self.cap)
                .into_par_iter()
                .filter(|&s| self.owner[s as usize] != NO_OWNER)
                .map(|s| (self.rank(eye, (self.owner[s as usize] >> 28) as usize, self.slot_b[s as usize]), s))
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
            let (li, e, _) = wait[i];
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
            self.give(slot, li, e);
            n += 1;
        }
        // the bricks its evictions unfilled rank after every resident
        self.fill_stale = false;
        self.search = Default::default();
        self.n_waiting = wait.len() - n + vi;
        (n, self.n_waiting)
    }

    /// A frame's part of the bricks scrolls took in: on the web the budget's (`us`), filled
    /// here; natively up to BRICKS_PER_FRAME handed to the clipmap's thread, and those it has ready put in place.
    /// Returns how many bricks were.
    fn fill_pending(&mut self, us: f64) -> usize {
        let mut n = if cfg!(target_arch = "wasm32") { (us * FILL_SHARE / BRICK_US).max(1.0) as i64 } else { BRICKS_PER_FRAME as i64 };
        let mut blocks = vec![];
        while n > 0 && self.filler.ready() {
            let Some(p) = self.pending.pop() else { break };
            if let Some(b) = self.levels[p.li].block(p.li, IVec3::from_array(p.b)) {
                n -= b.mask.count_ones() as i64;
                blocks.push(b);
            }
        }
        self.filler.next(blocks).into_iter().map(|f| self.put_static(f)).sum()
    }

    /// The pending queue anew: the blocks with bricks to fill, in the order of `view`.
    fn rebuild_pending(&mut self, view: &ClipView) {
        let mut v: Vec<Pending> = vec![];
        for (li, lv) in self.levels.iter().enumerate() {
            v.extend(lv.blocks(li).iter().map(|b| Pending::new(li, b.b, lv.h, view)));
        }
        self.pending0 = v.len();
        self.pending = v.into();
    }

    /// Puts a filled block's bricks in place, those still to be filled (`pend`; a brick may have left the window since,
    /// or been filled twice); returns how many.
    fn put_static(&mut self, f: Filled) -> usize {
        let mut n = 0;
        for (b, brick, ds) in f.bricks {
            if let Some(band) = self.levels[f.li].put(b, brick, ds) {
                // a band brick waits for a slot (fill)
                self.fill_stale |= band;
                n += 1;
            }
        }
        self.n_pend -= n;
        n
    }

    /// Slot s's brick gives it up: its page reads CLIP_UNFILLED until a slot is free for it again.
    fn evict(&mut self, s: u32) {
        let o = std::mem::replace(&mut self.owner[s as usize], NO_OWNER);
        self.set_word((o >> 28) as usize, o & ((1 << 28) - 1), CLIP_UNFILLED);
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

    /// Moves the windows after the camera and returns the bricks they take in, to be filled; the bricks these replace are
    /// gone at once (`Level::clear`).
    /// With a budget (`share`) one level's window moves a frame, the finest first, unless another is a brick more late.
    fn scroll(&mut self, cam: Vec3, share: bool) -> Vec<Block> {
        let mut out: Vec<Block> = vec![];
        let mut freed = vec![];
        for (li, lv) in self.levels.iter_mut().enumerate() {
            // re-centre (by whole bricks) when the camera is more than two bricks off the window's centre
            let c = cam / (8.0 * lv.h);
            let mut o2 = lv.o;
            for k in 0..if lv.pinned.is_some() { 0 } else { 3 } {
                if (c[k] - (o2[k] as f32 + NB as f32 / 2.0)).abs() > if share && !out.is_empty() { 3.0 } else { 2.0 } {
                    o2[k] = centred(c[k]);
                }
            }
            if o2 != lv.o {
                let new = lv.scroll(li, o2);
                self.n_pend += new.iter().map(|b| lv.clear(b, &mut freed)).sum::<usize>();
                out.extend(new);
            }
        }
        freed.into_iter().for_each(|w| self.release(w));
        self.fill_stale |= !out.is_empty();
        out
    }

    /// This frame's jobs, lists and uniforms to the GPU (buffers grow to fit): the static bricks', a chunk each, then
    /// the movers' as one.
    fn upload_jobs(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let (mut jobs, mut lists) = (self.jobs.clone(), self.lists.clone());
        if let Some(m) = &self.movers {
            let at = lists.len() as i32;
            jobs.extend(m.jobs.iter().map(|j| [j[0], j[1], j[2], j[3], j[4], j[5] + at, j[6], 0]));
            lists.extend(&m.lists);
        }
        let n_jobs = jobs.len() as u32;
        // the bones' rows after them, each in place of two jobs
        jobs.extend_from_slice(bytemuck::cast_slice(&self.bones));
        let jb = (jobs.len() * 32) as u64;
        let lb = (lists.len().max(1) * 4) as u64;
        let stat = self.jobs.len() as u32;
        // (first job, jobs) per dispatch
        let runs: Vec<(u32, u32)> = (0..stat).step_by(CHUNK_JOBS as usize).map(|a| (a, CHUNK_JOBS.min(stat - a))).chain([(stat, n_jobs - stat)]).collect();
        let mut rebind = self.g1.is_none();
        if self.comp_u.size() < runs.len() as u64 * COMP_U_STRIDE {
            self.comp_u = comp_u_buffer(device, runs.len().next_power_of_two());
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
            let mut to = vec![u, self.jobs_buf.as_entire_binding(), self.list_buf.as_entire_binding(), self.stage.as_entire_binding(), wgpu::BindingResource::TextureView(&self.mv_view)];
            if let Some(f) = &self.faces {
                to.extend([f.as_entire_binding(), wgpu::BindingResource::TextureView(&self.rec_view)]);
            }
            self.g1 = Some(bind_group(device, "clip composite g1", &self.l1, &to));
        }
        queue.write_buffer(&self.jobs_buf, 0, bytemuck::cast_slice(&jobs));
        if !lists.is_empty() {
            queue.write_buffer(&self.list_buf, 0, bytemuck::cast_slice(&lists));
        }
        let mut cu = CompU::zeroed();
        for (l, lv) in self.levels.iter().enumerate() {
            cu.lv[l] = [lv.h, CAP * lv.h, 0.0, 0.0];
        }
        let mut bytes = vec![0u8; runs.len() * COMP_U_STRIDE as usize];
        for (c, (first, n)) in runs.into_iter().enumerate() {
            cu.pool = [0, n_jobs, n, first];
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

    /// The static distance on the borders between bricks (sdf_clip.wgsl clip_at), on every backend and shader compiler there
    /// is: a ramp in 4^3 bricks, each in a slot of its own, read where a border runs and a rounding beside it. A read from
    /// one brick's slot at the other's place is 8 of the ramp's steps off. Needs a GPU: run with --ignored.
    #[test]
    #[ignore]
    fn the_gpu_reads_brick_borders() {
        crate::shaders::tests::init_once();
        let scene = crate::scenes::gltf_scene::WGSL.iter().flatten().next().unwrap();
        let text = crate::solver::Prelude { scene, sdf: "sdf_clip.wgsl", fixed: true, rects: 0, movers_in_clip: false, mover_fine: false, coats: false, sharp: false, sky: None }.text();
        let src = format!("{text}\n@group(1) @binding(0) var<storage, read> t_p: array<vec4f>;\n@group(1) @binding(1) var<storage, read_write> t_d: array<f32>;
@compute @workgroup_size(64) fn read_points(@builtin(global_invocation_id) i: vec3u) {{ var h: f32; var l: i32; t_d[i.x] = clip_dh_l(t_p[i.x].xyz, 0, &h, &l) / h; }}");
        let steps = |v: Vec3| 80.0 + v.element_sum();
        let mut wrong = vec![];
        for (backend, compiler) in [(wgpu::Backends::VULKAN, "fxc"), (wgpu::Backends::METAL, "fxc"), (wgpu::Backends::DX12, "fxc"), (wgpu::Backends::DX12, "dxc")] {
            unsafe { std::env::set_var("WGPU_DX12_COMPILER", compiler) };
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor { backends: backend, backend_options: wgpu::BackendOptions::from_env_or_default(), ..wgpu::InstanceDescriptor::new_without_display_handle() });
            let options = wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() };
            let Ok(adapter) = bevy::tasks::block_on(instance.request_adapter(&options)) else { continue };
            let (device, queue) = bevy::tasks::block_on(adapter.request_device(&wgpu::DeviceDescriptor { required_limits: adapter.limits(), ..Default::default() })).unwrap();
            let texture = |dims: [u32; 3], format: wgpu::TextureFormat, texel: u32, data: &[u8]| {
                let t = device.create_texture(&tex3d_desc("border test", dims, format, wgpu::TextureUsages::empty()));
                let layout = wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(dims[0] * texel), rows_per_image: Some(dims[1]) };
                if !data.is_empty() { queue.write_texture(t.as_image_copy(), data, layout, t.size()); }
                t.create_view(&Default::default())
            };
            let nb = NB as u32;
            let mut pages = vec![CLIP_UNFILLED; (nb * nb * 2 * nb) as usize];
            let (w, mut pool) = (9 * POOL_XY, vec![0u8; (2 * 81 * POOL_XY * POOL_XY * 9) as usize]);
            for s in 0..64i32 {
                let b = IVec3::new(s & 3, s >> 2 & 3, s >> 4);
                pages[page_index(b)] = s as u32;
                for v in 0..729 {
                    let l = IVec3::new(v % 9, v / 9 % 9, v / 81);
                    pool[2 * ((l.z as u32 * w + l.y as u32) * w + 9 * s as u32 + l.x as u32) as usize] = steps((8 * b + l).as_vec3()) as u8;
                }
            }
            let (pages, pool) = (texture([nb, nb, 2 * nb], wgpu::TextureFormat::R32Uint, 4, bytemuck::cast_slice(&pages)), texture([w, w, 9], wgpu::TextureFormat::Rg8Unorm, 2, &pool));
            let n = DENSE as u32;
            let dense = texture([n, n, n + 1], wgpu::TextureFormat::R16Float, 2, &[]);
            // (the shader names the corners' records, which it reads with the setting `sharp` only)
            let rec = device.create_texture(&wgpu::TextureDescriptor { dimension: wgpu::TextureDimension::D2, ..tex3d_desc("border test", [1; 3], REC_FORMAT, wgpu::TextureUsages::empty()) }).create_view(&Default::default());
            let samp = device.create_sampler(&wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, address_mode_u: wgpu::AddressMode::Repeat, address_mode_v: wgpu::AddressMode::Repeat, ..Default::default() });
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(src.as_str().into()) });
            let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &module, entry_point: Some("read_points"), compilation_options: Default::default(), cache: None });
            let (mut bad, mut all) = (0, 0);
            for h in [0.04f32, 0.08, 0.128, 0.32] {
                let mut u = SdfUniform::zeroed();
                u.clip_lv[0] = [h, 0.0, 0.0, 0.0];
                u.clip = [1.0, NB as f32, 0.0, CAP];
                u.clip_pool = [1.0 / w as f32, 1.0 / w as f32, 1.0 / 9.0, 1.0 / 9.0];
                u.clip_dense = [1.0 / n as f32, 1.0 / n as f32, 1.0 / (n + 1) as f32, n as f32];
                let pts: Vec<[f32; 4]> = (0..64 * 9 * 3).map(|i| {
                    let x = |k: f32| 1.0 + 30.0 * (i as f32 * k).fract();
                    let mut p = (Vec3::new(x(0.754_877_7), x(0.569_840_3), x(0.438_579_4)) + 0.5) * h;
                    let on = (8 * (1 + i / 3 % 3)) as f32 + 0.5;
                    p[i % 3] = match i / 9 % 3 { 0 => (on * h).next_down(), 1 => on * h, _ => (on * h).next_up() };
                    [p.x, p.y, p.z, 0.0]
                }).collect();
                let (pb, out) = (storage_init(&device, "points", &pts), storage_zeroed(&device, "read", 4 * pts.len() as u64));
                let res = |layout: u32, of: &[(u32, wgpu::BindingResource)]| device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(layout), entries: &of.iter().map(|(b, r)| wgpu::BindGroupEntry { binding: *b, resource: r.clone() }).collect::<Vec<_>>() });
                let u = uniform_init(&device, "sdf u", &u);
                let g0 = res(0, &[(5, wgpu::BindingResource::TextureView(&pool)), (6, wgpu::BindingResource::TextureView(&pages)), (7, wgpu::BindingResource::Sampler(&samp)), (12, wgpu::BindingResource::TextureView(&dense)), (14, wgpu::BindingResource::TextureView(&rec)), (15, u.as_entire_binding())]);
                let g1 = res(1, &[(0, pb.as_entire_binding()), (1, out.as_entire_binding())]);
                let back = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: out.size(), usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
                let mut enc = device.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&pipe);
                    pass.set_bind_group(0, &g0, &[]);
                    pass.set_bind_group(1, &g1, &[]);
                    pass.dispatch_workgroups(pts.len().div_ceil(64) as u32, 1, 1);
                }
                enc.copy_buffer_to_buffer(&out, 0, &back, 0, out.size());
                queue.submit([enc.finish()]);
                back.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
                device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                let got: Vec<f32> = bytemuck::pod_collect_to_vec(&back.slice(..).get_mapped_range().unwrap());
                let off = |p: &[f32; 4], d: f32| (d - (steps(Vec3::new(p[0], p[1], p[2]) / h - 0.5) - 128.0) / 127.0 * CAP).abs();
                bad += pts.iter().zip(&got).filter(|(p, d)| !(off(p, **d) < 0.1)).count();
                all += pts.len();
            }
            println!("BORDERS {:?} {compiler}: {bad} of {all} reads wrong", adapter.get_info().backend);
            wrong.push(bad);
        }
        assert!(wrong.iter().all(|w| *w == 0), "{wrong:?}");
    }

    /// The pool holds the cap's slots, or all a scene can need if that is less: the bricks of the levels that stay, and
    /// a whole window of each that moves.
    #[test]
    fn pool_holds_the_cap_or_the_need() {
        let layer = POOL_XY * POOL_XY;
        let window = (NB * NB * NB) as u32;
        let cfg = ClipCfg { h0: 0.1, levels: 3, movers_in_clip: true, sharp: false, cam0: Vec3::ZERO, world: (Vec3::splat(-80.0), Vec3::splat(80.0)), cap_mb: None, pool: None };
        let mut levels: Vec<Level> = (0..3).map(|li| Level::new(&cfg, li)).collect();
        assert!(levels[1].pinned.is_none() && levels[2].pinned.is_some());
        levels[2].want.insert(7, Want { b: IVec3::ZERO, list: vec![], light: false });
        assert_eq!(need(&levels), 2 * window + 1);
        assert_eq!(pool_slots(128.0, 2905, 2048), layer);
        assert_eq!(pool_slots(128.0, 0, 2048), layer);
        assert_eq!(pool_slots(128.0, layer + 1, 2048), 2 * layer);
        // the cap's slots all fit, in less than a layer more than it
        for mb in [64.0, 128.0, 384.0, 512.0] {
            let n = pool_slots(mb, 6 * window, 2048);
            assert!(n >= cap_slots(mb) && n < cap_slots(mb) + layer);
        }
        assert_eq!(pool_slots(1e6, u32::MAX, 2048), 2048 / 9 * layer);
    }

    /// 1/32 of the GPU's memory within the limits; the web's by the largest buffer; and what is tried if there is no room.
    #[test]
    fn default_cap_is_a_part_of_the_gpus_memory() {
        let gb = |n: u64| Some(n << 30);
        let caps = [None, gb(1), gb(4), gb(8), gb(12), gb(16), gb(24)].map(default_cap_mb);
        assert_eq!(caps, [128.0, 128.0, 128.0, 256.0, 384.0, 512.0, 512.0]);
        let web = |mb: u64| web_cap_mb(&wgpu::Limits { max_buffer_size: 4 << 30, max_storage_buffer_binding_size: mb << 20, ..Default::default() });
        assert_eq!([64, 128, 200, 256, 2048].map(web), [128.0, 128.0, 200.0, 256.0, 256.0]);
        assert_eq!([512.0, 256.0, 128.0, 64.0].map(fallback_mb), [Some(128.0), Some(128.0), Some(64.0), None]);
    }

    /// The coarsest level's bricks come first in the cache's order, and every other brick comes after the one a level up
    /// that holds it, wherever the eye: a place never has a finer brick and lacks a coarser one.
    #[test]
    fn a_brick_ranks_after_the_coarser_one_around_it() {
        let nl = 5;
        for k in 0..20000i32 {
            let r = |i: i32| ((k * 7 + i) as f32 * 0.754877).fract() * 2.0 - 1.0;
            let eye = 40.0 * Vec3::new(r(0), r(1), r(2));
            let (li, h) = ((k % 4) as usize, 0.04 * 2f32.powi(k % 4));
            let b = (20.0 * Vec3::new(r(6), r(2), r(4)) * (0.1 + (k % 11) as f32)).as_ivec3();
            let up = b.div_euclid(IVec3::splat(2));
            assert!(rank(eye, nl, li + 1, 2.0 * h, up) < rank(eye, nl, li, h, b), "eye {eye} level {li} brick {b}");
            assert!(rank(eye, nl, nl - 1, 0.64, 9 * b) < rank(eye, nl, li, h, b));
        }
    }

    /// The first fill read back from its bytes is the fill; what it is changes only with FILL, and with any input its name.
    #[test]
    fn fill_output() {
        use crate::fields::{build_field, FieldSrc, MeshBuilder};
        let mut m = MeshBuilder::default();
        m.cube(Vec3::ZERO, Vec3::new(2.6, 2.4, 2.5), 0);
        let src = FieldSrc { mesh: m.build("solid"), h: 0.1, single: false, seen: vec![], xf: (Mat3::IDENTITY, Vec3::ZERO) };
        let mut lib = FieldLib::default();
        let f = lib.add_built(vec![build_field(&src)])[0];
        for (a, t) in [(0.0, Vec3::ZERO), (0.6, Vec3::new(3.1, 0.7, 0.4)), (1.1, Vec3::new(-9.0, 1.0, 40.0))] {
            lib.add_instance(f, Mat3::from_rotation_y(a), t, false);
        }
        let world = lib.instances.iter().fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(a, b), i| (a.min(i.box_min), b.max(i.box_max)));
        let cfg = || ClipCfg { h0: 0.1, levels: 2, movers_in_clip: true, sharp: false, cam0: Vec3::new(1.0, 2.0, 3.0), world, cap_mb: Some(1.0), pool: None };
        let mut init = FieldsInit { lib: Arc::new(lib), clip: Some(cfg()), movers: vec![], bodies: vec![], meshes: vec![], faces: Default::default(), first: None };
        bevy::tasks::block_on(init.fill_first(&[true], None, &async || ()));
        let levels = init.first.unwrap().1;
        let bytes: Vec<u8> = levels.iter().flat_map(Level::bytes).collect();
        let from = |b: &[u8]| bevy::tasks::block_on(Level::all_from(&cfg(), b, &async || ()));
        let back = from(&bytes).unwrap();
        for (a, b) in levels.iter().zip(&back) {
            assert!(a.page == b.page && a.mpage == b.mpage && a.dense == b.dense && a.pend == b.pend);
            assert!(a.o == b.o && a.pinned == b.pinned && a.h == b.h && a.dirty_z == b.dirty_z && a.dense_dirty == b.dense_dirty);
            assert!(a.want.len() > 100 && a.want.len() == b.want.len());
            assert!(a.want.iter().all(|(e, w)| b.want.get(e).is_some_and(|v| v.b == w.b && v.list == w.list && v.light == w.light)));
        }
        assert!(from(&bytes[..bytes.len() - 4]).is_none() && from(&[&bytes[..], &[0; 4]].concat()).is_none() && from(&[]).is_none());
        assert!((0..=u16::MAX).all(|h| unordered(ordered(h)) == h));
        let got = blake3::hash(&bytes).to_hex()[..16].to_string();
        assert_eq!(got, "fd54ea673edbef89", "the first fill's bytes changed: change FILL and this hash to {got}");

        let g = blake3::hash(b"geometry");
        let base = cfg().fill_name(&g, &[true, false]).finish();
        assert_eq!(base, cfg().fill_name(&g, &[true, false]).finish());
        assert_ne!(base, cfg().fill_name(&blake3::hash(b"other"), &[true, false]).finish());
        assert_ne!(base, cfg().fill_name(&g, &[true, true]).finish());
        for other in [
            ClipCfg { h0: 0.11, ..cfg() },
            ClipCfg { levels: 3, ..cfg() },
            ClipCfg { cam0: Vec3::ZERO, ..cfg() },
            ClipCfg { world: (world.0, world.1 + 1.0), ..cfg() },
        ] {
            assert_ne!(base, other.fill_name(&g, &[true, false]).finish());
        }
    }

    /// Whatever order filled bricks come in, some twice, some after their place has left the window or come back to it: each
    /// place the window holds has its own brick or, until that comes, nothing (its page reads as unfilled, its samples 0,
    /// no want), and is on the list of those to fill; every slot of a brick that left is given up, once.
    #[test]
    fn late_bricks_find_their_place_or_none() {
        let cfg = ClipCfg { h0: 0.1, levels: 1, movers_in_clip: true, sharp: false, cam0: Vec3::ZERO, world: (Vec3::splat(-1e4), Vec3::splat(1e4)), cap_mb: None, pool: None };
        let mut lv = Level::new(&cfg, 0);
        let mut seed = 1u32;
        let mut rnd = move |n: i32| {
            seed = seed.wrapping_mul(0x915f77f5).wrapping_add(0x3c6ef35f);
            (seed >> 12) as i32 % n
        };
        // what brick b is: a band brick with b's number listed, or an empty one; its samples
        let id = |b: IVec3| b.x + 1000 * (b.y + 1000 * b.z);
        let band = |b: IVec3| id(b).rem_euclid(5) == 0;
        let sample = |b: IVec3| 1.0 + id(b).rem_euclid(97) as f32;
        let mut slots = std::collections::HashSet::new();
        let (mut next, mut late, mut there, mut gone) = (0, vec![], std::collections::HashSet::new(), 0);
        for step in 0..60 {
            // the window steps, jumps, comes back, or stays
            let to = match step % 6 {
                0 => IVec3::new(-32, -32, -32),
                5 => lv.o + 200,
                _ => lv.o + IVec3::new(rnd(9) - 4, rnd(5) - 2, rnd(9) - 4),
            };
            let was = lv.o;
            let mut freed = vec![];
            let new = lv.scroll(0, to);
            let took: u32 = new.iter().map(|b| b.mask.count_ones()).sum();
            let inside = |o: IVec3, b: IVec3| (b - o).cmpge(IVec3::ZERO).all() && (b - o).cmplt(IVec3::splat(NB)).all();
            assert_eq!(took, (NB * NB * NB) as u32 - (IVec3::splat(NB) - (to - was).abs()).max(IVec3::ZERO).element_product() as u32);
            let cleared: usize = new.iter().map(|b| lv.clear(b, &mut freed)).sum();
            let n = there.len();
            there.retain(|b: &IVec3| inside(to, *b));
            assert_eq!(cleared, n - there.len());
            for w in freed {
                assert!(slots.remove(&w), "slot {w} given up twice");
                gone += 1;
            }
            // some of the blocks still to fill go off to be filled, and some of those out come back, in any order
            for b in lv.blocks(0) {
                if rnd(8) == 0 {
                    late.push(b);
                }
            }
            for _ in 0..late.len() / 2 {
                let bl = if rnd(10) == 0 { late[rnd(late.len() as i32) as usize] } else { late.swap_remove(rnd(late.len() as i32) as usize) };
                for k in (0..64).filter(|k| bl.mask >> k & 1 == 1) {
                    let b = bl.b * BLOCK + IVec3::new(k % 4, k / 4 % 4, k / 16);
                    let brick = if band(b) { Brick::Band(vec![id(b)], false) } else { Brick::Empty(sample(b)) };
                    let put = lv.put(b, brick, [sample(b); 8]);
                    assert_eq!(put, (inside(lv.o, b) && there.insert(b)).then_some(band(b)));
                    if put == Some(true) && rnd(2) == 0 {
                        // (it gets a slot)
                        lv.set_word(0, page_index(b) as u32, next);
                        slots.insert(next);
                        next += 1;
                    }
                }
            }
            for e in 0..(NB * NB * NB) as usize {
                let b = lv.brick(e as u32);
                let ok = there.contains(&b);
                let (w, want) = (lv.page[e], lv.want.get(&(e as u32)));
                assert_eq!(lv.waits(e), !ok);
                assert_eq!(want.map(|w| (w.b, w.list[0])), (ok && band(b)).then_some((b, id(b))));
                assert_eq!(w == CLIP_UNFILLED || w & NO_SLOT == 0, !ok || band(b));
                let d = if ok { f16_bound(sample(b)) } else { 0 };
                assert!((0..8).all(|k| lv.dense[dense_index(2 * b + IVec3::new(k & 1, k >> 1 & 1, k >> 2))] == d));
            }
            let waiting: u32 = lv.blocks(0).iter().map(|b| b.mask.count_ones()).sum();
            assert_eq!(waiting as usize + there.len(), (NB * NB * NB) as usize);
        }
        assert!(gone > 1000 && next > 1000);
    }

    /// The boxes a frame uploads bring the texture (laid out as the store) to the samples as they stand, also where the
    /// window's rows wrap around, and hold whole blocks: those with a brick written.
    #[test]
    fn dense_uploads_hold_what_was_written() {
        let o = IVec3::new(-37, 5, 60);
        let mut lv = Level {
            h: 0.1,
            o,
            pinned: None,
            page: vec![],
            mpage: vec![],
            dirty_z: [0; 2],
            dense: vec![0; (DENSE * DENSE * DENSE) as usize],
            dense_dirty: [[u16::MAX; BLOCKS]; BLOCKS],
            want: Default::default(),
            pend: vec![],
        };
        let mut tex = vec![u16::MAX; lv.dense.len()];
        let upload = |lv: &mut Level, tex: &mut [u16]| {
            let mut n = 0;
            for (lo, hi) in lv.take_dense_dirty() {
                for z in lo.z..hi.z {
                    for y in lo.y..hi.y {
                        for x in lo.x..hi.x {
                            let k = dense_index(IVec3::new(x, y, z));
                            tex[k] = lv.dense[k];
                            n += 1;
                        }
                    }
                }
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
            let blocks: std::collections::HashSet<[i32; 3]> = bricks.iter().map(|&p| ((o + p).rem_euclid(IVec3::splat(NB)) / BLOCK).to_array()).collect();
            assert_eq!(upload(&mut lv, &mut tex), blocks.len() as i32 * (2 * BLOCK).pow(3));
            assert!(tex == lv.dense);
            for e in [0, 63, 64 * 64 * 64 - 1, 77777] {
                assert!(lv.holds(lv.brick(e)) && page_index(lv.brick(e)) == e as usize);
            }
        }
        assert_eq!(upload(&mut lv, &mut tex), 0);
    }

    /// Texture t's texels, rows and layers packed.
    fn read_back(device: &wgpu::Device, queue: &wgpu::Queue, t: &wgpu::Texture) -> Vec<u8> {
        let (size, texel) = (t.size(), t.format().block_copy_size(None).unwrap());
        let row = (texel * size.width).next_multiple_of(256);
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (row * size.height * size.depth_or_array_layers) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&Default::default());
        let layout = wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(size.height) };
        enc.copy_texture_to_buffer(t.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &buf, layout }, size);
        queue.submit([enc.finish()]);
        buf.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let bytes = buf.slice(..).get_mapped_range().unwrap();
        bytes.chunks(row as usize).flat_map(|r| &r[..(texel * size.width) as usize]).copied().collect()
    }

    /// What the GPU holds that it shouldn't: page words, dense samples, and resident bricks with a voxel more than a
    /// voxel's length off the least of the listed instances' distances as a brick keeps them (clip_static.rs `clear`;
    /// the fields' own reads differ by less; where a read jumps from one level of a field to another, the two sides may
    /// fall differently, so either will do), with one beyond the band that says more than the way to the triangles
    /// `tris` (tried at a voxel per brick), or that differ from a neighbour on the voxels both hold. Also how many
    /// voxels were tried against the triangles, and the most that one, and a trilinear read beside it, exceeds the way.
    fn gpu_faults(device: &wgpu::Device, queue: &wgpu::Queue, g: &FieldGpu, tris: &crate::snapper::MeshSurface) -> ([usize; 5], String) {
        let (clip, lib) = (g.clip.as_ref().unwrap(), g.lib.as_ref().unwrap());
        let differ = |a: &[u8], b: &[u8], n: usize| a.par_chunks(n).zip(b.par_chunks(n)).filter(|(a, b)| a != b).count();
        let pages: Vec<u32> = clip.levels.iter().flat_map(|l| l.page.clone()).collect();
        let dense: Vec<u16> = clip.levels.iter().flat_map(|l| l.dense.iter().chain(&l.dense[..(DENSE * DENSE) as usize])).copied().collect();
        let (pages_up, dense_up) = (read_back(device, queue, &clip.page_tex), read_back(device, queue, &clip.dense_tex));
        let size = clip.pool.0.size();
        let texels = read_back(device, queue, &clip.pool.0);
        let byte = |s: u32, l: IVec3| {
            let t = (9 * IVec3::new((s % POOL_XY) as i32, (s / POOL_XY % POOL_XY) as i32, (s / (POOL_XY * POOL_XY)) as i32) + l).as_uvec3();
            texels[2 * ((t.z * size.height + t.y) * size.width + t.x) as usize]
        };
        // in voxels
        let held = |s: u32, l: IVec3| (byte(s, l) as f32 - 128.0) / 127.0 * CAP;
        // per resident brick: a voxel off, its voxel past the triangles, a neighbour's that differs; its voxel tried, and
        // how far that and a read are past them
        let sum = (0..clip.cap)
            .into_par_iter()
            .filter(|&s| clip.owner[s as usize] != NO_OWNER)
            .map(|s| {
                let (li, b) = ((clip.owner[s as usize] >> 28) as usize, clip.slot_b[s as usize]);
                let lv = &clip.levels[li];
                let list = &lv.want[&(page_index(b) as u32)].list;
                let mut rd = crate::fields::Reader::new(lib);
                let mut least = |p: Vec3| {
                    list.iter().fold(CAP * lv.h, |a, &i| {
                        let (v, low) = rd.inst_read(i as usize, p, li, 0.0);
                        a.min(crate::clip_static::clear(v, low, lv.h))
                    }) / lv.h
                };
                let place = |l: Vec3| ((8 * b).as_vec3() + l + 0.5) * lv.h;
                let off = (0..729).any(|v| {
                    let l = IVec3::new(v % 9, v / 9 % 9, v / 81);
                    let (p, d) = (place(l.as_vec3()), held(s, l));
                    // (beside a jump: the reads a hundredth of a voxel about p)
                    (d - least(p).max(-CAP)).abs() > 1.0 && !(0..27).any(|k| (least(p + 0.01 * lv.h * (IVec3::new(k % 3, k / 3 % 3, k / 9) - 1).as_vec3()) - d).abs() <= 0.1)
                });
                let seam = IVec3::AXES.iter().any(|&a| {
                    let w = lv.page[page_index(b + a)];
                    w & NO_SLOT == 0 && lv.holds(b + a) && (0..81).any(|v| {
                        let (i, j) = (v % 9, v / 9);
                        let l = if a.x == 1 { IVec3::new(0, i, j) } else if a.y == 1 { IVec3::new(i, 0, j) } else { IVec3::new(i, j, 0) };
                        byte(s, l + 8 * a) != byte(w & !LIGHT, l)
                    })
                });
                // past the triangles, in voxels: the voxel, and the read halfway to the next along each axis
                let past = |d: f32, l: Vec3| if d > BAND { d - (tris.nearest(place(l), f32::INFINITY, |_, n| Some(n)).unwrap().0 - place(l)).length() / lv.h } else { f32::NEG_INFINITY };
                let l = IVec3::new(s as i32 % 8, s as i32 / 8 % 8, s as i32 / 64 % 8);
                let over = past(held(s, l), l.as_vec3());
                let mean = (0..8).map(|k| held(s, l + IVec3::new(k & 1, k >> 1 & 1, k >> 2))).sum::<f32>() / 8.0;
                ([off as usize, (over > 1e-3) as usize, seam as usize], (held(s, l) > BAND) as usize, over, past(mean, l.as_vec3() + 0.5))
            })
            .reduce(|| ([0; 3], 0, f32::NEG_INFINITY, f32::NEG_INFINITY), |a, b| (std::array::from_fn(|k| a.0[k] + b.0[k]), a.1 + b.1, a.2.max(b.2), a.3.max(b.3)));
        let [off, over, seam] = sum.0;
        ([differ(&pages_up, bytemuck::cast_slice(&pages), 4), differ(&dense_up, bytemuck::cast_slice(&dense), 2), off, over, seam], format!("{} voxels tried, past the way by {:.3} at most, a read between by {:.3}", sum.1, sum.2, sum.3))
    }

    /// The GPU holds what the CPU says (`gpu_faults`) after a first fill larger than the pool, and once the windows have
    /// followed the eye away from it with a frame's budget, on every backend and shader compiler there is. Needs a GPU:
    /// run with --ignored; env CLIP_SCENE: the scene.
    #[test]
    #[ignore]
    fn the_gpu_holds_the_clipmap() {
        crate::shaders::tests::init_once();
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let key = std::env::var("CLIP_SCENE").ok().filter(|k| !k.is_empty()).unwrap_or("bevy-city".into());
        let mut wrong = vec![];
        for (backend, compiler) in [(wgpu::Backends::VULKAN, "fxc"), (wgpu::Backends::METAL, "fxc"), (wgpu::Backends::DX12, "fxc"), (wgpu::Backends::DX12, "dxc")] {
            unsafe { std::env::set_var("WGPU_DX12_COMPILER", compiler) };
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor { backends: backend, backend_options: wgpu::BackendOptions::from_env_or_default(), ..wgpu::InstanceDescriptor::new_without_display_handle() });
            let options = wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() };
            let Ok(adapter) = bevy::tasks::block_on(instance.request_adapter(&options)) else { continue };
            let most = adapter.limits();
            let limits = wgpu::Limits { max_buffer_size: most.max_buffer_size, max_storage_buffer_binding_size: most.max_storage_buffer_binding_size, ..Default::default() };
            let (device, queue) = bevy::tasks::block_on(adapter.request_device(&wgpu::DeviceDescriptor { required_limits: limits, ..Default::default() })).unwrap();
            let mut scene = crate::scenes::find(&key).unwrap();
            let on_ground = scene.camera.target;
            let crate::sdf::SdfPlan::Fields(plan) = crate::job::now(crate::sdf::plan_sdf(&mut scene, root, &Default::default(), &async || ())) else { panic!("{key} is no mesh scene") };
            let assets = root.join("assets");
            crate::field_asset::bake_missing(&plan.srcs, &assets);
            let builds = crate::field_asset::read(&plan.srcs, &assets).unwrap();
            let sdf = plan.finish(builds);
            let (mut init, tris) = (sdf.fields.unwrap(), sdf.sdf.mesh.unwrap());
            init.clip.as_mut().unwrap().cam0 = on_ground;
            bevy::tasks::block_on(init.fill_first(&[false; 300], None, &async || ()));
            shader_registry::forget();
            let linear = wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() };
            let mut g = FieldGpu::new(&device, &queue, Some(init), &device.create_sampler(&linear));
            let mut timer = GpuTimer::new(&device, &queue, &Default::default());
            let mut frame = |g: &mut FieldGpu| {
                let mut enc = device.create_command_encoder(&Default::default());
                g.encode(&mut enc, &mut timer);
                queue.submit([enc.finish()]);
                device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            };
            frame(&mut g);
            let first = gpu_faults(&device, &queue, &g, &tris);
            let still = SceneTime { time_ms: 0.0, light_on: true, poses: vec![], joints: vec![] };
            let eye = on_ground + Vec3::new(24.0, 43.0, 34.0);
            let mut quiet = 0;
            while quiet < 3 * SEARCH_PARTS {
                g.prepare(&device, &queue, &still, ClipView { eye, planes: None }, Some(1000.0));
                let clip = g.clip.as_ref().unwrap();
                quiet = if clip.jobs.is_empty() && clip.n_pend == 0 { quiet + 1 } else { 0 };
                frame(&mut g);
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            let moved = gpu_faults(&device, &queue, &g, &tris);
            println!("{key}, {:?} {compiler}: page words, dense samples, bricks wrong, past the triangles, unlike a neighbour: {first:?} after the first fill, {moved:?} after a move ({})", adapter.get_info().backend, g.last);
            wrong.push((first.0, moved.0));
        }
        assert!(wrong.iter().all(|w| *w == ([0; 5], [0; 5])), "{wrong:?}");
    }

    /// The corners' records the GPU makes are those the CPU makes from the same triangles (sharp.rs `record`), and how many
    /// blocks beside a surface have one, by level. Needs a GPU: run with --ignored; env CLIP_SCENE: the scenes.
    #[test]
    #[ignore]
    fn the_gpu_holds_the_corners() {
        use crate::sharp::{record, Tri, REACH};
        crate::shaders::tests::init_once();
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        for key in std::env::var("CLIP_SCENE").ok().filter(|k| !k.is_empty()).unwrap_or("zoo".into()).split(',') {
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor { backends: wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY), backend_options: wgpu::BackendOptions::from_env_or_default(), ..wgpu::InstanceDescriptor::new_without_display_handle() });
            let options = wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() };
            let adapter = bevy::tasks::block_on(instance.request_adapter(&options)).unwrap();
            let most = adapter.limits();
            let limits = wgpu::Limits { max_buffer_size: most.max_buffer_size, max_storage_buffer_binding_size: most.max_storage_buffer_binding_size, ..Default::default() };
            let (device, queue) = bevy::tasks::block_on(adapter.request_device(&wgpu::DeviceDescriptor { required_limits: limits, ..Default::default() })).unwrap();
            let mut scene = crate::scenes::find(key).unwrap();
            let eye = scene.camera.target;
            let crate::sdf::SdfPlan::Fields(plan) = crate::job::now(crate::sdf::plan_sdf(&mut scene, root, &crate::sdf::SdfOpts { sharp: true, ..Default::default() }, &async || ())) else { panic!("{key} is no mesh scene") };
            let assets = root.join("assets");
            crate::field_asset::bake_missing(&plan.srcs, &assets);
            let builds = crate::field_asset::read(&plan.srcs, &assets).unwrap();
            let mut init = plan.finish(builds).fields.unwrap();
            let tris: Vec<Vec<[Vec3; 3]>> = init.meshes.iter().map(|m| m.as_ref().map_or(vec![], |m| m.indices.iter().map(|t| t.map(|i| m.positions[i as usize])).filter(|[a, b, c]| (*b - *a).cross(*c - *a).length_squared() > 1e-16).collect())).collect();
            init.clip.as_mut().unwrap().cam0 = eye;
            bevy::tasks::block_on(init.fill_first(&[false; 300], None, &async || ()));
            shader_registry::forget();
            let linear = wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() };
            let mut g = FieldGpu::new(&device, &queue, Some(init), &device.create_sampler(&linear));
            let mut timer = GpuTimer::new(&device, &queue, &Default::default());
            let mut enc = device.create_command_encoder(&Default::default());
            g.encode(&mut enc, &mut timer);
            queue.submit([enc.finish()]);
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            let (clip, lib) = (g.clip.as_ref().unwrap(), g.lib.as_ref().unwrap());
            let (size, texels) = (clip.pool.0.size(), read_back(&device, &queue, &clip.pool.0));
            let recs: Vec<u32> = bytemuck::cast_slice(&read_back(&device, &queue, &clip.recs)).to_vec();
            let word = |s: u32, t: u32, c: u32| recs[4 * ((s / REC_ROW * REC_ROW + s % REC_ROW) * REC_TEXELS + t) as usize + c as usize];
            let n_res = (0..clip.cap).filter(|&s| clip.owner[s as usize] != NO_OWNER).count();
            // per level: blocks beside a surface, those with a record on the GPU, on the CPU, those that differ; the CPU's reasons for none
            type Sum = (Vec<[usize; 4]>, std::collections::BTreeMap<String, usize>, Vec<String>);
            let none = || -> Sum { (vec![[0; 4]; clip.levels.len()], Default::default(), vec![]) };
            let sum = (0..clip.cap)
                .into_par_iter()
                .filter(|&s| clip.owner[s as usize] != NO_OWNER && s as usize % (n_res / 6000 + 1) == 0)
                .map(|s| {
                    let mut out = none();
                    let (li, b) = ((clip.owner[s as usize] >> 28) as usize, clip.slot_b[s as usize]);
                    let lv = &clip.levels[li];
                    let h = lv.h;
                    let list = &lv.want[&(page_index(b) as u32)].list;
                    let (blo, bhi) = brick_box(b, h);
                    let c = brick_centre(b, h);
                    let near: Vec<Tri> = list
                        .iter()
                        .enumerate()
                        .flat_map(|(k, &i)| {
                            let inst = &lib.instances[i as usize];
                            tris[inst.field].iter().map(move |t| (t, inst, k)).filter_map(|([p, q, r], inst, k)| {
                                let w = |p: Vec3| inst.r * p + inst.t;
                                let (a, b, c) = (w(*p), w(*q), w(*r));
                                let n = (inst.r * (*q - *p).cross(*r - *p)).normalize();
                                (a.min(b).min(c).cmple(bhi + REACH * h).all() && a.max(b).max(c).cmpge(blo - REACH * h).all()).then_some(Tri { p: [a, b, c], n, inst: k as u32 })
                            }).collect::<Vec<_>>()
                        })
                        .collect();
                    let insts: Vec<u32> = (0..list.len() as u32).collect();
                    let voxel = |l: IVec3| {
                        let t = (9 * IVec3::new((s % POOL_XY) as i32, (s / POOL_XY % POOL_XY) as i32, (s / (POOL_XY * POOL_XY)) as i32) + l).as_uvec3();
                        (((b * 8 + l).as_vec3() + 0.5) * h, (texels[2 * ((t.z * size.height + t.y) * size.width + t.x) as usize] as f32 - 128.0) / 127.0 * CAP * h)
                    };
                    for k in 0..64 {
                        let bl = IVec3::new(k & 3, k >> 2 & 3, k >> 4);
                        let vox: Vec<(Vec3, f32)> = (0..27).map(|v| voxel(2 * bl + IVec3::new(v % 3, v / 3 % 3, v / 9))).collect();
                        if !vox.iter().any(|v| v.1.abs() < 1.5 * h) {
                            continue;
                        }
                        let (lo, hi) = (vox[0].0, vox[26].0);
                        let mid = vox[13].0;
                        let cpu = record(&near, &insts, lo, hi, h, |k| lib.inst_value(list[k as usize] as usize, mid) < 0.0, &vox);
                        let w = word(s, k as u32 / 4, k as u32 % 4);
                        let gpu = (w == 1 || w > 8).then_some(w);
                        if gpu.is_none() {
                            *out.1.entry(format!("level {li} GPU {w}")).or_default() += 1;
                        }
                        let sm = &mut out.0[li];
                        sm[0] += 1;
                        sm[1] += gpu.is_some() as usize;
                        sm[2] += cpu.is_ok() as usize;
                        if let Err(e) = &cpu {
                            *out.1.entry(format!("level {li} {e:?}")).or_default() += 1;
                        }
                        // the two at points of the block, near the surface
                        let mut off = gpu.is_some() != cpu.is_ok();
                        let mut worst = 0f32;
                        if let (Some(w), Ok(r)) = (gpu, &cpu) {
                            let planes: Vec<(Vec3, f32)> = (0..4)
                                .map(|i| {
                                    let k = w >> (4 * i) & 15;
                                    let (n, o) = (word(s, 16 + k / 2, k % 2 * 2), word(s, 16 + k / 2, k % 2 * 2 + 1));
                                    let f = |v: u32| (v as u16 as i16 as f32 / 32767.0).max(-1.0);
                                    let (x, y) = (f(n), f(n >> 16));
                                    let z = 1.0 - x.abs() - y.abs();
                                    let g = |a: f32, b: f32| if z < 0.0 { (1.0 - b.abs()) * if a >= 0.0 { 1.0 } else { -1.0 } } else { a };
                                    let n = Vec3::new(g(x, y), g(y, x), z).normalize();
                                    (n, f32::from_bits(o) + n.dot(c))
                                })
                                .collect();
                            let gr = crate::sharp::Record { planes: std::array::from_fn(|i| planes[i]), solid: (w >> 16) as u16 };
                            for q in 0..64 {
                                let p = lo + (IVec3::new(q & 3, q >> 2 & 3, q >> 4).as_vec3() * 0.6 + 0.07) * h;
                                let (x, y) = (gr.eval(p).clamp(-h, h), r.eval(p).clamp(-h, h));
                                worst = worst.max((x - y).abs() / h);
                            }
                            off = worst > 0.05;
                        }
                        if off {
                            sm[3] += 1;
                            if out.2.len() < 2 {
                                out.2.push(format!("level {li} block {lo:?}: GPU {:?}, CPU {cpu:?}, {} triangles, off by {worst:.2}", format!("{w:08x}"), near.len()));
                            }
                        }
                    }
                    out
                })
                .reduce(none, |mut a, b| {
                    a.0.iter_mut().zip(b.0).for_each(|(a, b)| (0..4).for_each(|i| a[i] += b[i]));
                    b.1.into_iter().for_each(|(k, n)| *a.1.entry(k).or_default() += n);
                    a.2.extend(b.2);
                    a
                });
            println!("{key}: per level, blocks beside a surface, with a record on the GPU, on the CPU, unlike: {:?}; none for {:?}; {} words of triangles", sum.0, sum.1, clip.faces.as_ref().unwrap().size() / 16);
            sum.2.iter().step_by(sum.2.len() / 30 + 1).for_each(|l| println!("  {l}"));
        }
    }
}
