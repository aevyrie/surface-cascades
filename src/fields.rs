//! Per-mesh signed distance fields and their instances.
//!
//! A field is one triangle set's distance in its own frame, at samples min + (i + ½)·h over its box (the mesh's
//! bounds plus a margin of two voxels, and for a mover REACH more), signed by the bake's flood fill (bake.rs
//! bake_sparse) with its sealing: empty space that reaches no probe volume, in the instance's placement, is solid.
//! The voxel h follows the detail the probes resolve (sdf.rs), whatever the mesh's size: memory follows the surface,
//! not the volume.
//!
//! Sparse, as levels of narrow bands (Lumen's mesh distance field mips). Level k has voxel h·2^k over the same box,
//! in bricks of 8³ cells: a brick is stored where a surface comes within the band (BAND voxels of the level) of one
//! of its samples, else it is empty, outside or inside. A stored brick is a slot of its 9³ samples (its own and the
//! next brick's first layer, so a trilinear read stays in one slot), RG8Unorm: the signed distance over ±the level's
//! range, and the material as an index into the field's palette (at most 256 ids). Level 0's signs are the bake's;
//! a coarser level's are level 0's at its samples and brick centres. The coarsest level, the first whose bricks
//! number at most TOP per axis, stores every brick, over ±the largest distance. A read starts at a level k0 (the
//! clipmap's level: fields read at their own voxel times 2^k0) and takes the first level from there that stores the
//! point and reads below its own band's edge: the distance, at least the band of every level passed, with the sign of
//! the first level read. Every level's read is trilinear between exact samples (within half a voxel diagonal of the
//! distance), so a read is within about one voxel of the level whose band reaches the distance, at every distance,
//! and memory follows the surface at every level. Outside its samples' box a field reads max(o, |d(l)| − o) at the
//! box point l nearest the query (o = |q − l|), and a positive read is at least the distance to the mesh's bounds:
//! lower bounds, continuous.
//!
//! Pages: each level's bricks in pages of PB³. A page is empty outside or inside as a whole, or holds its bricks'
//! codes (2 bits each: empty outside, inside, stored, or empty outside beside a back shell) and its stored bricks'
//! ids among the field's distinct bricks: bricks that hold the same samples (a plane's along it, an edge's along the edge) are stored once, in chunks of
//! CHUNK compressed on their own (zstd), so a chunk decodes alone. The library keeps the chunks compressed; the CPU
//! decodes the pages and chunks it reads into caches of bounded size (`FieldLib::page`, `chunk`), and the GPU holds
//! those this frame's composite needs in a pool of fixed size (field_pool.rs).
//!
//! An instance is a field placed by a rigid transform (its scale is baked into the field); its world box bounds
//! where the field is read. Rays never march the fields: the clipmap (clipmap.rs) composites their union.
//! GPU (`gpu_data`; read by fields.wgsl field_d / field_mat): the brick pool (field_pool.rs), and one storage buffer
//! of vec4: per instance 4 (local-from-world rows, (field, 1 if dynamic)), per field FH (see `gpu_data`), per level
//! one, the page directories, the palettes, the resident pages' blocks.
//! Baking (`build_field`) runs on the CPU and is separate from the upload (`gpu_data`, then
//! clipmap.rs `FieldGpu::new`), so fields baked ahead of time (field_asset.rs) load into the same library.

use bevy::math::{Mat3, Mat4, UVec3, Vec3};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use crate::job::Pace;
use crate::bake::{bake_sparse, hash128, BakeOpts, FxMap, EMPTY_IN, EMPTY_NEAR, EMPTY_OUT};

/// A mover's field is read within REACH of its bounding sphere (fields.wgsl sdf_mesh_movers; farther, the distance
/// to that sphere): its box extends REACH past the mesh, so every read is inside the field.
pub const REACH: f32 = 0.25;
/// The narrow band: bricks are stored where a surface comes within BAND voxels (of their level) of a sample.
const BAND: f32 = 4.0;
/// The coarsest level: the first with at most TOP bricks along every axis.
const TOP: usize = 2;
/// Cells per brick along an axis, samples per slot along an axis, and per slot.
const B: usize = 8;
const S: usize = B + 1;
pub const S3: usize = S * S * S;
/// Bricks per page along an axis, and per page.
pub const PB: usize = 8;
pub const PB3: usize = PB * PB * PB;
/// Bytes of decoded pages and chunks the CPU keeps (`FieldLib::page`, `chunk`).
const CPU_CACHE: usize = 256 << 20;
/// Distinct bricks per compressed chunk.
pub const CHUNK: usize = 64;
/// vec4s per field in the GPU data (fields.wgsl FH).
const FH: usize = 4;
/// Half a voxel's diagonal, in voxels: a point of a brick is at most this far from one of its samples, and a trilinear
/// read of a distance's samples exceeds the distance by at most this.
const HALF_DIAG: f32 = 0.8660254;
/// A voxel's diagonal, in voxels: the samples of one trilinear read are within it of each other, so when one of them
/// is clamped to the band (the distance at least the band there), all are at least the band less this.
const DIAG: f32 = 1.7320508;
/// The back shell's depth, in level-0 voxels (every level holds level 0's shell): every surface stands in the field as at least a slab this deep
/// behind its faces, so a single-sided sheet or an open shell, thinner than a voxel or of no thickness at all, blocks
/// rays as it does in the scene. A voxel's diagonal and a little more: every cell a flat face cuts has all its back
/// samples within it, so a trilinear read there has the face's own plane as its zero (`shell`).
pub const SHELL: f32 = 1.75;
/// A sample's value with the back shell of depth e (bake.rs BEHIND): b the distance of the face it lies behind, o that
/// of the face opposite its nearest (INFINITY: none). Where the bake left it outside (d >= 0) behind its nearest face
/// (a sheet's back) it takes the slab from that face to e behind it: -b in its nearer half, b - e beyond its middle.
/// Otherwise, with a face opposite, it lies in front of a solid or inside it, between faces |d| + o apart in all: a
/// solid thinner than the slab is widened about its middle to the slab's depth, (d + o - e) / 2 where that is the
/// lesser, so each of its faces moves out by half the difference and its middle reads -e / 2. Solids thicker than the
/// slab keep their shape, and a sheet's front, which light and the camera reach, stays where it is.
fn shell(d: f32, b: f32, o: f32, e: f32) -> f32 {
    if d >= 0.0 && b < f32::INFINITY {
        d.min(if b < 0.5 * e { -b } else { b - e })
    } else if o < f32::INFINITY {
        d.min(0.5 * (d + o - e))
    } else {
        d
    }
}

/// Triangles of one part in its local frame.
pub struct MeshSrc {
    pub name: String,
    pub positions: Vec<Vec3>,
    pub indices: Vec<[u32; 3]>,
    pub tri_mat: Vec<u16>,
    /// shading normals and base-colour UVs per vertex (the raster G-buffer and the reference; empty: none)
    pub normals: Vec<Vec3>,
    pub uvs: Vec<[f32; 2]>,
}

#[derive(Clone)]
pub struct Field {
    pub name: String,
    /// box corner (local frame): sample i's centre is min + (i + ½)·h
    pub min: Vec3,
    pub h: f32,
    /// samples per axis, 8·nb + 1
    pub dims: [usize; 3],
    /// the bounds of what the field holds: the mesh's, grown by the back shells' depth (`SHELL`) where it has any,
    /// within the samples' box
    pub lo: Vec3,
    pub hi: Vec3,
    /// bounding sphere of the triangles (local frame): centre, radius
    pub ctr: Vec3,
    pub rad: f32,
    /// level k: voxel h·2^k, `level_nb(nb, k)` bricks
    pub levels: Vec<Level>,
    /// first entry of its palette in the library (in a FieldBuild: 0)
    pub pal: usize,
}

/// One level of a field.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Level {
    /// its first page in the library (in a FieldBuild: in the build's); pages x fastest
    pub page: usize,
    /// stored distances span ±range
    pub range: f32,
    /// every point of an empty brick is at least this far from a surface
    pub floor: f32,
}

impl Field {
    fn nb(&self) -> [usize; 3] {
        self.dims.map(|d| (d - 1) / B)
    }
}

/// What a field is baked from.
pub struct FieldSrc {
    pub mesh: MeshSrc,
    /// voxel size
    pub h: f32,
    /// a mover: its box reaches REACH past the mesh
    pub single: bool,
    /// the scene's probe volumes (world boxes) and the instance's world-from-local rotation and translation: the
    /// field's empty space that reaches none of them is solid, as nothing looks into it (empty: none sealed)
    pub seen: Vec<(Vec3, Vec3)>,
    pub xf: (Mat3, Vec3),
}

/// A field baked on its own (in parallel with others, or ahead of time: field_asset.rs), appended to the library
/// afterwards (`FieldLib::add_built`).
#[derive(Clone)]
pub struct FieldBuild {
    pub f: Field,
    /// the levels' pages, in level order
    pub pages: Vec<Page>,
    /// the codes of the pages that are not wholly empty
    pub codes: Vec<Codes>,
    /// the stored bricks' ids among the distinct bricks, page by page (`Page::at`)
    pub ids: Vec<u32>,
    /// distinct bricks
    pub n_bricks: u32,
    /// the distinct bricks' slots (9³ texels each, x fastest), CHUNK bricks to a zstd frame: per chunk (offset, length)
    /// in `frames`
    pub chunks: Vec<(usize, u32)>,
    pub frames: Vec<u8>,
    /// material ids by texel index
    pub palette: Vec<u16>,
}

/// A page's bricks (x fastest): 2 bits each, 0 empty outside, 1 empty inside, 2 stored, 3 empty outside beside a back
/// shell (EMPTY_NEAR; bricks past the level's: 0).
pub type Codes = [u8; PB3 / 4];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Page {
    /// EMPTY_OUT / EMPTY_IN: every brick of it so; else its codes' index
    pub kind: u32,
    /// stored bricks (in brick order: their ids are ids[at .. at + n])
    pub n: u32,
    pub at: usize,
}

/// A decoded page: per brick (x fastest) its distinct brick in the library, or EMPTY_OUT / EMPTY_IN / EMPTY_NEAR.
pub struct PageData {
    pub table: [u32; PB3],
}

/// Decoded items (pages, chunks) on the CPU: at most `most` bytes each, the least recently read dropped first.
struct Cache<T> {
    data: Vec<RwLock<Option<(Arc<T>, usize)>>>,
    /// per item, the clock when last read
    used: Vec<AtomicU32>,
    clock: AtomicU32,
    bytes: AtomicUsize,
    /// bytes held at most
    most: usize,
    trim: Mutex<()>,
}

impl<T> Default for Cache<T> {
    fn default() -> Self {
        Self { data: vec![], used: vec![], clock: AtomicU32::new(0), bytes: AtomicUsize::new(0), most: CPU_CACHE, trim: Mutex::new(()) }
    }
}

impl<T> Cache<T> {
    fn resize(&mut self, n: usize) {
        self.data.resize_with(n, Default::default);
        self.used.resize_with(n, Default::default);
    }

    /// Item i, decoded by `make` (the item and its bytes) if it is not held.
    fn get(&self, i: usize, make: impl FnOnce() -> (T, usize)) -> Arc<T> {
        self.used[i].store(self.clock.load(Relaxed), Relaxed);
        if let Some((d, _)) = self.data[i].read().unwrap().as_ref() {
            return d.clone();
        }
        let (d, b) = make();
        let d = Arc::new(d);
        {
            let mut w = self.data[i].write().unwrap();
            if let Some((e, _)) = w.as_ref() {
                return e.clone();
            }
            *w = Some((d.clone(), b));
        }
        if self.bytes.fetch_add(b, Relaxed) + b > self.most {
            self.trim();
        }
        d
    }

    /// Drop the least recently read items until three quarters of `most` are held.
    fn trim(&self) {
        let Ok(_one) = self.trim.try_lock() else { return };
        self.clock.fetch_add(1, Relaxed);
        let mut held: Vec<(u32, usize)> = (0..self.data.len()).filter(|&i| self.data[i].read().unwrap().is_some()).map(|i| (self.used[i].load(Relaxed), i)).collect();
        held.sort_unstable();
        for (_, i) in held {
            if self.bytes.load(Relaxed) <= self.most / 4 * 3 {
                break;
            }
            if let Some((_, b)) = self.data[i].write().unwrap().take() {
                self.bytes.fetch_sub(b, Relaxed);
            }
        }
    }
}

/// Pages per axis of a level of `nbk` bricks.
pub fn level_np(nbk: [usize; 3]) -> [usize; 3] {
    nbk.map(|b| b.div_ceil(PB))
}

/// Slots, compressed (natively; only the bake compresses).
#[cfg(not(target_arch = "wasm32"))]
fn compress(slots: &[[u8; 2]]) -> Vec<u8> {
    zstd::bulk::compress(bytemuck::cast_slice(slots), ZSTD_LEVEL).expect("zstd")
}
#[cfg(target_arch = "wasm32")]
fn compress(_: &[[u8; 2]]) -> Vec<u8> {
    unreachable!("fields are baked natively")
}
/// Zstandard level of the chunks: high, as they are written once and read often (decoding is as fast at any level).
#[cfg(not(target_arch = "wasm32"))]
const ZSTD_LEVEL: i32 = 19;

/// n slots from a chunk's frame.
pub fn decompress(frame: &[u8], n: usize) -> Vec<[u8; 2]> {
    let mut slots = vec![[0u8; 2]; n * S3];
    #[cfg(not(target_arch = "wasm32"))]
    {
        let got = zstd::bulk::decompress_to_buffer(frame, bytemuck::cast_slice_mut(&mut slots)).expect("a field chunk's frame");
        assert_eq!(got, 2 * n * S3, "a field chunk's frame");
    }
    #[cfg(target_arch = "wasm32")]
    {
        use std::io::Read;
        let mut dec = ruzstd::decoding::StreamingDecoder::new(frame).expect("a field chunk's frame");
        dec.read_exact(bytemuck::cast_slice_mut(&mut slots)).expect("a field chunk's frame");
    }
    slots
}

#[derive(Clone)]
pub struct Instance {
    pub field: usize,
    /// world-from-local rotation (orthonormal; reflections ok) and translation
    pub r: Mat3,
    pub t: Vec3,
    /// local-from-world rows (3 × [x, y, z, w])
    pub inv: [[f32; 4]; 3],
    pub box_min: Vec3,
    pub box_max: Vec3,
    pub dynamic: bool,
}

#[derive(Default)]
pub struct FieldLib {
    pub fields: Vec<Field>,
    pub instances: Vec<Instance>,
    /// every field's levels' pages, their codes and ids, the distinct bricks' chunks (FieldBuild; a field's first brick
    /// is a multiple of CHUNK, so brick b is in chunk b / CHUNK)
    pub pages: Vec<Page>,
    codes: Vec<Codes>,
    ids: Vec<u32>,
    pub n_bricks: usize,
    /// per chunk: its frame's offset and length, its bricks
    chunks: Vec<(usize, u32, u32)>,
    frames: Vec<u8>,
    palette: Vec<u16>,
    page_cache: Cache<PageData>,
    chunk_cache: Cache<Vec<[u8; 2]>>,
}

/// Where a read finds the decoded pages and chunks: the library's caches (`FieldLib`), or a `Reader` over them.
trait Decoded {
    /// brick i of page pi (PageData::table)
    fn entry(&mut self, pi: usize, i: usize) -> u32;
    /// distinct brick id's distance channel at t (`slot_read`)
    fn texel(&mut self, id: usize, t: Vec3) -> f32;
}

impl Decoded for &FieldLib {
    fn entry(&mut self, pi: usize, i: usize) -> u32 {
        self.page(pi).table[i]
    }
    fn texel(&mut self, id: usize, t: Vec3) -> f32 {
        slot_read(&self.chunk(id / CHUNK), id % CHUNK, t)
    }
}

/// Pages, and chunks, a `Reader` holds on to.
const HELD: usize = 16;

/// Reads many points near each other: it holds the pages and chunks it read last (each at its index mod HELD), so most
/// reads take no lock and count no reference.
pub struct Reader<'a> {
    lib: &'a FieldLib,
    pages: [Option<(usize, Arc<PageData>)>; HELD],
    chunks: [Option<(usize, Arc<Vec<[u8; 2]>>)>; HELD],
}

impl<'a> Reader<'a> {
    pub fn new(lib: &'a FieldLib) -> Self {
        Self { lib, pages: std::array::from_fn(|_| None), chunks: std::array::from_fn(|_| None) }
    }

    /// Instance i at world p, read from level k0 (fields.wgsl field_d's mip), where its distance is known to be at least `least` (inside or out).
    pub fn inst_value(&mut self, i: usize, p: Vec3, k0: usize, least: f32) -> f32 {
        self.inst_read(i, p, k0, least).0
    }

    /// `inst_value`, and the most that is sure of its size: the distance (inside: the depth) is at least that.
    pub fn inst_read(&mut self, i: usize, p: Vec3, k0: usize, least: f32) -> (f32, f32) {
        let lib = self.lib;
        let inst = &lib.instances[i];
        lib.sample_with(self, inst.field, local(&inst.inv, p), k0, least)
    }
}

impl Decoded for Reader<'_> {
    fn entry(&mut self, pi: usize, i: usize) -> u32 {
        let h = &mut self.pages[pi % HELD];
        if h.as_ref().is_none_or(|h| h.0 != pi) {
            *h = Some((pi, self.lib.page(pi)));
        }
        h.as_ref().unwrap().1.table[i]
    }
    fn texel(&mut self, id: usize, t: Vec3) -> f32 {
        let c = id / CHUNK;
        let h = &mut self.chunks[c % HELD];
        if h.as_ref().is_none_or(|h| h.0 != c) {
            *h = Some((c, self.lib.chunk(c)));
        }
        slot_read(&h.as_ref().unwrap().1, id % CHUNK, t)
    }
}

pub fn inv_rigid(r: Mat3, t: Vec3) -> [[f32; 4]; 3] {
    let rt = r.transpose();
    let o = -(rt * t);
    [rt.row(0).extend(o.x).to_array(), rt.row(1).extend(o.y).to_array(), rt.row(2).extend(o.z).to_array()]
}

pub fn world_box(r: Mat3, t: Vec3, lo: Vec3, hi: Vec3) -> (Vec3, Vec3) {
    let (mut mn, mut mx) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
    for c in 0..8 {
        let p = Vec3::new(if c & 1 != 0 { hi.x } else { lo.x }, if c & 2 != 0 { hi.y } else { lo.y }, if c & 4 != 0 { hi.z } else { lo.z });
        let w = r * p + t;
        mn = mn.min(w);
        mx = mx.max(w);
    }
    (mn, mx)
}

/// Split a world matrix into rigid part + scale: (R world-from-local, t, scale), or None if it shears.
pub fn decompose(m: Mat4) -> Option<(Mat3, Vec3, Vec3)> {
    let c = [m.x_axis.truncate(), m.y_axis.truncate(), m.z_axis.truncate()];
    let s = Vec3::new(c[0].length(), c[1].length(), c[2].length());
    if s.min_element() < 1e-12 {
        return None;
    }
    let u = [c[0] / s.x, c[1] / s.y, c[2] / s.z];
    if u[0].dot(u[1]).abs() > 1e-3 || u[0].dot(u[2]).abs() > 1e-3 || u[1].dot(u[2]).abs() > 1e-3 {
        return None;
    }
    Some((Mat3::from_cols(u[0], u[1], u[2]), m.w_axis.truncate(), s))
}

fn extent(p: &[Vec3], idx: &[[u32; 3]]) -> (Vec3, Vec3) {
    let (mut mn, mut mx) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
    for t in idx {
        for &i in t {
            mn = mn.min(p[i as usize]);
            mx = mx.max(p[i as usize]);
        }
    }
    (mn, mx)
}

impl FieldLib {
    /// Field f's material ids (its palette).
    pub fn mats(&self, f: usize) -> &[u16] {
        let end = self.fields.get(f + 1).map_or(self.palette.len(), |n| n.pal);
        &self.palette[self.fields[f].pal..end]
    }

    /// Append baked fields; returns their indices (usize::MAX: none).
    pub fn add_built(&mut self, builds: Vec<Option<FieldBuild>>) -> Vec<usize> {
        builds
            .into_iter()
            .map(|b| match b {
                Some(b) => {
                    let mut f = b.f;
                    f.levels.iter_mut().for_each(|l| l.page += self.pages.len());
                    f.pal = self.palette.len();
                    let (c0, i0, b0, o0) = (self.codes.len() as u32, self.ids.len(), self.chunks.len() * CHUNK, self.frames.len());
                    self.pages.extend(b.pages.iter().map(|p| Page { kind: if p.kind < EMPTY_OUT { p.kind + c0 } else { p.kind }, at: p.at + i0, ..*p }));
                    self.codes.extend_from_slice(&b.codes);
                    self.ids.extend(b.ids.iter().map(|&i| i + b0 as u32));
                    let nc = b.chunks.len();
                    self.chunks.extend(b.chunks.iter().enumerate().map(|(c, &(o, l))| (o + o0, l, if c + 1 < nc { CHUNK as u32 } else { b.n_bricks - (CHUNK * c) as u32 })));
                    self.frames.extend_from_slice(&b.frames);
                    self.n_bricks = b0 + b.n_bricks as usize;
                    self.page_cache.resize(self.pages.len());
                    self.chunk_cache.resize(self.chunks.len());
                    self.palette.extend_from_slice(&b.palette);
                    self.fields.push(f);
                    self.fields.len() - 1
                }
                None => usize::MAX,
            })
            .collect()
    }

    pub fn add_instance(&mut self, field: usize, r: Mat3, t: Vec3, dynamic: bool) -> usize {
        let f = &self.fields[field];
        let (box_min, box_max) = world_box(r, t, f.lo, f.hi);
        self.instances.push(Instance { field, r, t, inv: inv_rigid(r, t), box_min, box_max, dynamic });
        self.instances.len() - 1
    }

    /// What the static instances' distances read (`CpuInstanceSdf`), for a copy (`read_statics`).
    pub fn write_statics(&self, w: &mut crate::snap_work::Writer) {
        let v = |v: Vec3| v.to_array().map(f32::to_bits);
        let field = |f: &Field| {
            let ([a, b, c], [d, e, g], [h, i, j], [k, l, m]) = (v(f.min), v(f.lo), v(f.hi), v(f.ctr));
            let n = f.dims.map(|d| d as u32);
            [a, b, c, f.h.to_bits(), n[0], n[1], n[2], d, e, g, h, i, j, k, l, m, f.rad.to_bits(), f.levels.len() as u32]
        };
        w.put(self.fields.len(), self.fields.iter().map(field));
        let levels: Vec<[u32; 3]> = self.fields.iter().flat_map(|f| &f.levels).map(|l| [l.page as u32, l.range.to_bits(), l.floor.to_bits()]).collect();
        w.slice(&levels);
        w.put(self.pages.len(), self.pages.iter().map(|p| [p.kind, p.n, p.at as u32]));
        w.slice(&self.codes);
        w.slice(&self.ids);
        w.put(self.chunks.len(), self.chunks.iter().map(|c| [c.0 as u32, c.1, c.2]));
        w.slice(&self.frames);
        let statics: Vec<&Instance> = self.instances.iter().filter(|i| !i.dynamic).collect();
        w.put(statics.len(), statics.iter().map(|i| i.field as u32));
        w.put(statics.len(), statics.iter().map(|i| (i.r.to_cols_array(), i.t.to_array())).map(|(r, t)| -> [f32; 12] { std::array::from_fn(|k| if k < 9 { r[k] } else { t[k - 9] }) }));
    }

    /// A library with the static instances of `write_statics`, that holds at most `held` bytes of pages, and of chunks,
    /// decoded. Without materials.
    pub fn read_statics(r: &mut crate::snap_work::Reader, held: usize) -> Option<Self> {
        let fields = r.get::<[u32; 18]>()?;
        let mut levels = r.get::<[u32; 3]>()?.into_iter().map(|l| Level { page: l[0] as usize, range: f32::from_bits(l[1]), floor: f32::from_bits(l[2]) });
        let mut lib = Self::default();
        for f in fields {
            let v = |i: usize| Vec3::from_array([0, 1, 2].map(|k| f32::from_bits(f[i + k])));
            lib.fields.push(Field {
                name: String::new(),
                min: v(0),
                h: f32::from_bits(f[3]),
                dims: [4, 5, 6].map(|k| f[k] as usize),
                lo: v(7),
                hi: v(10),
                ctr: v(13),
                rad: f32::from_bits(f[16]),
                levels: levels.by_ref().take(f[17] as usize).collect(),
                pal: 0,
            });
        }
        lib.pages = r.get::<[u32; 3]>()?.into_iter().map(|p| Page { kind: p[0], n: p[1], at: p[2] as usize }).collect();
        lib.codes = r.get()?;
        lib.ids = r.get()?;
        lib.chunks = r.get::<[u32; 3]>()?.into_iter().map(|c| (c[0] as usize, c[1], c[2])).collect();
        lib.frames = r.get()?;
        lib.page_cache.resize(lib.pages.len());
        lib.chunk_cache.resize(lib.chunks.len());
        (lib.page_cache.most, lib.chunk_cache.most) = (held, held);
        let of = r.get::<u32>()?;
        for (f, m) in of.into_iter().zip(r.get::<[f32; 12]>()?) {
            lib.add_instance(f as usize, Mat3::from_cols_slice(&m[..9]), Vec3::from_slice(&m[9..]), false);
        }
        Some(lib)
    }

    /// CPU sample of field f at local q, as fields.wgsl field_d from level 0.
    pub fn sample(&self, fi: usize, q: Vec3) -> f32 {
        self.sample_mip(fi, q, 0)
    }

    /// CPU sample of field f at local q from level k0 (clamped to its levels), as fields.wgsl field_d.
    pub fn sample_mip(&self, fi: usize, q: Vec3, k0: usize) -> f32 {
        self.sample_with(&mut &*self, fi, q, k0, 0.0).0
    }

    /// `sample_mip` through `dec`, where the field's distance at q is known to be at least `least`, inside or out: the
    /// levels whose bands end short of that hold no more than its sign there, which the others hold too, and are not
    /// read. Also a bound from below on the distance's size.
    fn sample_with(&self, dec: &mut impl Decoded, fi: usize, q: Vec3, k0: usize, least: f32) -> (f32, f32) {
        let f = &self.fields[fi];
        let n = Vec3::new(f.dims[0] as f32, f.dims[1] as f32, f.dims[2] as f32);
        let g = (q - f.min) / f.h - 0.5;
        let l = g.clamp(Vec3::ZERO, n - 1.0);
        let o = (g - l).length() * f.h;
        // no triangle lies outside the mesh's bounds
        let bounds = (q - q.clamp(f.lo, f.hi)).length();
        // so far out that |d(l)| - o, at most the largest distance a level holds less o, is no more than o: the distance
        // to the bounds, which are within the samples' box, is the greater, whatever the field reads
        if o > 0.0 && 2.0 * o >= f.levels.iter().fold(0.0, |a, l| l.range.max(a)) {
            let d = bounds.max(o);
            return (d, d);
        }
        let (d, low) = self.sample_in(dec, f, l, k0, least - o);
        let (d, low) = if o > 0.0 { (o.max(d.abs() - o), o.max(low - o)) } else { (d, low) };
        if d > 0.0 { (d.max(bounds), low.max(bounds)) } else { (d, low) }
    }

    /// At l (level-0 sample units, within the samples' box), from level k0: the first level that stores the point and
    /// reads below its band's edge, at least the floor of each level read, with the first one's sign. Levels whose range
    /// is at most `least`, but the coarsest, are passed over. Also a bound from below on the distance's size (`sure`).
    fn sample_in(&self, dec: &mut impl Decoded, f: &Field, l: Vec3, k0: usize, least: f32) -> (f32, f32) {
        let p = (l + 0.5) * f.h;
        let (mut s, mut lo, mut low) = (0.0f32, 0.0f32, 0.0f32);
        let top = f.levels.len() - 1;
        for k in k0.min(top)..=top {
            let lv = &f.levels[k];
            if k < top && lv.range <= least {
                continue;
            }
            let hk = f.h * (1u32 << k) as f32;
            let nbk = level_nb(f.nb(), k);
            let g = p / hk - 0.5;
            let gl = g.clamp(Vec3::ZERO, UVec3::from_array(nbk.map(|b| (b * B) as u32)).as_vec3());
            match self.read(dec, lv, nbk, gl) {
                Ok(v) => {
                    if s == 0.0 {
                        s = if v < 0.0 { -1.0 } else { 1.0 };
                    }
                    let off = (g - gl).length() * hk;
                    lo = lo.max(v.abs() - off);
                    low = low.max(sure(v.abs(), lv.range, gl, hk) - off);
                    // below the band's edge no sample of the read is clamped: the distance
                    if v.abs() < lv.range - DIAG * hk {
                        break;
                    }
                }
                Err(e) => {
                    if s == 0.0 {
                        s = if e == EMPTY_IN { -1.0 } else { 1.0 };
                    }
                    let d = if e == EMPTY_NEAR { lv.floor - SHELL * f.h } else { lv.floor };
                    (lo, low) = (lo.max(d), low.max(d));
                }
            }
        }
        (s * lo, low)
    }

    /// Level lv's read at g (its sample units, within its samples): the stored brick's trilinear distance, or the
    /// empty brick's EMPTY_OUT / EMPTY_IN / EMPTY_NEAR.
    fn read(&self, dec: &mut impl Decoded, lv: &Level, nbk: [usize; 3], g: Vec3) -> Result<f32, u32> {
        let bi = [0, 1, 2].map(|a| ((g[a] / B as f32) as usize).min(nbk[a] - 1));
        let np = level_np(nbk);
        let pi = lv.page + bi[0] / PB + np[0] * (bi[1] / PB + np[1] * (bi[2] / PB));
        if self.pages[pi].kind >= EMPTY_OUT {
            return Err(self.pages[pi].kind);
        }
        match dec.entry(pi, bi[0] % PB + PB * (bi[1] % PB + PB * (bi[2] % PB))) {
            e if e >= EMPTY_NEAR => Err(e),
            id => {
                let t = g - UVec3::from_array(bi.map(|b| (b * B) as u32)).as_vec3();
                Ok((dec.texel(id as usize, t) * 2.0 - 1.0) * lv.range)
            }
        }
    }

    /// Whether field f holds back shell at level 0: an open surface or a solid thinner than the slab (`shell`).
    pub fn has_shell(&self, f: usize) -> bool {
        let f = &self.fields[f];
        let n: usize = level_np(f.dims.map(|d| (d - 1) / B)).iter().product();
        self.pages[f.levels[0].page..][..n].iter().any(|p| match p.kind {
            EMPTY_NEAR => true,
            k if k >= EMPTY_OUT => false,
            k => self.codes[k as usize].iter().any(|c| (0..4).any(|i| c >> (2 * i) & 3 == 3)),
        })
    }

    /// Page pi decoded (not wholly empty): its bricks' distinct bricks.
    pub fn decode_page(&self, pi: usize) -> PageData {
        let pg = self.pages[pi];
        let c = &self.codes[pg.kind as usize];
        let mut table = [EMPTY_OUT; PB3];
        let mut n = 0;
        for (li, e) in table.iter_mut().enumerate() {
            *e = match c[li / 4] >> (2 * (li % 4)) & 3 {
                0 => EMPTY_OUT,
                1 => EMPTY_IN,
                3 => EMPTY_NEAR,
                _ => {
                    n += 1;
                    self.ids[pg.at + n - 1]
                }
            };
        }
        assert_eq!(n as u32, pg.n, "a field page's codes");
        PageData { table }
    }

    /// Page pi decoded, through the CPU's cache.
    pub fn page(&self, pi: usize) -> Arc<PageData> {
        self.page_cache.get(pi, || (self.decode_page(pi), 4 * PB3))
    }

    /// Chunk c's slots (CHUNK bricks; a field's last chunk fewer), through the CPU's cache.
    pub fn chunk(&self, c: usize) -> Arc<Vec<[u8; 2]>> {
        self.chunk_cache.get(c, || {
            let (o, l, n) = self.chunks[c];
            let slots = decompress(&self.frames[o..o + l as usize], n as usize);
            let b = 2 * slots.len();
            (slots, b)
        })
    }

    pub fn inst_value(&self, i: usize, p: Vec3) -> f32 {
        self.placed_value(self.instances[i].field, &self.instances[i].inv, p)
    }

    /// field `field` placed by the local-from-world rows `m`, at world p
    pub fn placed_value(&self, field: usize, m: &[[f32; 4]; 3], p: Vec3) -> f32 {
        self.sample(field, local(m, p))
    }

    /// GPU data, with room for `blocks` resident pages' blocks. Per field FH vec4s: (min, h), (mesh bounds lo, first
    /// level record), (mesh bounds hi, levels), (level-0 samples per axis, palette element); per level one record:
    /// (its page directory's first element, range, floor, the blocks' first element). A directory entry per page: -1
    /// (wholly EMPTY_OUT), -2 (EMPTY_IN), -3 (not resident), or its block; a block per resident page: per brick (x
    /// fastest) its pool slot, -1, -2 or -4 (EMPTY_NEAR). Indices are exact in f32 (below 2^24).
    pub fn gpu_data(&self, blocks: usize) -> FieldGpuData {
        let inst_off = 0;
        let field_off = inst_off + 4 * self.instances.len().max(1);
        let level_off = field_off + FH * self.fields.len().max(1);
        let dir_off = level_off + self.fields.iter().map(|f| f.levels.len()).sum::<usize>().max(1);
        let pal_off = dir_off + self.pages.len().div_ceil(4).max(1);
        let block_off = pal_off + self.palette.len().div_ceil(4).max(1);
        let total = block_off + PB3 / 4 * blocks.max(1);
        assert!(4 * block_off < 1 << 24, "field data: {block_off} vec4s before the blocks (indices must stay exact in f32)");
        let mut data = vec![[0f32; 4]; total];
        for i in 0..self.instances.len() {
            self.write_inst(&mut data, i);
        }
        let mut lo = level_off;
        for (i, f) in self.fields.iter().enumerate() {
            let o = field_off + FH * i;
            data[o] = [f.min.x, f.min.y, f.min.z, f.h];
            data[o + 1] = [f.lo.x, f.lo.y, f.lo.z, lo as f32];
            data[o + 2] = [f.hi.x, f.hi.y, f.hi.z, f.levels.len() as f32];
            data[o + 3] = [f.dims[0] as f32, f.dims[1] as f32, f.dims[2] as f32, (4 * pal_off + f.pal) as f32];
            for l in &f.levels {
                data[lo] = [(4 * dir_off + l.page) as f32, l.range, l.floor, (4 * block_off) as f32];
                lo += 1;
            }
        }
        for (k, p) in self.pages.iter().enumerate() {
            data[dir_off + k / 4][k % 4] = dir_empty(p.kind);
        }
        for (k, &m) in self.palette.iter().enumerate() {
            data[pal_off + k / 4][k % 4] = m as f32;
        }
        FieldGpuData { data, off: [inst_off as i32, field_off as i32, 0, 0], dir: 4 * dir_off, blocks: 4 * block_off }
    }

    pub fn write_inst(&self, data: &mut [[f32; 4]], i: usize) {
        let inst = &self.instances[i];
        data[4 * i] = inst.inv[0];
        data[4 * i + 1] = inst.inv[1];
        data[4 * i + 2] = inst.inv[2];
        data[4 * i + 3] = [inst.field as f32, inst.dynamic as u32 as f32, 0.0, 0.0];
    }

    /// MB: the distinct bricks decoded, the fields as the library holds them (chunks compressed, pages' codes and ids)
    pub fn mem_mb(&self) -> (f32, f32) {
        let mb = 1.0 / 1048576.0;
        let held = self.frames.len() + self.codes.len() * PB3 / 4 + self.ids.len() * 4 + self.pages.len() * std::mem::size_of::<Page>();
        ((self.n_bricks * S3 * 2) as f32 * mb, held as f32 * mb)
    }

    /// Bytes of the pages and chunks the CPU holds decoded.
    pub fn cache_bytes(&self) -> usize {
        self.page_cache.bytes.load(Relaxed) + self.chunk_cache.bytes.load(Relaxed)
    }
}

/// A page directory entry for a page of kind `kind` that is not resident: wholly empty outside (-1), inside (-2), or
/// not resident (-3).
pub fn dir_empty(kind: u32) -> f32 {
    match kind {
        EMPTY_OUT => -1.0,
        EMPTY_IN => -2.0,
        _ => -3.0,
    }
}

/// q = m · (p, 1), m local-from-world rows
fn local(m: &[[f32; 4]; 3], p: Vec3) -> Vec3 {
    Vec3::new(
        m[0][0] * p.x + m[0][1] * p.y + m[0][2] * p.z + m[0][3],
        m[1][0] * p.x + m[1][1] * p.y + m[1][2] * p.z + m[1][3],
        m[2][0] * p.x + m[2][1] * p.y + m[2][2] * p.z + m[2][3],
    )
}

/// v / 255
static UNORM: [f32; 256] = {
    let mut t = [0.0; 256];
    let mut i = 0;
    while i < 256 {
        t[i] = i as f32 / 255.0;
        i += 1;
    }
    t
};

/// What a trilinear read v of a level's distances says for sure: samples a voxel hk apart, 8 bits over ±range, at g (in
/// samples). From a point's nearest place on the surface, at distance D, each sample around it is at most its own way
/// w: the read is at most the mean of those ways, and the mean of w² is D² plus the samples' variance about the point,
/// t (1 - t) voxels² an axis. So D² is at least the read's square less that. The read alone exceeds D beside edges and
/// thin things, by up to 0.87 voxels.
fn sure(v: f32, range: f32, g: Vec3, hk: f32) -> f32 {
    let t = g.fract();
    // (a sample rounded to 8 bits is up to half a step off)
    let v = (v - range / 255.0).max(0.0);
    (v * v - (t * (1.0 - t)).element_sum() * hk * hk).max(0.0).sqrt()
}

/// Trilinear read of slot `slot` of `slots`' distance channel at t (0 ..= 8 per axis), in 0 ..= 1 (the GPU's filtering
/// of RG8Unorm).
fn slot_read(slots: &[[u8; 2]], slot: usize, t: Vec3) -> f32 {
    let [x0, y0, z0] = t.to_array().map(|v| (v as usize).min(S - 2));
    let w = t - Vec3::new(x0 as f32, y0 as f32, z0 as f32);
    let s: &[[u8; 2]; S3] = slots[slot * S3..(slot + 1) * S3].try_into().unwrap();
    let at = |x: usize, y: usize, z: usize| UNORM[s[x + S * (y + S * z)][0] as usize];
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let c0 = lerp(lerp(at(x0, y0, z0), at(x0 + 1, y0, z0), w.x), lerp(at(x0, y0 + 1, z0), at(x0 + 1, y0 + 1, z0), w.x), w.y);
    let c1 = lerp(lerp(at(x0, y0, z0 + 1), at(x0 + 1, y0, z0 + 1), w.x), lerp(at(x0, y0 + 1, z0 + 1), at(x0 + 1, y0 + 1, z0 + 1), w.x), w.y);
    lerp(c0, c1, w.z)
}

pub struct FieldGpuData {
    pub data: Vec<[f32; 4]>,
    /// data offsets (vec4 units): instances, fields; (the pool's slots along x, y: field_pool.rs)
    pub off: [i32; 4],
    /// the page directories' and the blocks' first elements
    pub dir: usize,
    pub blocks: usize,
}

/// A field's grid: (box corner, voxel, bricks per axis; None: no triangles).
pub fn field_grid(fs: &FieldSrc) -> Option<(Vec3, f32, [usize; 3])> {
    let src = &fs.mesh;
    let (mn, mx) = extent(&src.positions, &src.indices);
    if !(mn.x <= mx.x) {
        return None;
    }
    let pad = if fs.single { REACH } else { 0.0 };
    let h = fs.h;
    let nb = ((mx - mn + Vec3::splat(2.0 * pad) + 4.0 * h) / h).ceil().max(Vec3::ONE).to_array().map(|v| (v as usize).saturating_sub(1).div_ceil(B).max(1));
    let ext = Vec3::new(nb[0] as f32, nb[1] as f32, nb[2] as f32) * (B as f32 * h) + h;
    Some(((mn + mx) * 0.5 - ext * 0.5, h, nb))
}

/// Bricks per axis of level k of a field whose level 0 has `nb`: its samples (voxel h·2^k, from the same corner)
/// cover level 0's.
pub fn level_nb(nb: [usize; 3], k: usize) -> [usize; 3] {
    nb.map(|b| b.div_ceil(1 << k))
}

/// Bake one field (None: no triangles): its levels, quantised.
pub fn build_field(fs: &FieldSrc) -> Option<FieldBuild> {
    let src = &fs.mesh;
    let (min, h, nb) = field_grid(fs)?;
    let (mn, mx) = extent(&src.positions, &src.indices);
    let dims = nb.map(|b| B * b + 1);
    use rayon::prelude::*;
    let t0 = bevy::platform::time::Instant::now();
    // palette: the material ids, in order of first use
    let mut palette: Vec<u16> = vec![];
    let mut pal_of = vec![u16::MAX; 1 << 16];
    let pal = |palette: &mut Vec<u16>, pal_of: &mut [u16], mats: &[u16]| {
        for &m in mats {
            if pal_of[m as usize] == u16::MAX {
                assert!(palette.len() < 256, "field {}: more than 256 materials", src.name);
                pal_of[m as usize] = palette.len() as u16;
                palette.push(m);
            }
        }
    };
    let q8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    // level 0: signed, with the bake's sealing
    let opts = BakeOpts { seen: &fs.seen, seen_xf: Some(fs.xf), ..Default::default() };
    let band = BAND * h;
    let fine = bake_sparse(&src.positions, &src.indices, &src.tri_mat, min, h, nb, BAND, &opts, true);
    // level 0's sign at a local point: its nearest sample's (beyond its samples, outside, as its reads there)
    let n0 = dims.map(|d| d - 1);
    let sign0 = |p: Vec3| -> bool {
        let g = ((p - min) / h - 0.5).round();
        if g.cmplt(Vec3::ZERO).any() || g.cmpgt(Vec3::new(n0[0] as f32, n0[1] as f32, n0[2] as f32)).any() {
            return false;
        }
        let v = [g.x as usize, g.y as usize, g.z as usize];
        let bi = [0, 1, 2].map(|a| (v[a] / B).min(nb[a] - 1));
        match fine.table[bi[0] + nb[0] * (bi[1] + nb[1] * bi[2])] {
            EMPTY_OUT => false,
            EMPTY_IN => true,
            e => fine.dist[e as usize * S3 + (v[0] - B * bi[0]) + S * ((v[1] - B * bi[1]) + S * (v[2] - B * bi[2]))] < 0.0,
        }
    };
    let mut out = FieldBuild {
        f: Field { name: src.name.clone(), min, h, dims, lo: min + 0.5 * h, hi: min + (Vec3::new(dims[0] as f32, dims[1] as f32, dims[2] as f32) - 0.5) * h, ctr: Vec3::ZERO, rad: 0.0, levels: vec![], pal: 0 },
        pages: vec![],
        codes: vec![],
        ids: vec![],
        n_bricks: 0,
        chunks: vec![],
        frames: vec![],
        palette: vec![],
    };
    // the field's distinct bricks: their slots, and their ids by contents
    let mut bricks: Vec<[u8; 2]> = vec![];
    let mut by_hash: FxMap<u128, u32> = FxMap::default();
    let mut intern = |slots: &[[u8; 2]], h: u128| -> u32 {
        *by_hash.entry(h).or_insert_with(|| {
            bricks.extend_from_slice(slots);
            (bricks.len() / S3) as u32 - 1
        })
    };
    let hash = |slots: &[[u8; 2]]| hash128(bytemuck::cast_slice(slots));
    // level 0: its bricks are distinct up to quantisation
    pal(&mut palette, &mut pal_of, &fine.mat);
    let e0 = SHELL * h;
    // whether any level holds back shell (a mesh with no open surface or thin solid has none)
    let mut shells = false;
    let s0 = |i: usize| shell(fine.dist[i], fine.back[i], fine.opp[i], e0);
    let slots: Vec<[u8; 2]> = (0..fine.dist.len()).map(|i| [q8(s0(i) / band * 0.5 + 0.5), pal_of[fine.mat[i] as usize] as u8]).collect();
    let hashes: Vec<u128> = slots.par_chunks(S3).map(hash).collect();
    let id: Vec<u32> = slots.chunks(S3).zip(&hashes).map(|(s, &hh)| intern(s, hh)).collect();
    let mut table: Vec<u32> = fine.table.iter().map(|&e| if e >= EMPTY_OUT { e } else { id[e as usize] }).collect();
    // level 0's bricks with a sample in a back shell
    let shelled: Vec<bool> = fine
        .table
        .iter()
        .map(|&e| {
            let e = e as usize;
            e < fine.dist.len() / S3 && (e * S3..(e + 1) * S3).any(|i| s0(i) < fine.dist[i])
        })
        .collect();
    if shelled.contains(&true) {
        shells = true;
    }
    near_shells(nb, &mut table, &shelled);
    out.f.levels.push(Level { page: 0, range: band, floor: band - HALF_DIAG * h });
    paginate(nb, &table, &mut out);
    let copts = BakeOpts::default();
    for k in 1.. {
        let hk = h * (1u32 << k) as f32;
        let nbk = level_nb(nb, k);
        // the coarsest stores every brick: its band reaches across its samples, and it spans ± the largest distance
        let top = nbk.iter().all(|&b| b <= TOP);
        let band_vox = if top { (B as f32 * Vec3::from_array(nbk.map(|b| b as f32)).length() + 2.0).ceil() } else { BAND };
        // magnitudes, exact within the band (as level 0's), signed as level 0
        let mut v = bake_sparse(&src.positions, &src.indices, &src.tri_mat, min, hk, nbk, band_vox, &copts, false);
        let range = if top { v.dist.iter().fold(hk, |a, &d| a.max(d)) } else { BAND * hk };
        let corner = |b: usize| [b % nbk[0], (b / nbk[0]) % nbk[1], b / (nbk[0] * nbk[1])].map(|c| c * B);
        let at = |c: [usize; 3], t: [usize; 3]| min + (Vec3::new((c[0] + t[0]) as f32, (c[1] + t[1]) as f32, (c[2] + t[2]) as f32) + 0.5) * hk;
        for (b, e) in v.table.iter_mut().enumerate() {
            if *e >= EMPTY_OUT && sign0(at(corner(b), [B / 2; 3])) {
                *e = EMPTY_IN;
            }
        }
        pal(&mut palette, &mut pal_of, &v.mat);
        let (corner, at, sign0, pal_of) = (&corner, &at, &sign0, &pal_of);
        if top {
            assert!(v.table.iter().all(|&e| e < EMPTY_OUT), "field {}: the coarsest level stores every brick", src.name);
        }
        // each stored brick signed as level 0 at its samples (bricks of one unsigned brick can differ), quantised and
        // interned, a batch at a time
        let stored: Vec<usize> = (0..v.table.len()).filter(|&b| v.table[b] < EMPTY_OUT).collect();
        let mut shelled = vec![false; v.table.len()];
        for batch in stored.chunks(4096) {
            let made: Vec<(Vec<[u8; 2]>, u128, bool)> = batch
                .par_iter()
                .map(|&b| {
                    let (c, e) = (corner(b), v.table[b] as usize);
                    let mut any = false;
                    let slots: Vec<[u8; 2]> = (0..S3)
                        .map(|i| {
                            let d = v.dist[e * S3 + i];
                            let d = if sign0(at(c, [i % S, (i / S) % S, i / (S * S)])) { -d } else { d };
                            // level 0's shell, which this level bounds; level 0's sign holds where the surface is
                            // farther than its nearest sample (HALF_DIAG level-0 voxels): nearer, a sample inside a
                            // solid can read as outside and behind its face, so the shell starts there
                            let s = if d.abs() >= HALF_DIAG * h { shell(d, v.back[e * S3 + i], v.opp[e * S3 + i], e0) } else { d };
                            any |= s < d;
                            [q8(s / range * 0.5 + 0.5), pal_of[v.mat[e * S3 + i] as usize] as u8]
                        })
                        .collect();
                    let hh = hash(&slots[..]);
                    (slots, hh, any)
                })
                .collect();
            for (&b, (slots, hh, any)) in batch.iter().zip(made) {
                if any {
                    shelled[b] = true;
                    shells = true;
                }
                v.table[b] = intern(&slots, hh);
            }
        }
        near_shells(nbk, &mut v.table, &shelled);
        out.f.levels.push(Level { page: out.pages.len(), range, floor: range - HALF_DIAG * hk });
        paginate(nbk, &v.table, &mut out);
        if top {
            break;
        }
    }
    // a back shell lies within its depth of the triangles: the bounds are the mesh's grown by it, within the
    // samples' box
    let grow = if shells { e0 } else { 0.0 };
    (out.f.lo, out.f.hi) = ((mn - grow).max(out.f.lo), (mx + grow).min(out.f.hi));
    // the distinct bricks, CHUNK to a frame
    out.n_bricks = (bricks.len() / S3) as u32;
    let frames: Vec<Vec<u8>> = bricks.par_chunks(CHUNK * S3).map(compress).collect();
    for f in frames {
        out.chunks.push((out.frames.len(), f.len() as u32));
        out.frames.extend(f);
    }
    if t0.elapsed().as_secs_f64() > 2.0 {
        println!(
            "field {}: h {h:.3} m, {:?} bricks, {} levels, {} stored, {} distinct, {:.1} MB of frames; bake {:.1} s",
            src.name,
            nb,
            out.f.levels.len(),
            out.ids.len(),
            out.n_bricks,
            out.frames.len() as f32 / 1048576.0,
            t0.elapsed().as_secs_f64()
        );
    }
    out.f.ctr = (mn + mx) * 0.5;
    // the triangles' bounding sphere, grown by level 0's back shell (a mover's field is read from level 0)
    out.f.rad = src.indices.iter().flatten().map(|&i| (src.positions[i as usize] - out.f.ctr).length()).fold(0.0, f32::max) + grow;
    out.palette = palette;
    Some(out)
}

/// A back shell lies within its depth e of the triangles, so it can be nearer than the level's floor only to a point
/// of an empty brick beside a brick with a sample in it (`shelled`, per brick): such an outside brick is EMPTY_NEAR,
/// whose floor is the level's less e. Bricks farther from the shells are a whole brick away from them, beyond the
/// floor, and keep it.
fn near_shells(nbk: [usize; 3], table: &mut [u32], shelled: &[bool]) {
    let ix = |x: usize, y: usize, z: usize| x + nbk[0] * (y + nbk[1] * z);
    let r = |c: usize, n: usize| c.saturating_sub(1)..(c + 2).min(n);
    for z in 0..nbk[2] {
        for y in 0..nbk[1] {
            for x in 0..nbk[0] {
                if table[ix(x, y, z)] == EMPTY_OUT && r(z, nbk[2]).any(|zz| r(y, nbk[1]).any(|yy| r(x, nbk[0]).any(|xx| shelled[ix(xx, yy, zz)]))) {
                    table[ix(x, y, z)] = EMPTY_NEAR;
                }
            }
        }
    }
}

/// A level's bricks (`table`, x fastest: a distinct brick, or EMPTY_OUT / EMPTY_IN / EMPTY_NEAR), as pages of PB³ bricks appended
/// to `out`.
fn paginate(nbk: [usize; 3], table: &[u32], out: &mut FieldBuild) {
    let np = level_np(nbk);
    for pi in 0..np[0] * np[1] * np[2] {
        let p = [pi % np[0], (pi / np[0]) % np[1], pi / (np[0] * np[1])];
        let mut codes = [0u8; PB3 / 4];
        let (mut n_in, mut n_out, mut n_near) = (0u32, 0u32, 0u32);
        let at = out.ids.len();
        for li in 0..PB3 {
            let b = [p[0] * PB + li % PB, p[1] * PB + (li / PB) % PB, p[2] * PB + li / (PB * PB)];
            if (0..3).any(|a| b[a] >= nbk[a]) {
                continue;
            }
            let code = match table[b[0] + nbk[0] * (b[1] + nbk[1] * b[2])] {
                EMPTY_OUT => {
                    n_out += 1;
                    0
                }
                EMPTY_IN => {
                    n_in += 1;
                    1
                }
                EMPTY_NEAR => {
                    n_near += 1;
                    3
                }
                e => {
                    out.ids.push(e);
                    2
                }
            };
            codes[li / 4] |= code << (2 * (li % 4));
        }
        let n = (out.ids.len() - at) as u32;
        let kind = match (n, n_in, n_out, n_near) {
            (0, 0, _, 0) => EMPTY_OUT,
            (0, _, 0, 0) => EMPTY_IN,
            _ => {
                out.codes.push(codes);
                out.codes.len() as u32 - 1
            }
        };
        out.pages.push(Page { kind, n, at });
    }
}

// ---- BVH over boxes (instances, triangles) ----------------------------------------------------------------------
/// An item of a BVH while it is built: twice its box's centre.
#[derive(Clone, Copy)]
struct Mid {
    at: [f32; 3],
    item: u32,
}

impl Mid {
    /// Items from which a radix sort beats a comparison sort.
    const RADIX: usize = 2048;

    /// Stable sort along `ax`, in f32::total_cmp's order.
    fn sort(mids: &mut [Mid], ax: usize, tmp: &mut Vec<Mid>) {
        if mids.len() < Self::RADIX {
            mids.sort_by(|p, q| p.at[ax].total_cmp(&q.at[ax]));
            return;
        }
        // by 11 bits at a time, the lowest first, of the bits that order as the values do
        let digit = |m: &Mid, d: usize| {
            let b = m.at[ax].to_bits();
            (if b >> 31 == 1 { !b } else { b | 1 << 31 }) as usize >> (11 * d) & 2047
        };
        let mut starts = [[0u32; 2048]; 3];
        for m in mids.iter() {
            for (d, s) in starts.iter_mut().enumerate() {
                s[digit(m, d)] += 1;
            }
        }
        tmp.clear();
        tmp.extend_from_slice(mids);
        let (mut from, mut to, mut swapped) = (&mut *mids, &mut tmp[..], false);
        for (d, s) in starts.iter_mut().enumerate() {
            if s.iter().any(|&n| n as usize == from.len()) {
                continue; // all alike in this digit
            }
            let mut at = 0;
            for n in s.iter_mut() {
                at += std::mem::replace(n, at);
            }
            for m in from.iter() {
                let k = &mut s[digit(m, d)];
                to[*k as usize] = *m;
                *k += 1;
            }
            (from, to, swapped) = (to, from, !swapped);
        }
        if swapped {
            to.copy_from_slice(from);
        }
    }
}

pub struct Bvh {
    items: Vec<usize>,
    boxes: Vec<(Vec3, Vec3)>,
    /// per node: bounds, left, right, start, count
    nodes: Vec<(Vec3, Vec3, i32, i32, usize, usize)>,
}

impl Bvh {
    pub fn new(boxes: Vec<(Vec3, Vec3)>) -> Self {
        crate::job::now(Self::paced(boxes, &Pace::free()))
    }
    /// `new`, with checkpoints.
    pub async fn paced(boxes: Vec<(Vec3, Vec3)>, pace: &Pace) -> Self {
        let mut mids: Vec<Mid> = boxes.iter().enumerate().map(|(i, b)| Mid { at: (b.0 + b.1).to_array(), item: i as u32 }).collect();
        let (mut nodes, mut tmp): (Vec<(Vec3, Vec3, i32, i32, usize, usize)>, _) = (vec![], vec![]);
        // The nodes still to be made, each before its children, the left one's subtree before the right one: the first of its
        // mids, how many, the axis along which they are in order (none: usize::MAX), and the node whose right child it is.
        let mut todo = vec![(0, mids.len(), usize::MAX, None)];
        while let Some((lo, n, sorted, right_of)) = todo.pop().filter(|t| t.1 > 0) {
            let id = nodes.len();
            if let Some(p) = right_of {
                let p: &mut (Vec3, Vec3, i32, i32, usize, usize) = &mut nodes[p];
                p.3 = id as i32;
            }
            let mids = &mut mids[lo..lo + n];
            if n <= 4 {
                let (mn, mx) = mids.iter().map(|m| boxes[m.item as usize]).fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |a, b| (a.0.min(b.0), a.1.max(b.1)));
                nodes.push((mn, mx, -1, -1, lo, n));
                continue;
            }
            let (mn, mx) = mids.iter().map(|m| Vec3::from_array(m.at)).fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |a, p| (a.0.min(p), a.1.max(p)));
            let e = mx * 0.5 - mn * 0.5;
            let ax = if e.x >= e.y && e.x >= e.z { 0 } else if e.y >= e.z { 1 } else { 2 };
            if ax != sorted {
                Mid::sort(mids, ax, &mut tmp);
            }
            nodes.push((mn, mx, id as i32 + 1, -1, lo, n));
            todo.push((lo + n / 2, n - n / 2, ax, Some(id)));
            todo.push((lo, n / 2, ax, None));
            if n > 64 {
                pace.tick().await;
            }
        }
        // a node's bounds from its children's, which come after it
        for id in (0..nodes.len()).rev() {
            let (_, _, l, r, ..) = nodes[id];
            if l >= 0 {
                let (a, b) = (nodes[l as usize], nodes[r as usize]);
                (nodes[id].0, nodes[id].1) = (a.0.min(b.0), a.1.max(b.1));
            }
        }
        Self { items: mids.iter().map(|m| m.item as usize).collect(), boxes, nodes }
    }
    /// The tree as one list, each node before its children and the left one's subtree before the right one: bounds, the
    /// node past its subtree, and a leaf's items (first, count; an inner node: none) in `items`.
    pub fn flat(&self) -> (Vec<(Vec3, Vec3, usize, usize, usize)>, &[usize]) {
        let mut out: Vec<_> = self.nodes.iter().map(|n| (n.0, n.1, 0, n.4, if n.2 < 0 { n.5 } else { 0 })).collect();
        for i in (0..out.len()).rev() {
            let r = self.nodes[i].3;
            out[i].2 = if r < 0 { i + 1 } else { out[r as usize].2 };
        }
        (out, &self.items)
    }
    pub fn overlap(&self, mn: Vec3, mx: Vec3, mut cb: impl FnMut(usize)) {
        if self.nodes.is_empty() {
            return;
        }
        let mut stack = vec![0usize];
        let out = |a: Vec3, b: Vec3| a.cmpgt(mx).any() || b.cmplt(mn).any();
        while let Some(k) = stack.pop() {
            let nd = self.nodes[k];
            if out(nd.0, nd.1) {
                continue;
            }
            if nd.2 < 0 {
                for j in nd.4..nd.4 + nd.5 {
                    let (a, b) = self.boxes[self.items[j]];
                    if !out(a, b) {
                        cb(self.items[j]);
                    }
                }
            } else {
                stack.push(nd.2 as usize);
                stack.push(nd.3 as usize);
            }
        }
    }
    fn box_d2(a: Vec3, b: Vec3, p: Vec3) -> f32 {
        (a - p).max(p - b).max(Vec3::ZERO).length_squared()
    }
    /// The items (with their boxes) whose boxes come within r of p.
    pub fn within(&self, p: Vec3, r: f32, mut cb: impl FnMut(usize, (Vec3, Vec3))) {
        if self.nodes.is_empty() {
            return;
        }
        // (depth as in nearest_item)
        let (mut stack, mut n) = ([0usize; 128], 1);
        while n > 0 {
            n -= 1;
            let nd = self.nodes[stack[n]];
            if Self::box_d2(nd.0, nd.1, p) >= r * r {
                continue;
            }
            if nd.2 < 0 {
                for &i in &self.items[nd.4..nd.4 + nd.5] {
                    let bx = self.boxes[i];
                    if Self::box_d2(bx.0, bx.1, p) < r * r {
                        cb(i, bx);
                    }
                }
            } else {
                stack[n] = nd.2 as usize;
                stack[n + 1] = nd.3 as usize;
                n += 2;
            }
        }
    }
    /// min over items of value(i), pruning boxes farther than the current best (values must be ≥ box distance)
    pub fn nearest(&self, p: Vec3, value: impl FnMut(usize) -> f32, best: f32) -> f32 {
        self.nearest_item(p, value, best).0
    }
    /// nearest, and the item whose value it is (None: none is below the `best` given). Once a value is ≤ 0 (p inside
    /// a solid) it returns that leaf's least.
    pub fn nearest_item(&self, p: Vec3, mut value: impl FnMut(usize) -> f32, mut best: f32) -> (f32, Option<usize>) {
        let mut arg = None;
        if self.nodes.is_empty() {
            return (best, arg);
        }
        // median splits: depth log2(items), at most two entries a level
        let (mut stack, mut n) = ([0usize; 128], 1);
        while n > 0 {
            n -= 1;
            let nd = self.nodes[stack[n]];
            let d2 = Self::box_d2(nd.0, nd.1, p);
            if best <= 0.0 || d2 >= best * best {
                continue;
            }
            if nd.2 < 0 {
                for j in nd.4..nd.4 + nd.5 {
                    // an item whose box lies as far as the least value so far cannot lower it
                    let (a, b) = self.boxes[self.items[j]];
                    let d2 = Self::box_d2(a, b, p);
                    if d2 == 0.0 || d2 < best * best && best > 0.0 {
                        let v = value(self.items[j]);
                        if v < best {
                            (best, arg) = (v, Some(self.items[j]));
                        }
                    }
                }
            } else {
                let (a, b) = (nd.2 as usize, nd.3 as usize);
                let (da, db) = (Self::box_d2(self.nodes[a].0, self.nodes[a].1, p), Self::box_d2(self.nodes[b].0, self.nodes[b].1, p));
                let (first, then) = if da < db { (a, b) } else { (b, a) };
                stack[n] = then;
                stack[n + 1] = first;
                n += 2;
            }
        }
        (best, arg)
    }
}

/// CPU sdf() over static instances: per-cell candidate lists (instances whose box is within R of the cell, built
/// lazily) answer |d| < R; farther points fall back to a BVH nearest query.
pub struct CpuInstanceSdf {
    pub lib: std::sync::Arc<FieldLib>,
    statics: Vec<usize>,
    pub bvh: Bvh,
    c: f32,
    gmin: Vec3,
    dims: [usize; 3],
    cells: Vec<OnceLock<Box<[u32]>>>,
}

impl CpuInstanceSdf {
    pub fn new(lib: std::sync::Arc<FieldLib>, bmin: Vec3, bsize: Vec3) -> Self {
        let statics: Vec<usize> = (0..lib.instances.len()).filter(|&i| !lib.instances[i].dynamic).collect();
        let bvh = Bvh::new(statics.iter().map(|&i| (lib.instances[i].box_min, lib.instances[i].box_max)).collect());
        let c = (bsize.max_element() / 128.0).clamp(0.25, 4.0);
        let gmin = bmin - c;
        let dims = [0, 1, 2].map(|a| ((bsize[a] + 2.0 * c) / c).ceil() as usize);
        let cells = (0..dims[0] * dims[1] * dims[2]).map(|_| OnceLock::new()).collect();
        Self { lib, statics, bvh, c, gmin, dims, cells }
    }
    pub fn eval(&self, p: Vec3) -> f32 {
        let r = self.c;
        let g = ((p - self.gmin) / self.c).floor();
        let val = |k: usize| self.lib.inst_value(self.statics[k], p);
        if g.cmpge(Vec3::ZERO).all() && (g.x as usize) < self.dims[0] && (g.y as usize) < self.dims[1] && (g.z as usize) < self.dims[2] {
            let ci = g.x as usize + self.dims[0] * (g.y as usize + self.dims[1] * g.z as usize);
            let list = self.cells[ci].get_or_init(|| {
                let mn = self.gmin + g * self.c - r;
                let mut a = vec![];
                self.bvh.overlap(mn, mn + self.c + 2.0 * r, |k| a.push(k as u32));
                a.into_boxed_slice()
            });
            // more than two voxels outside its box, an instance reads at least its distance to the box (`sample_mip`): one
            // whose box lies as far as the least distance so far cannot lower it. First those whose boxes hold p
            let out = |k: u32| {
                let i = &self.lib.instances[self.statics[k as usize]];
                (p - p.clamp(i.box_min, i.box_max)).length()
            };
            let mut best = list.iter().filter(|&&k| out(k) == 0.0).fold(r, |best, &k| best.min(val(k as usize)));
            for &k in list.iter() {
                let b = out(k);
                if b > 0.0 && (b < best || b <= 2.0 * self.lib.fields[self.lib.instances[self.statics[k as usize]].field].h) {
                    best = best.min(val(k as usize));
                }
            }
            if best < r {
                return best;
            }
        }
        self.bvh.nearest(p, val, f32::INFINITY)
    }
}

/// Procedural triangle-mesh builder. Faces wind counter-clockwise seen from
/// outside (the bake's sign votes use the winding).
#[derive(Default)]
pub struct MeshBuilder {
    pos: Vec<Vec3>,
    idx: Vec<[u32; 3]>,
    mat: Vec<u16>,
}

impl MeshBuilder {
    /// Axis-aligned box: centre c, half extents e.
    pub fn cube(&mut self, c: Vec3, e: Vec3, m: u16) -> &mut Self {
        let b = self.pos.len() as u32;
        for k in 0..8 {
            let s = Vec3::new(if k & 1 != 0 { 1.0 } else { -1.0 }, if k & 2 != 0 { 1.0 } else { -1.0 }, if k & 4 != 0 { 1.0 } else { -1.0 });
            self.pos.push(c + s * e);
        }
        for q in [[0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4], [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6]] {
            self.idx.push([b + q[0], b + q[1], b + q[2]]);
            self.idx.push([b + q[0], b + q[2], b + q[3]]);
            self.mat.extend([m, m]);
        }
        self
    }
    pub fn sphere(&mut self, c: Vec3, r: f32, m: u16, seg: u32) -> &mut Self {
        let base = self.pos.len() as u32;
        let rings = seg / 2;
        for j in 0..=rings {
            for i in 0..=seg {
                let th = std::f32::consts::PI * j as f32 / rings as f32;
                let ph = std::f32::consts::TAU * i as f32 / seg as f32;
                self.pos.push(c + r * Vec3::new(th.sin() * ph.cos(), th.cos(), th.sin() * ph.sin()));
            }
        }
        for j in 0..rings {
            for i in 0..seg {
                let a = base + i + j * (seg + 1);
                let (b, d) = (a + 1, a + seg + 1);
                let e = d + 1;
                if j > 0 {
                    self.idx.push([a, b, d]);
                    self.mat.push(m);
                }
                if j < rings - 1 {
                    self.idx.push([b, e, d]);
                    self.mat.push(m);
                }
            }
        }
        self
    }
    pub fn build(&self, name: &str) -> MeshSrc {
        MeshSrc { name: name.into(), positions: self.pos.clone(), indices: self.idx.clone(), tri_mat: self.mat.clone(), normals: vec![], uvs: vec![] }
    }
}

#[cfg(test)]
mod tests {
    use super::Mid;

    /// The radix sort orders as the stable comparison sort does, ties, negative and equal values included.
    #[test]
    fn mid_sort_is_the_stable_order() {
        let mut s = 7u64;
        for (n, steps) in [(Mid::RADIX, 16), (5 * Mid::RADIX + 3, 4096), (Mid::RADIX, 1)] {
            let mut a: Vec<Mid> = (0..n as u32)
                .map(|item| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    Mid { at: [((s >> 40) % steps) as f32 * 0.37 - 100.0 * (s >> 63) as f32; 3], item }
                })
                .collect();
            let mut b = a.clone();
            b.sort_by(|p, q| p.at[1].total_cmp(&q.at[1]));
            Mid::sort(&mut a, 1, &mut vec![]);
            assert!(a.iter().zip(&b).all(|(p, q)| p.item == q.item));
        }
    }
}
