//! Per-mesh signed distance fields and their instances.
//!
//! A field is one triangle set's distance in its own frame, at samples min + (i + ½)·h over its box (the mesh's
//! bounds plus a margin of two voxels, and for a mover REACH more), signed by the bake's flood fill (bake.rs
//! bake_sparse) with its sealing: empty space that reaches no probe volume, in the instance's placement, is solid.
//! The voxel h follows the detail the probes resolve (sdf.rs), whatever the mesh's size: memory follows the surface,
//! not the volume.
//!
//! Sparse, as levels of narrow bands (Lumen's mesh distance field mips). Level k has voxel h·2^k over the same box,
//! in bricks of 8³ cells; a brick table per level names, for each brick, a slot of the brick pool or that the brick is
//! empty: no surface within the band (BAND voxels of the level) of its samples. A slot holds the brick's 9³ samples
//! (its own and the next brick's first layer, so a trilinear read stays in one slot), RG8Unorm: the distance, and the
//! material as an index into the field's palette (at most 256 ids). Level 0 stores the signed distance over ±band and
//! marks its empty bricks outside or inside; the coarser levels store the magnitude over 0 .. band. The coarsest
//! level, the first whose bricks number at most TOP per axis, stores every brick, over 0 .. the largest distance.
//! A read in an empty level-0 brick, or one at the band's edge (where a sample may be clamped to the band), takes the
//! first coarser level that stores the point and reads below its own band's edge: its magnitude, at least the band
//! of every level passed, with the brick's sign. Every level's read is trilinear between exact samples (within half a
//! voxel diagonal of the distance, as level 0's), so a read is within about one voxel of the level whose band reaches
//! //! the distance, at every distance, and memory follows the surface at every level. Outside its samples' box a field
//! reads max(o, |d(l)| − o) at the box point l nearest the query (o = |q − l|), and a positive read is at least the
//! distance to the mesh's bounds: lower bounds, continuous.
//!
//! An instance is a field placed by a rigid transform (its scale is baked into the field); its world box bounds
//! where the field is read. Rays never march the fields: the clipmap (clipmap.rs) composites their union.
//! GPU (`gpu_data`; read by fields.wgsl field_d / field_mat): the brick pool (slots of 9³ texels, PX × PY × .. slots),
//! and one storage buffer of vec4: per instance 4 (local-from-world rows, (field)), per field FH (see `gpu_data`), per
//! level one, the brick tables, the palettes.
//! Baking (`build_field`, `FieldLib::add_meshes`) runs on the CPU and is separate from the upload (`gpu_data`, then
//! clipmap.rs `FieldGpu::new`), so fields baked ahead of time (field_asset.rs) load into the same library.

use bevy::math::{Mat3, Mat4, UVec3, Vec3};
use rayon::prelude::*;
use std::sync::OnceLock;

use crate::bake::{bake_sparse, BakeOpts, EMPTY_IN, EMPTY_OUT};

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
/// Slots along x and y of the pool (WebGPU's maxTextureDimension3D, 2048, over S).
const POOL_AXIS: usize = 2048 / S;
/// vec4s per field in the GPU data (fields.wgsl FH).
const FH: usize = 4;
/// Half a voxel's diagonal, in voxels: a point of a brick is at most this far from one of its samples, and a trilinear
/// read of a distance's samples exceeds the distance by at most this.
const HALF_DIAG: f32 = 0.8660254;
/// A voxel's diagonal, in voxels: the samples of one trilinear read are within it of each other, so when one of them
/// is clamped to the band (the distance at least the band there), all are at least the band less this.
const DIAG: f32 = 1.7320508;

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
    /// the mesh's bounds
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
    /// first entry of its brick table in the library (in a FieldBuild: in the build's)
    pub table: usize,
    /// stored distances span ±range (level 0) or 0 ..= range (the magnitude: the others)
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
    /// points in empty space, in the mesh's frame
    pub outside: Vec<Vec3>,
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
    /// the levels' brick tables, in level order; per brick (x fastest): its slot among `slots`, or EMPTY_OUT /
    /// EMPTY_IN. Slots are taken in table order.
    pub table: Vec<u32>,
    /// 9³ texels per slot (x fastest)
    pub slots: Vec<[u8; 2]>,
    /// material ids by texel index
    pub palette: Vec<u16>,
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
    /// every field's levels' brick tables (slots of `slots`, or EMPTY_OUT / EMPTY_IN)
    table: Vec<u32>,
    /// the brick pool: 9³ texels per slot
    slots: Vec<[u8; 2]>,
    palette: Vec<u16>,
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
    /// Bake fields for `srcs` (in parallel) and append them; returns their indices (usize::MAX: no triangles).
    pub fn add_meshes(&mut self, srcs: Vec<FieldSrc>) -> Vec<usize> {
        let builds: Vec<Option<FieldBuild>> = srcs.into_par_iter().map(|s| build_field(&s)).collect();
        self.add_built(builds)
    }

    /// Append baked fields; returns their indices (usize::MAX: none).
    pub fn add_built(&mut self, builds: Vec<Option<FieldBuild>>) -> Vec<usize> {
        builds
            .into_iter()
            .map(|b| match b {
                Some(b) => {
                    let base = self.slots.len() / S3;
                    let mut f = b.f;
                    f.levels.iter_mut().for_each(|l| l.table += self.table.len());
                    f.pal = self.palette.len();
                    self.table.extend(b.table.iter().map(|&e| if e < EMPTY_OUT { e + base as u32 } else { e }));
                    self.slots.extend_from_slice(&b.slots);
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

    /// CPU sample of field f at local q, as fields.wgsl field_d.
    pub fn sample(&self, fi: usize, q: Vec3) -> f32 {
        let f = &self.fields[fi];
        let n = Vec3::new(f.dims[0] as f32, f.dims[1] as f32, f.dims[2] as f32);
        let g = (q - f.min) / f.h - 0.5;
        let l = g.clamp(Vec3::ZERO, n - 1.0);
        let o = (g - l).length() * f.h;
        let d = self.sample_in(f, l);
        let d = if o > 0.0 { o.max(d.abs() - o) } else { d };
        // no triangle lies outside the mesh's bounds
        if d > 0.0 { d.max((q - q.clamp(f.lo, f.hi)).length()) } else { d }
    }

    /// At l (level-0 sample units, within the samples' box): a stored level-0 brick's trilinear read, or an empty
    /// brick's bound from the coarser levels.
    fn sample_in(&self, f: &Field, l: Vec3) -> f32 {
        // level k's entry at g (its sample units, clamped to its samples): (table entry, the point in its brick)
        let entry = |lv: &Level, nb: [usize; 3], g: Vec3| {
            let bi = [0, 1, 2].map(|a| ((g[a] / B as f32) as usize).min(nb[a] - 1));
            let e = self.table[lv.table + bi[0] + nb[0] * (bi[1] + nb[1] * bi[2])];
            (e, g - UVec3::from_array(bi.map(|b| (b * B) as u32)).as_vec3())
        };
        let nb = f.nb();
        let (e, t) = entry(&f.levels[0], nb, l);
        let (s, mut lo) = if e < EMPTY_OUT {
            let v = (self.slot_read(e as usize, t) * 2.0 - 1.0) * f.levels[0].range;
            // below the band's edge no sample of the read is clamped: the distance
            if v.abs() < f.levels[0].range - DIAG * f.h {
                return v;
            }
            (v.signum(), v.abs())
        } else {
            (if e == EMPTY_OUT { 1.0 } else { -1.0 }, f.levels[0].floor)
        };
        let p = (l + 0.5) * f.h;
        for (k, lv) in f.levels.iter().enumerate().skip(1) {
            let hk = f.h * (1u32 << k) as f32;
            let nbk = level_nb(nb, k);
            let g = p / hk - 0.5;
            let gl = g.clamp(Vec3::ZERO, UVec3::from_array(nbk.map(|b| (b * B) as u32)).as_vec3());
            let (e, t) = entry(lv, nbk, gl);
            if e < EMPTY_OUT {
                let m = self.slot_read(e as usize, t) * lv.range;
                lo = lo.max(m - (g - gl).length() * hk);
                if m < lv.range - DIAG * hk {
                    break;
                }
            } else {
                lo = lo.max(lv.floor);
            }
        }
        s * lo
    }

    /// Trilinear read of slot `slot`'s distance channel at t (0 ..= 8 per axis), in 0 ..= 1 (the GPU's filtering of
    /// RG8Unorm).
    fn slot_read(&self, slot: usize, t: Vec3) -> f32 {
        let i = t.floor().min(Vec3::splat((S - 2) as f32));
        let w = t - i;
        let (x0, y0, z0) = (i.x as usize, i.y as usize, i.z as usize);
        let at = |x: usize, y: usize, z: usize| self.slots[slot * S3 + x + S * (y + S * z)][0] as f32 / 255.0;
        let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
        let c0 = lerp(lerp(at(x0, y0, z0), at(x0 + 1, y0, z0), w.x), lerp(at(x0, y0 + 1, z0), at(x0 + 1, y0 + 1, z0), w.x), w.y);
        let c1 = lerp(lerp(at(x0, y0, z0 + 1), at(x0 + 1, y0, z0 + 1), w.x), lerp(at(x0, y0 + 1, z0 + 1), at(x0 + 1, y0 + 1, z0 + 1), w.x), w.y);
        lerp(c0, c1, w.z)
    }

    pub fn inst_value(&self, i: usize, p: Vec3) -> f32 {
        self.placed_value(self.instances[i].field, &self.instances[i].inv, p)
    }

    /// field `field` placed by the local-from-world rows `m`, at world p
    pub fn placed_value(&self, field: usize, m: &[[f32; 4]; 3], p: Vec3) -> f32 {
        let q = Vec3::new(
            m[0][0] * p.x + m[0][1] * p.y + m[0][2] * p.z + m[0][3],
            m[1][0] * p.x + m[1][1] * p.y + m[1][2] * p.z + m[1][3],
            m[2][0] * p.x + m[2][1] * p.y + m[2][2] * p.z + m[2][3],
        );
        self.sample(field, q)
    }

    /// GPU data: the brick pool (RG8Unorm texels; slot s at (s mod PX, s / PX mod PY, s / (PX·PY))·9) and the data
    /// buffer. Per field FH vec4s: (min, h), (mesh bounds lo, first level record), (mesh bounds hi, levels),
    /// (level-0 samples per axis, palette element); per level one record: (brick table element, range, floor, -).
    /// Indices are exact in f32 (below 2^24); a table entry is a slot, or -1 (EMPTY_OUT), -2 (EMPTY_IN).
    pub fn gpu_data(&self) -> FieldGpuData {
        let n = (self.slots.len() / S3).max(1);
        let px = n.min(POOL_AXIS);
        let py = n.div_ceil(px).min(POOL_AXIS);
        let pz = n.div_ceil(px * py);
        assert!(pz <= POOL_AXIS, "field brick pool: {n} slots exceed {POOL_AXIS}^3");
        let dims = [px * S, py * S, pz * S];
        let mut pool = vec![[0u8; 2]; dims[0] * dims[1] * dims[2]];
        for (k, slot) in self.slots.chunks_exact(S3).enumerate() {
            let o = [(k % px) * S, ((k / px) % py) * S, (k / (px * py)) * S];
            for z in 0..S {
                for y in 0..S {
                    let at = o[0] + dims[0] * ((o[1] + y) + dims[1] * (o[2] + z));
                    pool[at..at + S].copy_from_slice(&slot[S * (y + S * z)..S * (y + S * z) + S]);
                }
            }
        }
        let inst_off = 0;
        let field_off = inst_off + 4 * self.instances.len().max(1);
        let level_off = field_off + FH * self.fields.len().max(1);
        let table_off = level_off + self.fields.iter().map(|f| f.levels.len()).sum::<usize>().max(1);
        let pal_off = table_off + self.table.len().div_ceil(4).max(1);
        let total = pal_off + self.palette.len().div_ceil(4).max(1);
        assert!(4 * total < 1 << 24, "field data: {total} vec4s (indices must stay exact in f32)");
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
                data[lo] = [(4 * table_off + l.table) as f32, l.range, l.floor, 0.0];
                lo += 1;
            }
        }
        for (k, &e) in self.table.iter().enumerate() {
            data[table_off + k / 4][k % 4] = match e {
                EMPTY_OUT => -1.0,
                EMPTY_IN => -2.0,
                s => s as f32,
            };
        }
        for (k, &m) in self.palette.iter().enumerate() {
            data[pal_off + k / 4][k % 4] = m as f32;
        }
        FieldGpuData { pool, dims, data, off: [inst_off as i32, field_off as i32, px as i32, py as i32] }
    }

    pub fn write_inst(&self, data: &mut [[f32; 4]], i: usize) {
        let inst = &self.instances[i];
        data[4 * i] = inst.inv[0];
        data[4 * i + 1] = inst.inv[1];
        data[4 * i + 2] = inst.inv[2];
        data[4 * i + 3] = [inst.field as f32, 0.0, 0.0, 0.0];
    }

    /// (GPU MB: brick pool and tables, CPU MB: the same)
    pub fn mem_mb(&self) -> (f32, f32) {
        let mb = (self.slots.len() * 2 + self.table.len() * 4) as f32 / 1048576.0;
        (mb, mb)
    }
}

pub struct FieldGpuData {
    /// the brick pool, RG8Unorm texels (distance, palette index), x fastest
    pub pool: Vec<[u8; 2]>,
    pub dims: [usize; 3],
    pub data: Vec<[f32; 4]>,
    /// data offsets (vec4 units): instances, fields; the pool's slots along x, y
    pub off: [i32; 4],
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
    let t0 = bevy::platform::time::Instant::now();
    // palette: the material ids, in order of first use
    let mut palette: Vec<u16> = vec![];
    let mut pal_of = vec![u16::MAX; 1 << 16];
    let mut pal = |m: u16| -> u8 {
        if pal_of[m as usize] == u16::MAX {
            assert!(palette.len() < 256, "field {}: more than 256 materials", src.name);
            pal_of[m as usize] = palette.len() as u16;
            palette.push(m);
        }
        pal_of[m as usize] as u8
    };
    let q8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    // level 0: signed, with the bake's sealing
    let opts = BakeOpts { outside: &fs.outside, seen: &fs.seen, seen_xf: Some(fs.xf), quiet: true, ..Default::default() };
    let band = BAND * h;
    let fine = bake_sparse(&src.positions, &src.indices, &src.tri_mat, min, h, nb, BAND, &opts, true);
    let mut slots: Vec<[u8; 2]> = fine.dist.iter().zip(&fine.mat).map(|(&d, &m)| [q8(d / band * 0.5 + 0.5), pal(m)]).collect();
    let mut table = fine.table;
    let mut levels = vec![Level { table: 0, range: band, floor: band - HALF_DIAG * h }];
    // the coarser levels: magnitudes (an empty brick's sign is level 0's)
    let copts = BakeOpts { quiet: true, ..Default::default() };
    for k in 1.. {
        let hk = h * (1u32 << k) as f32;
        let nbk = level_nb(nb, k);
        let (t, s0) = (table.len(), (slots.len() / S3) as u32);
        // magnitudes, exact within the band (as level 0's)
        // the coarsest stores every brick: its band reaches across its samples, and it spans 0 .. the largest distance
        let top = nbk.iter().all(|&b| b <= TOP);
        let band_vox = if top { (B as f32 * Vec3::from_array(nbk.map(|b| b as f32)).length() + 2.0).ceil() } else { BAND };
        let v = bake_sparse(&src.positions, &src.indices, &src.tri_mat, min, hk, nbk, band_vox, &copts, false);
        let range = if top { v.dist.iter().fold(hk, |a, &d| a.max(d)) } else { BAND * hk };
        table.extend(v.table.iter().map(|&e| if e < EMPTY_OUT { e + s0 } else { e }));
        slots.extend(v.dist.iter().zip(&v.mat).map(|(&d, &m)| [q8(d / range), pal(m)]));
        levels.push(Level { table: t, range, floor: range - HALF_DIAG * hk });
        if top {
            assert!(table[t..].iter().all(|&e| e < EMPTY_OUT), "field {}: the coarsest level stores every brick", src.name);
            break;
        }
    }
    if t0.elapsed().as_secs_f64() > 10.0 {
        println!("field {}: h {h:.3} m, {:?} bricks, {} levels, {} slots; bake {:.1} s", src.name, nb, levels.len(), slots.len() / S3, t0.elapsed().as_secs_f64());
    }
    let ctr = (mn + mx) * 0.5;
    let rad = src.indices.iter().flatten().map(|&i| (src.positions[i as usize] - ctr).length()).fold(0.0, f32::max);
    Some(FieldBuild { f: Field { name: src.name.clone(), min, h, dims, lo: mn, hi: mx, ctr, rad, levels, pal: 0 }, table, slots, palette })
}

// ---- BVH over boxes (instances) ---------------------------------------------------------------------------------
pub struct Bvh {
    items: Vec<usize>,
    boxes: Vec<(Vec3, Vec3)>,
    /// per node: bounds, left, right, start, count
    nodes: Vec<(Vec3, Vec3, i32, i32, usize, usize)>,
}

impl Bvh {
    pub fn new(boxes: Vec<(Vec3, Vec3)>) -> Self {
        let n = boxes.len();
        let mut b = Bvh { items: (0..n).collect(), boxes, nodes: vec![] };
        if n > 0 {
            b.build(0, n);
        }
        b
    }
    fn build(&mut self, lo: usize, hi: usize) -> i32 {
        let id = self.nodes.len();
        let (mut mn, mut mx, mut cmn, mut cmx) = (Vec3::INFINITY, Vec3::NEG_INFINITY, Vec3::INFINITY, Vec3::NEG_INFINITY);
        for k in lo..hi {
            let (a, c) = self.boxes[self.items[k]];
            mn = mn.min(a);
            mx = mx.max(c);
            let ce = (a + c) * 0.5;
            cmn = cmn.min(ce);
            cmx = cmx.max(ce);
        }
        self.nodes.push((mn, mx, -1, -1, lo, hi - lo));
        if hi - lo <= 4 {
            return id as i32;
        }
        let e = cmx - cmn;
        let ax = if e.x >= e.y && e.x >= e.z { 0 } else if e.y >= e.z { 1 } else { 2 };
        let boxes = &self.boxes;
        self.items[lo..hi].sort_by(|&p, &q| {
            let (a, b) = ((boxes[p].0 + boxes[p].1)[ax], (boxes[q].0 + boxes[q].1)[ax]);
            a.total_cmp(&b)
        });
        let mid = (lo + hi) / 2;
        let l = self.build(lo, mid);
        let r = self.build(mid, hi);
        self.nodes[id].2 = l;
        self.nodes[id].3 = r;
        id as i32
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
    /// min over items of value(i), pruning boxes farther than the current best (values must be ≥ box distance)
    pub fn nearest(&self, p: Vec3, value: impl Fn(usize) -> f32, mut best: f32) -> f32 {
        if self.nodes.is_empty() {
            return best;
        }
        let mut stack = vec![0usize];
        while let Some(k) = stack.pop() {
            let nd = self.nodes[k];
            let d2 = Self::box_d2(nd.0, nd.1, p);
            if best <= 0.0 || d2 >= best * best {
                continue;
            }
            if nd.2 < 0 {
                for j in nd.4..nd.4 + nd.5 {
                    best = best.min(value(self.items[j]));
                }
            } else {
                let (a, b) = (nd.2 as usize, nd.3 as usize);
                let (da, db) = (Self::box_d2(self.nodes[a].0, self.nodes[a].1, p), Self::box_d2(self.nodes[b].0, self.nodes[b].1, p));
                if da < db {
                    stack.push(b);
                    stack.push(a);
                } else {
                    stack.push(a);
                    stack.push(b);
                }
            }
        }
        best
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
            let mut best = r;
            for &k in list.iter() {
                best = best.min(val(k as usize));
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
