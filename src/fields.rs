//! Per-mesh signed distance fields and their instances.
//!
//! A field is one triangle set's distance in its own frame, at samples min + (i + ½)·h over its box (the mesh's
//! bounds plus a margin of two voxels, and for a mover REACH more), signed by the bake's flood fill (bake.rs
//! bake_sparse) with its sealing: empty space that reaches no probe volume, in the instance's placement, is solid.
//! The voxel h follows the detail the probes resolve (sdf.rs), whatever the mesh's size: memory follows the surface,
//! not the volume.
//!
//! Sparse, as a narrow band (BAND voxels) of bricks of 8³ cells: a brick table per field names, for each brick, a
//! slot of the brick pool or that the brick is empty (wholly outside, or inside). A slot holds the brick's 9³ samples
//! (its own and the next brick's first layer, so a trilinear read stays in one slot), RG8Unorm: the distance over
//! ±band, and the material as an index into the field's palette (at most 256 ids). An empty brick reads a dense
//! coarse grid (voxel `hc`, its own slots, the distance's magnitude over 0 .. crange) less its error, at least the
//! band, with the brick's sign. Outside its box a field reads max(o, |d(l)| − o) at the box point l nearest the query
//! (o = |q − l|), a lower bound continuous with the inside.
//!
//! An instance is a field placed by a rigid transform (its scale is baked into the field); its world box bounds
//! where the field is read. Rays never march the fields: the clipmap (clipmap.rs) composites their union.
//! GPU (`gpu_data`; read by fields.wgsl field_d / field_mat): the brick pool (slots of 9³ texels, PX × PY × .. slots),
//! and one storage buffer of vec4: per instance 4 (local-from-world rows, (field)), per field FH (see `gpu_data`),
//! the brick tables, the palettes.
//! Baking (`build_field`, `FieldLib::add_meshes`) runs on the CPU and is separate from the upload (`gpu_data`, then
//! clipmap.rs `FieldGpu::new`), so fields baked ahead of time (field_asset.rs) load into the same library.

use bevy::math::{Mat3, Mat4, UVec3, Vec3};
use rayon::prelude::*;
use std::sync::OnceLock;

use crate::bake::{bake_grid, bake_sparse, BakeOpts, EMPTY_IN, EMPTY_OUT};

/// A mover's field is read within REACH of its bounding sphere (fields.wgsl sdf_mesh_movers; farther, the distance
/// to that sphere): its box extends REACH past the mesh, so every read is inside the field.
pub const REACH: f32 = 0.25;
/// The narrow band: bricks are stored where a surface comes within BAND voxels of a sample.
const BAND: f32 = 4.0;
/// Cells per brick along an axis, samples per slot along an axis, and per slot.
const B: usize = 8;
const S: usize = B + 1;
pub const S3: usize = S * S * S;
/// The coarse grid's voxel: COARSE_MIN fine voxels, or the box's longest side over COARSE_N.
const COARSE_MIN: f32 = 2.0;
const COARSE_N: f32 = 48.0;
/// Slots along x and y of the pool (WebGPU's maxTextureDimension3D, 2048, over S).
const POOL_AXIS: usize = 2048 / S;
/// vec4s per field in the GPU data (fields.wgsl FH).
const FH: usize = 5;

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
    /// the box, min .. min + dims·h
    pub lo: Vec3,
    pub hi: Vec3,
    /// bounding sphere of the triangles (local frame): centre, radius
    pub ctr: Vec3,
    pub rad: f32,
    /// stored distances span ±band
    pub band: f32,
    /// first entry of its brick table and palette in the library (in a FieldBuild: 0)
    pub table: usize,
    pub pal: usize,
    /// coarse grid: voxel, samples per axis (8·n + 1), distance range, first slot (in a FieldBuild: after the fine
    /// bricks')
    pub hc: f32,
    pub cdims: [usize; 3],
    pub crange: f32,
    pub cslot: usize,
}

impl Field {
    fn nb(&self) -> [usize; 3] {
        self.dims.map(|d| (d - 1) / B)
    }
    fn cnb(&self) -> [usize; 3] {
        self.cdims.map(|d| (d - 1) / B)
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
    /// per brick (x fastest): its slot among `slots` (the fine bricks, in brick order), or EMPTY_OUT / EMPTY_IN
    pub table: Vec<u32>,
    /// 9³ texels per slot (x fastest): the fine bricks', then the coarse grid's bricks (in brick order)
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
    /// every field's brick table (slots of `slots`, or EMPTY_OUT / EMPTY_IN)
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
                    f.table = self.table.len();
                    f.pal = self.palette.len();
                    f.cslot += base;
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
        if o > 0.0 { o.max(d.abs() - o) } else { d }
    }

    /// At l (sample units, within the samples' box): a stored brick's trilinear read, or an empty brick's bound.
    fn sample_in(&self, f: &Field, l: Vec3) -> f32 {
        let nb = f.nb();
        let bi = [0, 1, 2].map(|a| ((l[a] / B as f32) as usize).min(nb[a] - 1));
        let e = self.table[f.table + bi[0] + nb[0] * (bi[1] + nb[1] * bi[2])];
        if e < EMPTY_OUT {
            let t = l - UVec3::from_array(bi.map(|b| (b * B) as u32)).as_vec3();
            return (self.slot_read(e as usize, t) * 2.0 - 1.0) * f.band;
        }
        let s = if e == EMPTY_OUT { 1.0 } else { -1.0 };
        let gc = (l + 0.5) * f.h / f.hc - 0.5;
        let cn = Vec3::new(f.cdims[0] as f32, f.cdims[1] as f32, f.cdims[2] as f32);
        let lc = gc.clamp(Vec3::ZERO, cn - 1.0);
        let cnb = f.cnb();
        let cb = [0, 1, 2].map(|a| ((lc[a] / B as f32) as usize).min(cnb[a] - 1));
        let slot = f.cslot + cb[0] + cnb[0] * (cb[1] + cnb[1] * cb[2]);
        let t = lc - UVec3::from_array(cb.map(|b| (b * B) as u32)).as_vec3();
        let dc = self.slot_read(slot, t) * f.crange;
        s * empty_floor(f).max(dc - coarse_err(f) - (gc - lc).length() * f.hc)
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
    /// buffer. Per field FH vec4s: (min, h), (brick table element, band, palette element, empty-brick floor),
    /// (samples per axis, -), (coarse voxel, coarse range, first coarse slot, coarse error), (coarse samples per axis,
    /// -). Indices are exact in f32 (below 2^24); a table entry is a slot, or -1 (EMPTY_OUT), -2 (EMPTY_IN).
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
        let table_off = field_off + FH * self.fields.len().max(1);
        let pal_off = table_off + self.table.len().div_ceil(4).max(1);
        let total = pal_off + self.palette.len().div_ceil(4).max(1);
        assert!(4 * total < 1 << 24, "field data: {total} vec4s (indices must stay exact in f32)");
        let mut data = vec![[0f32; 4]; total];
        for i in 0..self.instances.len() {
            self.write_inst(&mut data, i);
        }
        for (i, f) in self.fields.iter().enumerate() {
            let o = field_off + FH * i;
            let v3 = |d: [usize; 3]| [d[0] as f32, d[1] as f32, d[2] as f32, 0.0];
            data[o] = [f.min.x, f.min.y, f.min.z, f.h];
            data[o + 1] = [(4 * table_off + f.table) as f32, f.band, (4 * pal_off + f.pal) as f32, empty_floor(f)];
            data[o + 2] = v3(f.dims);
            data[o + 3] = [f.hc, f.crange, f.cslot as f32, coarse_err(f)];
            data[o + 4] = v3(f.cdims);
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

/// An empty brick's samples are all at least the band from a surface: a point among them at least this.
fn empty_floor(f: &Field) -> f32 {
    f.band - 0.5 * 3f32.sqrt() * f.h
}

/// The coarse grid's read exceeds the distance by at most this: trilinear between samples a voxel diagonal apart
/// (half of it), the 8-bit step, and slack for the bake's nearest triangle.
fn coarse_err(f: &Field) -> f32 {
    f.hc + f.crange / 510.0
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

/// Bake one field (None: no triangles): the narrow band, the coarse grid, quantised.
pub fn build_field(fs: &FieldSrc) -> Option<FieldBuild> {
    let src = &fs.mesh;
    let (min, h, nb) = field_grid(fs)?;
    let (mn, mx) = extent(&src.positions, &src.indices);
    let dims = nb.map(|b| B * b + 1);
    let ext = Vec3::new(dims[0] as f32, dims[1] as f32, dims[2] as f32) * h;
    let opts = BakeOpts { outside: &fs.outside, seen: &fs.seen, seen_xf: Some(fs.xf), quiet: true, ..Default::default() };
    let band = BAND * h;
    let t0 = bevy::platform::time::Instant::now();
    let fine = bake_sparse(&src.positions, &src.indices, &src.tri_mat, min, h, nb, BAND, &opts);
    // the coarse grid: magnitudes only (an empty brick's sign is the fine bake's)
    let hc = (COARSE_MIN * h).max(ext.max_element() / COARSE_N);
    let cnb = (ext / hc).ceil().to_array().map(|v| (v as usize).saturating_sub(1).div_ceil(B).max(1));
    let cdims = cnb.map(|b| B * b + 1);
    let copts = BakeOpts { quiet: true, ..Default::default() };
    let coarse = bake_grid(&src.positions, &src.indices, &src.tri_mat, min, hc, cdims, &copts);
    let crange = coarse.dist.iter().fold(hc, |a, d| a.max(d.abs()));
    let t1 = t0.elapsed().as_secs_f64();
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
    let mut slots: Vec<[u8; 2]> = fine.dist.iter().zip(&fine.mat).map(|(&d, &m)| [q8(d / band * 0.5 + 0.5), pal(m)]).collect();
    for cb in 0..cnb[0] * cnb[1] * cnb[2] {
        let o = [cb % cnb[0], (cb / cnb[0]) % cnb[1], cb / (cnb[0] * cnb[1])].map(|b| b * B);
        for l in 0..S3 {
            let i = (o[0] + l % S) + cdims[0] * ((o[1] + (l / S) % S) + cdims[1] * (o[2] + l / (S * S)));
            slots.push([q8(coarse.dist[i].abs() / crange), pal(coarse.mat[i])]);
        }
    }
    let n_fine = fine.dist.len() / S3;
    if t0.elapsed().as_secs_f64() > 10.0 {
        println!(
            "field {}: h {h:.3} m, {:?} bricks, {n_fine} stored, {} coarse; bake {t1:.1} s, quantise {:.1} s",
            src.name,
            nb,
            slots.len() / S3 - n_fine,
            t0.elapsed().as_secs_f64() - t1
        );
    }
    let ctr = (mn + mx) * 0.5;
    let rad = src.indices.iter().flatten().map(|&i| (src.positions[i as usize] - ctr).length()).fold(0.0, f32::max);
    Some(FieldBuild {
        f: Field {
            name: src.name.clone(),
            min,
            h,
            dims,
            lo: min,
            hi: min + ext,
            ctr,
            rad,
            band,
            table: 0,
            pal: 0,
            hc,
            cdims,
            crange,
            cslot: n_fine,
        },
        table: fine.table,
        slots,
        palette,
    })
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
