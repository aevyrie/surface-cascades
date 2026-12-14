//! Per-mesh signed distance fields (sparse bricks) + instances. Used by the
//! clipmap SDF mode (clipmap.rs) and for mesh movers in every mesh mode.
//!
//! Field = SDF of one triangle set in its own LOCAL frame, sampled on a vertex-centred lattice min + i·h, cut into
//! bricks of BR = 7 intervals (8³ samples, faces shared with the neighbour brick, so trilinear filtering inside one
//! brick is seamless). Only "band" bricks (some sample with |d| < KEEP·h) are stored; every other brick keeps one
//! conservative constant sign·(min|d| − 0.87h). Outside the field box the value is max(o, |d(q)| − o).
//! A mover's field (single bake) reaches REACH past its mesh, and its far bricks, and samples past the encoded range,
//! take the larger of that bound and the corner lattice (trilinear |d|), as the CPU sample does: soft shadows and
//! cones read distances well off the surface, where a per-brick constant would be a 7-voxel step.
//! Baking: bake.rs (dense, local frame; sign by flood fill), compressed into bricks. Meshes larger than NBMAX bricks
//! along an axis bake in chunks of ≤ NBMAX³ bricks with a MARGIN-brick triangle apron, plus one coarse bake of the
//! whole mesh (~224 cells along its longest axis) for a globally consistent sign hint and the CPU far field.
//! CPU far field: exact distances at brick corners, (nb+1)³ per field. GPU: RG8 brick pool (3D texture, r =
//! distance unorm over ±ENC·h, g = local material index) + one storage buffer of vec4 (instances: 4 per instance =
//! local-from-world rows + (field); fields: 3 = (min, h), (nb, ind offset), (mat base, ENC·h); material map 4 ids
//! per vec4; indirection 2 entries per vec4 = (brick or -1, constant)).

use bevy::math::{Mat3, Mat4, Vec3};
use rayon::prelude::*;
use std::sync::OnceLock;

use crate::bake::{bake_grid, BakeOpts};

pub const BR: usize = 7;
const ENC: f32 = 8.0;
const KEEP: f32 = 3.0;
const NBMAX: usize = 24;
const MARGIN: usize = 1;
/// A mover's field is read within REACH of its bounding sphere (fields.wgsl sdf_mesh_movers; farther, the distance
/// to that sphere): its box extends REACH past the mesh, so every read is inside the lattice.
pub const REACH: f32 = 0.25;
pub const PX: usize = 64;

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

pub struct Field {
    pub name: String,
    pub min: Vec3,
    pub h: f32,
    pub nb: [usize; 3],
    pub ext: Vec3,
    pub lo: Vec3,
    pub hi: Vec3,
    pub ind_off: usize,
    pub c_off: usize,
    pub mat_base: usize,
    pub bricks: usize,
    pub chunks: usize,
    /// single bake (a mover): its far bricks interpolate the corner lattice on the GPU too
    pub single: bool,
    /// bounding sphere of the triangles (local frame): centre, radius
    pub ctr: Vec3,
    pub rad: f32,
}

/// A field built on its own (in parallel with others), appended to the library afterwards.
struct FieldBuild {
    f: Field,
    /// (brick index local to this build or -1, constant)
    ind: Vec<(i32, f32)>,
    corners: Vec<f32>,
    pool_g: Vec<u8>,
    pool_c: Vec<i16>,
    mats: Vec<u16>,
    dense: usize,
    bakes: usize,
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
    ind: Vec<(i32, f32)>,
    pool_g: Vec<u8>,
    pool_c: Vec<i16>,
    corners: Vec<f32>,
    mat_map: Vec<u16>,
    pub n_bricks: usize,
    pub dense_voxels: usize,
    pub bakes: usize,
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
    /// Bake fields for `srcs` (in parallel) and append them; returns their indices.
    /// Per source: (mesh, voxel h, outside points in its local frame, single = grow h instead of chunking).
    pub fn add_meshes(&mut self, srcs: Vec<(MeshSrc, f32, Vec<Vec3>, bool)>) -> Vec<usize> {
        let builds: Vec<Option<FieldBuild>> = srcs.into_par_iter().map(|(s, h, out, single)| build_field(&s, h, &out, single)).collect();
        builds
            .into_iter()
            .map(|b| match b {
                Some(b) => self.push(b),
                None => usize::MAX,
            })
            .collect()
    }

    fn push(&mut self, b: FieldBuild) -> usize {
        let mut f = b.f;
        let boff = self.n_bricks as i32;
        f.ind_off = self.ind.len();
        f.c_off = self.corners.len();
        f.mat_base = self.mat_map.len();
        self.ind.extend(b.ind.iter().map(|&(bi, c)| if bi >= 0 { (bi + boff, c) } else { (-1, c) }));
        self.corners.extend_from_slice(&b.corners);
        self.pool_g.extend_from_slice(&b.pool_g);
        self.pool_c.extend_from_slice(&b.pool_c);
        self.mat_map.extend_from_slice(if b.mats.is_empty() { &[0] } else { &b.mats });
        self.n_bricks += f.bricks;
        self.dense_voxels += b.dense;
        self.bakes += b.bakes;
        self.fields.push(f);
        self.fields.len() - 1
    }

    pub fn add_instance(&mut self, field: usize, r: Mat3, t: Vec3, dynamic: bool) -> usize {
        let f = &self.fields[field];
        let (box_min, box_max) = world_box(r, t, f.lo, f.hi);
        self.instances.push(Instance { field, r, t, inv: inv_rigid(r, t), box_min, box_max, dynamic });
        self.instances.len() - 1
    }

    pub fn set_pose(&mut self, i: usize, r: Mat3, t: Vec3) {
        let f = &self.fields[self.instances[i].field];
        let (box_min, box_max) = world_box(r, t, f.lo, f.hi);
        let inst = &mut self.instances[i];
        inst.r = r;
        inst.t = t;
        inst.inv = inv_rigid(r, t);
        inst.box_min = box_min;
        inst.box_max = box_max;
    }

    /// CPU sample of field f at local q: as the WGSL field_d, but from the Int16 copy and with the corner lattice
    /// (trilinear, sign of the brick) instead of the per-brick constant in far bricks.
    pub fn sample(&self, fi: usize, q: Vec3) -> f32 {
        let f = &self.fields[fi];
        let h = f.h;
        let l0 = q - f.min;
        let l = l0.clamp(Vec3::ZERO, f.ext);
        let o2 = (l0 - l).length_squared();
        let g = l / h;
        let nb = f.nb;
        let bx = ((g.x / BR as f32) as usize).min(nb[0] - 1);
        let by = ((g.y / BR as f32) as usize).min(nb[1] - 1);
        let bz = ((g.z / BR as f32) as usize).min(nb[2] - 1);
        let (bi, k) = self.ind[f.ind_off + bx + nb[0] * (by + nb[1] * bz)];
        let d = if bi < 0 {
            let n0 = nb[0] + 1;
            let n01 = n0 * (nb[1] + 1);
            let c = f.c_off + bx + n0 * by + n01 * bz;
            let (tx, ty, tz) = (g.x / BR as f32 - bx as f32, g.y / BR as f32 - by as f32, g.z / BR as f32 - bz as f32);
            let v = |o: usize| self.corners[c + o].abs();
            let c00 = v(0) + (v(1) - v(0)) * tx;
            let c10 = v(n0) + (v(n0 + 1) - v(n0)) * tx;
            let c01 = v(n01) + (v(n01 + 1) - v(n01)) * tx;
            let c11 = v(n01 + n0) + (v(n01 + n0 + 1) - v(n01 + n0)) * tx;
            let c0 = c00 + (c10 - c00) * ty;
            let c1 = c01 + (c11 - c01) * ty;
            k.signum() * k.abs().max(c0 + (c1 - c0) * tz)
        } else {
            let (fx, fy, fz) = (g.x - (BR * bx) as f32, g.y - (BR * by) as f32, g.z - (BR * bz) as f32);
            let (ix, iy, iz) = ((fx as usize).min(6), (fy as usize).min(6), (fz as usize).min(6));
            let (tx, ty, tz) = (fx - ix as f32, fy - iy as f32, fz - iz as f32);
            let a = &self.pool_c;
            let i0 = bi as usize * 512 + ix + 8 * iy + 64 * iz;
            let v = |o: usize| a[i0 + o] as f32;
            let c00 = v(0) + (v(1) - v(0)) * tx;
            let c10 = v(8) + (v(9) - v(8)) * tx;
            let c01 = v(64) + (v(65) - v(64)) * tx;
            let c11 = v(72) + (v(73) - v(72)) * tx;
            let c0 = c00 + (c10 - c00) * ty;
            let c1 = c01 + (c11 - c01) * ty;
            (c0 + (c1 - c0) * tz) * h / 256.0
        };
        if o2 > 0.0 {
            let o = o2.sqrt();
            return o.max(d.abs() - o);
        }
        d
    }

    pub fn inst_value(&self, i: usize, p: Vec3) -> f32 {
        let m = &self.instances[i].inv;
        let q = Vec3::new(
            m[0][0] * p.x + m[0][1] * p.y + m[0][2] * p.z + m[0][3],
            m[1][0] * p.x + m[1][1] * p.y + m[1][2] * p.z + m[1][3],
            m[2][0] * p.x + m[2][1] * p.y + m[2][2] * p.z + m[2][3],
        );
        self.sample(self.instances[i].field, q)
    }

    /// GPU data: (pool texture bytes RG8, pool dims in texels, PY, data vec4s, offsets [inst, field, mat, ind]).
    pub fn gpu_data(&self) -> FieldGpuData {
        let n = self.n_bricks.max(1);
        let py = n.div_ceil(PX).min(64);
        let pz = n.div_ceil(PX * py);
        let dims = [PX * 8, py * 8, pz * 8];
        let mut pool = vec![0u8; dims[0] * dims[1] * dims[2] * 2];
        let (sx, sxy) = (dims[0] * 2, dims[0] * dims[1] * 2);
        for b in 0..self.n_bricks {
            let (bx, byy, bz) = (b % PX, (b / PX) % py, b / (PX * py));
            let src = b * 1024;
            for k in 0..8 {
                for j in 0..8 {
                    let d = (bz * 8 + k) * sxy + (byy * 8 + j) * sx + bx * 16;
                    pool[d..d + 16].copy_from_slice(&self.pool_g[src + 16 * (j + 8 * k)..src + 16 * (j + 8 * k) + 16]);
                }
            }
        }
        let inst_off = 0;
        let field_off = inst_off + 4 * self.instances.len().max(1);
        let mat_off = field_off + 3 * self.fields.len().max(1);
        let ind_off = mat_off + self.mat_map.len().div_ceil(4).max(1);
        let c_gpu_off = ind_off + self.ind.len().div_ceil(2).max(1);
        // corner lattices of single-bake fields (movers), 4 per vec4: (field, first corner)
        let mut c_gpu = vec![-1i32; self.fields.len()];
        let mut nc = 0;
        for (i, f) in self.fields.iter().enumerate().filter(|(_, f)| f.single) {
            c_gpu[i] = nc as i32;
            nc += (f.nb[0] + 1) * (f.nb[1] + 1) * (f.nb[2] + 1);
        }
        let total = c_gpu_off + nc.div_ceil(4).max(1);
        let mut data = vec![[0f32; 4]; total];
        for (i, f) in self.fields.iter().enumerate().filter(|(_, f)| f.single) {
            let n = (f.nb[0] + 1) * (f.nb[1] + 1) * (f.nb[2] + 1);
            for (k, &c) in self.corners[f.c_off..f.c_off + n].iter().enumerate() {
                let e = c_gpu[i] as usize + k;
                data[c_gpu_off + e / 4][e % 4] = c.abs();
            }
        }
        for i in 0..self.instances.len() {
            self.write_inst(&mut data, i);
        }
        for (i, f) in self.fields.iter().enumerate() {
            let o = field_off + 3 * i;
            data[o] = [f.min.x, f.min.y, f.min.z, f.h];
            data[o + 1] = [f.nb[0] as f32, f.nb[1] as f32, f.nb[2] as f32, f.ind_off as f32];
            data[o + 2] = [f.mat_base as f32, ENC * f.h, if c_gpu[i] < 0 { -1.0 } else { (4 * c_gpu_off) as f32 + c_gpu[i] as f32 }, 0.0];
        }
        for (k, &m) in self.mat_map.iter().enumerate() {
            data[mat_off + k / 4][k % 4] = m as f32;
        }
        for (e, &(b, c)) in self.ind.iter().enumerate() {
            let v = &mut data[ind_off + e / 2];
            v[2 * (e & 1)] = b as f32;
            v[2 * (e & 1) + 1] = c;
        }
        FieldGpuData { pool, dims, py, data, off: [inst_off as i32, field_off as i32, mat_off as i32, ind_off as i32] }
    }

    pub fn write_inst(&self, data: &mut [[f32; 4]], i: usize) {
        let inst = &self.instances[i];
        data[4 * i] = inst.inv[0];
        data[4 * i + 1] = inst.inv[1];
        data[4 * i + 2] = inst.inv[2];
        data[4 * i + 3] = [inst.field as f32, 0.0, 0.0, 0.0];
    }

    /// (GPU pool MB, CPU MB)
    pub fn mem_mb(&self) -> (f32, f32) {
        let mb = 1.0 / 1048576.0;
        ((self.n_bricks * 1024) as f32 * mb, (self.n_bricks * 1024 + self.corners.len() * 4 + self.ind.len() * 8) as f32 * mb)
    }
}

pub struct FieldGpuData {
    pub pool: Vec<u8>,
    pub dims: [usize; 3],
    pub py: usize,
    pub data: Vec<[f32; 4]>,
    pub off: [i32; 4],
}

/// Signed / unsigned trilinear lookups in the coarse whole-mesh bake, at brick coordinates.
struct Coarse {
    dist: Vec<f32>,
    cd: [usize; 3],
    k: f32,
}

impl Coarse {
    fn tri(&self, x: f32, y: f32, z: f32, abs: bool) -> f32 {
        let cd = self.cd;
        let gx = (x / self.k).clamp(0.0, cd[0] as f32 - 1.001);
        let gy = (y / self.k).clamp(0.0, cd[1] as f32 - 1.001);
        let gz = (z / self.k).clamp(0.0, cd[2] as f32 - 1.001);
        let (ix, iy, iz) = (gx as usize, gy as usize, gz as usize);
        let (tx, ty, tz) = (gx - ix as f32, gy - iy as f32, gz - iz as f32);
        let v = |i: usize, j: usize, l: usize| {
            let d = self.dist[(ix + i) + cd[0] * ((iy + j) + cd[1] * (iz + l))];
            if abs { d.abs() } else { d }
        };
        let c0 = (v(0, 0, 0) * (1.0 - tx) + v(1, 0, 0) * tx) * (1.0 - ty) + (v(0, 1, 0) * (1.0 - tx) + v(1, 1, 0) * tx) * ty;
        let c1 = (v(0, 0, 1) * (1.0 - tx) + v(1, 0, 1) * tx) * (1.0 - ty) + (v(0, 1, 1) * (1.0 - tx) + v(1, 1, 1) * tx) * ty;
        c0 * (1.0 - tz) + c1 * tz
    }
}

fn build_field(src: &MeshSrc, h0: f32, outside: &[Vec3], single: bool) -> Option<FieldBuild> {
    let (mn, mx) = extent(&src.positions, &src.indices);
    if !(mn.x <= mx.x) {
        return None;
    }
    let mut h = h0;
    let pad = if single { REACH } else { 0.0 };
    let nb_for = |h: f32| {
        let e = (mx - mn + 4.0 * h + Vec3::splat(2.0 * pad)) / (BR as f32 * h);
        [e.x.ceil().max(1.0) as usize, e.y.ceil().max(1.0) as usize, e.z.ceil().max(1.0) as usize]
    };
    let mut nb = nb_for(h);
    if single {
        while nb.into_iter().max().unwrap() > NBMAX {
            h *= 1.1;
            nb = nb_for(h);
        }
    }
    let bsz = BR as f32 * h;
    let nbv = Vec3::new(nb[0] as f32, nb[1] as f32, nb[2] as f32);
    let fmin = (mn + mx) * 0.5 - nbv * bsz * 0.5;
    let nc = (nb[0] + 1) * (nb[1] + 1) * (nb[2] + 1);
    let mut b = FieldBuild {
        f: Field {
            name: src.name.clone(),
            min: fmin,
            h,
            nb,
            ext: nbv * bsz,
            lo: fmin,
            hi: fmin + nbv * bsz,
            ind_off: 0,
            c_off: 0,
            mat_base: 0,
            bricks: 0,
            chunks: 1,
            single,
            ctr: (mn + mx) * 0.5,
            rad: src.indices.iter().flatten().map(|&i| (src.positions[i as usize] - (mn + mx) * 0.5).length()).fold(0.0, f32::max),
        },
        ind: vec![(-1, 0.0); nb[0] * nb[1] * nb[2]],
        corners: vec![0.0; nc],
        pool_g: vec![],
        pool_c: vec![],
        mats: vec![],
        dense: 0,
        bakes: 0,
    };
    let mut local_of = std::collections::HashMap::new();
    let ta = nb.map(|n| n.div_ceil(NBMAX));
    if ta == [1, 1, 1] {
        bake_chunk(&mut b, &mut local_of, src, None, [0; 3], nb, 0, outside, None, 0.0);
    } else {
        // coarse whole-mesh bake: far field for the CPU corner lattice and a consistent sign for the chunks
        let d = (2.0 * h).max(nb.into_iter().max().unwrap() as f32 * bsz / 224.0);
        let k = d / bsz;
        let cd = nb.map(|n| (n as f32 / k).ceil() as usize + 1);
        let opts = BakeOpts { outside, quiet: true, ..Default::default() };
        let rc = bake_grid(&src.positions, &src.indices, &src.tri_mat, fmin - d * 0.5, d, cd, &opts);
        b.bakes += 1;
        b.dense += cd[0] * cd[1] * cd[2];
        let coarse = Coarse { dist: rc.dist, cd, k };
        let tb = [0, 1, 2].map(|a| nb[a].div_ceil(ta[a]));
        let mut lists: Vec<Vec<usize>> = vec![vec![]; ta[0] * ta[1] * ta[2]];
        let reach = MARGIN as f32 * bsz + 0.5 * h;
        for (t, tri) in src.indices.iter().enumerate() {
            let v = tri.map(|i| src.positions[i as usize]);
            let lo = v[0].min(v[1]).min(v[2]);
            let hi = v[0].max(v[1]).max(v[2]);
            let r0: Vec<usize> = (0..3).map(|a| ((lo[a] - reach - fmin[a]) / (tb[a] as f32 * bsz)).floor().max(0.0) as usize).collect();
            let r1: Vec<i64> =
                (0..3).map(|a| (((hi[a] + reach - fmin[a]) / (tb[a] as f32 * bsz)).floor() as i64).min(ta[a] as i64 - 1)).collect();
            for z in r0[2] as i64..=r1[2] {
                for y in r0[1] as i64..=r1[1] {
                    for x in r0[0] as i64..=r1[0] {
                        lists[x as usize + ta[0] * (y as usize + ta[1] * z as usize)].push(t);
                    }
                }
            }
        }
        b.f.chunks = 0;
        for z in 0..ta[2] {
            for y in 0..ta[1] {
                for x in 0..ta[0] {
                    let b0 = [x * tb[0], y * tb[1], z * tb[2]];
                    let n = [0, 1, 2].map(|a| (nb[a].min(b0[a] + tb[a])).saturating_sub(b0[a]));
                    if n.contains(&0) {
                        continue;
                    }
                    let list = &lists[x + ta[0] * (y + ta[1] * z)];
                    b.f.chunks += 1;
                    if list.is_empty() {
                        empty_chunk(&mut b, b0, n, &coarse);
                        continue;
                    }
                    bake_chunk(&mut b, &mut local_of, src, Some(list), b0, n, MARGIN, outside, Some(&coarse), 0.55 * d);
                }
            }
        }
    }
    Some(b)
}

/// chunk without triangles: all bricks far, from the coarse bake (sign too)
fn empty_chunk(b: &mut FieldBuild, b0: [usize; 3], n: [usize; 3], coarse: &Coarse) {
    let nb = b.f.nb;
    let (n0, h) = (nb[0] + 1, b.f.h);
    let n01 = n0 * (nb[1] + 1);
    for z in 0..n[2] {
        for y in 0..n[1] {
            for x in 0..n[0] {
                let (gx, gy, gz) = (b0[0] + x, b0[1] + y, b0[2] + z);
                let (cx, cy, cz) = (gx as f32 + 0.5, gy as f32 + 0.5, gz as f32 + 0.5);
                let s = if coarse.tri(cx, cy, cz, false) < 0.0 { -1.0 } else { 1.0 };
                b.ind[gx + nb[0] * (gy + nb[1] * gz)] = (-1, s * (0.5 * h).max(coarse.tri(cx, cy, cz, true) - BR as f32 * h));
            }
        }
    }
    for z in 0..=n[2] {
        for y in 0..=n[1] {
            for x in 0..=n[0] {
                let (gx, gy, gz) = ((b0[0] + x) as f32, (b0[1] + y) as f32, (b0[2] + z) as f32);
                let s = if coarse.tri(gx, gy, gz, false) < 0.0 { -1.0 } else { 1.0 };
                b.corners[b0[0] + x + n0 * (b0[1] + y) + n01 * (b0[2] + z)] = s * coarse.tri(gx, gy, gz, true);
            }
        }
    }
}

/// Dense bake of bricks [b0, b0+n) (+ apron of m bricks) and compression into the field's bricks / corners.
#[allow(clippy::too_many_arguments)]
fn bake_chunk(
    b: &mut FieldBuild,
    local_of: &mut std::collections::HashMap<u16, u8>,
    src: &MeshSrc,
    list: Option<&Vec<usize>>,
    b0: [usize; 3],
    n: [usize; 3],
    m: usize,
    outside: &[Vec3],
    coarse: Option<&Coarse>,
    surf_min: f32,
) {
    let sub;
    let (pos, idx, tm) = match list {
        Some(list) => {
            let mut remap = std::collections::HashMap::new();
            let mut p = vec![];
            let mut ix = Vec::with_capacity(list.len());
            let mut t = Vec::with_capacity(list.len());
            for &k in list {
                let tri = src.indices[k].map(|i| {
                    *remap.entry(i).or_insert_with(|| {
                        p.push(src.positions[i as usize]);
                        (p.len() - 1) as u32
                    })
                });
                ix.push(tri);
                t.push(src.tri_mat[k]);
            }
            sub = (p, ix, t);
            (&sub.0[..], &sub.1[..], &sub.2[..])
        }
        None => (&src.positions[..], &src.indices[..], &src.tri_mat[..]),
    };
    let (h, nb, fmin) = (b.f.h, b.f.nb, b.f.min);
    let bsz = BR as f32 * h;
    let lo = b0.map(|v| if v > 0 { m } else { 0 });
    let hi = [0, 1, 2].map(|a| if b0[a] + n[a] < nb[a] { m } else { 0 });
    let dims = [0, 1, 2].map(|a| (n[a] + lo[a] + hi[a]) * BR + 1);
    let gmin = fmin + Vec3::new((b0[0] - lo[0]) as f32, (b0[1] - lo[1]) as f32, (b0[2] - lo[2]) as f32) * bsz - h * 0.5;
    let d_coarse = coarse.map(|c| c.k * bsz).unwrap_or(1.0);
    let hint = coarse.map(|c| {
        move |x: usize, y: usize, z: usize| -> i8 {
            let v = c.tri(
                (b0[0] - lo[0]) as f32 + x as f32 / BR as f32,
                (b0[1] - lo[1]) as f32 + y as f32 / BR as f32,
                (b0[2] - lo[2]) as f32 + z as f32 / BR as f32,
                false,
            );
            if v > 0.6 * d_coarse {
                1
            } else if v < -0.6 * d_coarse {
                -1
            } else {
                0
            }
        }
    });
    let opts = BakeOpts {
        outside,
        sign_hint: hint.as_ref().map(|f| f as &(dyn Fn(usize, usize, usize) -> i8 + Sync)),
        surf_min,
        quiet: true,
        ..Default::default()
    };
    let vol = bake_grid(pos, idx, tm, gmin, h, dims, &opts);
    b.bakes += 1;
    b.dense += dims[0] * dims[1] * dims[2];
    let (dist, mat) = (&vol.dist, &vol.mat);
    let (d0, d01) = (dims[0], dims[0] * dims[1]);
    let (n0, n01) = (nb[0] + 1, (nb[0] + 1) * (nb[1] + 1));
    let (keep, slack, enc_s, cpu_s) = (KEEP * h, 0.87 * h, 127.5 / (ENC * h), 256.0 / h);
    let (ox, oy, oz) = (BR * lo[0], BR * lo[1], BR * lo[2]);
    for z in 0..=n[2] {
        for y in 0..=n[1] {
            for x in 0..=n[0] {
                let d = dist[ox + BR * x + d0 * (oy + BR * y) + d01 * (oz + BR * z)];
                let (gx, gy, gz) = (b0[0] + x, b0[1] + y, b0[2] + z);
                b.corners[gx + n0 * gy + n01 * gz] = match coarse {
                    Some(c) => {
                        let cap = if d.abs() < keep { f32::INFINITY } else { 0f32.max(c.tri(gx as f32, gy as f32, gz as f32, true)) };
                        d.signum() * d.abs().min(cap)
                    }
                    None => d,
                };
            }
        }
    }
    for bz in 0..n[2] {
        for by in 0..n[1] {
            for bx in 0..n[0] {
                let o0 = ox + BR * bx + d0 * (oy + BR * by) + d01 * (oz + BR * bz);
                let mut mn_a = f32::INFINITY;
                for k in 0..8 {
                    for j in 0..8 {
                        let o = o0 + d0 * j + d01 * k;
                        for i in 0..8 {
                            mn_a = mn_a.min(dist[o + i].abs());
                        }
                    }
                }
                let e = (b0[0] + bx) + nb[0] * ((b0[1] + by) + nb[1] * (b0[2] + bz));
                if mn_a >= keep {
                    let mut mm = mn_a - slack;
                    if let Some(c) = coarse {
                        let cv = c.tri((b0[0] + bx) as f32 + 0.5, (b0[1] + by) as f32 + 0.5, (b0[2] + bz) as f32 + 0.5, true);
                        mm = (0.25 * h).max(mm.min(cv - 0.87 * bsz));
                    }
                    b.ind[e] = (-1, if dist[o0] < 0.0 { -mm } else { mm });
                    continue;
                }
                let bi = b.f.bricks;
                b.f.bricks += 1;
                let (gb, cb) = (b.pool_g.len(), b.pool_c.len());
                b.pool_g.resize(gb + 1024, 0);
                b.pool_c.resize(cb + 512, 0);
                for k in 0..8 {
                    for j in 0..8 {
                        for i in 0..8 {
                            let o = o0 + i + d0 * j + d01 * k;
                            let s = i + 8 * (j + 8 * k);
                            let d = dist[o];
                            let gm = mat[o] as u16;
                            let li = match local_of.get(&gm) {
                                Some(&l) => l,
                                None if b.mats.len() < 256 => {
                                    let l = b.mats.len() as u8;
                                    local_of.insert(gm, l);
                                    b.mats.push(gm);
                                    l
                                }
                                None => 255,
                            };
                            b.pool_g[gb + 2 * s] = (d * enc_s + 127.5).round().clamp(0.0, 255.0) as u8;
                            b.pool_g[gb + 2 * s + 1] = li;
                            b.pool_c[cb + s] = (d * cpu_s).round().clamp(-32767.0, 32767.0) as i16;
                        }
                    }
                }
                b.ind[e] = (bi as i32, 0.0);
            }
        }
    }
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
