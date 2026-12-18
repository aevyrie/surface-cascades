//! CPU signed-distance bake for triangle meshes (parallel with rayon):
//!   1. Bin triangles into 8³-voxel bricks (AABB expanded by the seed band, culled by brick-vs-plane distance).
//!   2. Seed pass (parallel over bricks): every voxel within BAND·h of a triangle gets its exact nearest triangle
//!      (of equally near ones, a triangle whose solid contains the voxel: coincident faces of touching solids).
//!   3. 3D jump flooding of seed voxel coordinates (steps N/2 … 1, plus one extra step of 1).
//!   4. Exact distance to the propagated triangle, signed by the side of its plane ("local side").
//!   5. Robust sign: voxels with |d| < 0.55h are surface voxels and keep the local side; all others are split into
//!      6-connected components by flood fill, and each component gets one sign by majority vote of local sides
//!      (components containing an `outside` point are forced positive; with `seen` boxes, empty components that
//!      reach none of them are solid: no probe or camera looks into them, and rays that start there stop at once).
//! Grid: `make_grid`; voxel centres at min + (i + .5)·h.

use crate::mesh::TriMesh;
use bevy::math::Vec3;
use rayon::prelude::*;

const B: usize = 8;
const BAND: f32 = 0.9;
const SURF: f32 = 0.55;

pub struct Volume {
    pub min: Vec3,
    pub h: f32,
    pub dims: [usize; 3],
    /// signed distance per voxel, x + nx*(y + ny*z)
    pub dist: Vec<f32>,
    /// material index per voxel (nearest triangle's)
    pub mat: Vec<u16>,
}

impl Volume {
    pub fn ext(&self) -> Vec3 {
        Vec3::new(self.dims[0] as f32, self.dims[1] as f32, self.dims[2] as f32) * self.h
    }
    fn at(&self, x: usize, y: usize, z: usize) -> f32 {
        self.dist[x + self.dims[0] * (y + self.dims[1] * z)]
    }
    /// Trilinear sample (same as the GPU's linear filtering); outside the voxel-centre box a Lipschitz bound.
    pub fn sample(&self, p: Vec3) -> f32 {
        let lo = self.min + 0.5 * self.h;
        let hi = self.min + self.ext() - 0.5 * self.h;
        let q = p.clamp(lo, hi);
        let g = (q - lo) / self.h;
        let i = g.floor();
        let f = g - i;
        let [nx, ny, nz] = self.dims;
        let (x0, y0, z0) = (i.x as usize, i.y as usize, i.z as usize);
        let (x1, y1, z1) = ((x0 + 1).min(nx - 1), (y0 + 1).min(ny - 1), (z0 + 1).min(nz - 1));
        let l = |a: f32, b: f32, t: f32| a + (b - a) * t;
        let d = l(
            l(l(self.at(x0, y0, z0), self.at(x1, y0, z0), f.x), l(self.at(x0, y1, z0), self.at(x1, y1, z0), f.x), f.y),
            l(l(self.at(x0, y0, z1), self.at(x1, y0, z1), f.x), l(self.at(x0, y1, z1), self.at(x1, y1, z1), f.x), f.y),
            f.z,
        );
        let o = (p - q).length();
        // outside the voxel-centre box: Lipschitz bound; solid at the volume edge stays solid
        if o <= 0.0 { d } else if d < 0.0 { d - o } else { o.max(d - o) }
    }
}

/// Closest point on triangle abc to p (Ericson, Real-Time Collision Detection 5.1.5).
pub(crate) fn closest_on_tri(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3));
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let denom = 1.0 / (va + vb + vc);
    a + ab * (vb * denom) + ac * (vc * denom)
}

struct Tri {
    a: Vec3,
    b: Vec3,
    c: Vec3,
    n: Vec3,
    mat: u16,
}

/// Bake `mesh` over the box [lo, hi] (+2 voxel margin) with `res` voxels along the longest axis.
/// Grid: h = longest/res (grown until ≤ 1023 voxels per axis), ceil(size/h) + 4
/// voxels per axis, centred on the bounds. Returns (min corner, h, dims); voxel centres at min + (i + .5)·h.
/// `voxel` (m) takes precedence over `res` (voxels along the longest axis).
pub fn make_grid(lo: Vec3, size: Vec3, res: u32, voxel: Option<f32>) -> (Vec3, f32, [usize; 3]) {
    let mut h = voxel.unwrap_or(size.max_element() / res as f32);
    let dims_for = |h: f32| [(size.x / h).ceil() as usize + 4, (size.y / h).ceil() as usize + 4, (size.z / h).ceil() as usize + 4];
    // at most 1023 voxels per axis and 2^25 in all (128 MB of f32 distances)
    while dims_for(h).into_iter().max().unwrap() > 1023 || dims_for(h).into_iter().product::<usize>() > 1 << 25 {
        h *= 1.05;
    }
    let dims = dims_for(h);
    let min = lo - (Vec3::new(dims[0] as f32, dims[1] as f32, dims[2] as f32) * h - size) * 0.5;
    (min, h, dims)
}

pub fn bake(mesh: &TriMesh, lo: Vec3, hi: Vec3, res: u32, outside: &[Vec3], seen: &[(Vec3, Vec3)]) -> Volume {
    let (min, h, dims) = make_grid(lo, hi - lo, res, None);
    let opts = BakeOpts { outside, seen, ..Default::default() };
    bake_grid(&mesh.positions, &mesh.indices, &mesh.tri_mat, min, h, dims, &opts)
}

/// Options of `bake_grid`.
#[derive(Default)]
pub struct BakeOpts<'a> {
    /// points known to be in empty space (their components are forced positive)
    pub outside: &'a [Vec3],
    /// boxes (min, max) where the space is seen (the scene's probe volumes); empty = all of it
    pub seen: &'a [(Vec3, Vec3)],
    /// the frame `seen` is given in, from the grid's: world-from-local rotation and translation (None: the same)
    pub seen_xf: Option<(bevy::math::Mat3, Vec3)>,
    /// optional (x, y, z voxel) -> +1 / -1 / 0: a globally consistent sign (e.g. a coarse bake of the whole mesh)
    /// that overrides a component's local majority when it is confident (per-mesh field chunks)
    pub sign_hint: Option<&'a (dyn Fn(usize, usize, usize) -> i8 + Sync)>,
    /// m: the flood fill's surface band is at least this wide (closes modelling gaps up to ~2·surf_min)
    pub surf_min: f32,
    /// no log line (per-mesh field bakes run hundreds of small bakes)
    pub quiet: bool,
}

/// Bake triangles onto the grid with voxel centres at min + (i + .5)·h.
pub fn bake_grid(
    positions: &[Vec3],
    indices: &[[u32; 3]],
    tri_mat: &[u16],
    min: Vec3,
    h: f32,
    dims: [usize; 3],
    opts: &BakeOpts,
) -> Volume {
    let t0 = bevy::platform::time::Instant::now();
    let outside = opts.outside;
    let [nx, ny, nz] = dims;
    let n = nx * ny * nz;
    let vox = |x: usize, y: usize, z: usize| min + (Vec3::new(x as f32, y as f32, z as f32) + 0.5) * h;

    let tris: Vec<Tri> = indices
        .iter()
        .zip(tri_mat)
        .filter_map(|(t, &mat)| {
            let (a, b, c) = (positions[t[0] as usize], positions[t[1] as usize], positions[t[2] as usize]);
            let nn = (b - a).cross(c - a);
            (nn.length_squared() > 1e-16).then(|| Tri { a, b, c, n: nn.normalize(), mat })
        })
        .collect();

    // 1. bin into bricks
    let bd = [nx.div_ceil(B), ny.div_ceil(B), nz.div_ceil(B)];
    let mut bricks: Vec<Vec<u32>> = vec![Vec::new(); bd[0] * bd[1] * bd[2]];
    let band = BAND * h;
    let tie_eps = 1e-4 * h;
    let brick_r = (B as f32 * h) * 0.5 * 3f32.sqrt();
    for (ti, t) in tris.iter().enumerate() {
        let tlo = t.a.min(t.b).min(t.c) - band;
        let thi = t.a.max(t.b).max(t.c) + band;
        let v0 = ((tlo - min) / h - 0.5).ceil().max(Vec3::ZERO);
        let v1 = ((thi - min) / h - 0.5).floor();
        if v1.x < 0.0 || v1.y < 0.0 || v1.z < 0.0 {
            continue;
        }
        let (b0, b1) = (v0.as_uvec3() / B as u32, v1.as_uvec3().min(bevy::math::UVec3::new(nx as u32 - 1, ny as u32 - 1, nz as u32 - 1)) / B as u32);
        for bz in b0.z..=b1.z {
            for by in b0.y..=b1.y {
                for bx in b0.x..=b1.x {
                    let c = min + (Vec3::new(bx as f32, by as f32, bz as f32) + 0.5) * (B as f32 * h);
                    if (c - t.a).dot(t.n).abs() > brick_r + band {
                        continue;
                    }
                    bricks[bx as usize + bd[0] * (by as usize + bd[1] * bz as usize)].push(ti as u32);
                }
            }
        }
    }
    let t_bin = t0.elapsed();

    // 2. seed pass
    let seeds: Vec<Vec<(usize, u32, Vec3)>> = bricks
        .par_iter()
        .enumerate()
        .map(|(bi, list)| {
            if list.is_empty() {
                return vec![];
            }
            let (bx, by, bz) = (bi % bd[0], (bi / bd[0]) % bd[1], bi / (bd[0] * bd[1]));
            let (x0, y0, z0) = (bx * B, by * B, bz * B);
            let (x1, y1, z1) = ((x0 + B).min(nx), (y0 + B).min(ny), (z0 + B).min(nz));
            let mut best = vec![(f32::INFINITY, u32::MAX, Vec3::ZERO); B * B * B];
            for &ti in list {
                let t = &tris[ti as usize];
                let tlo = t.a.min(t.b).min(t.c) - band;
                let thi = t.a.max(t.b).max(t.c) + band;
                let v0 = ((tlo - min) / h - 0.5).ceil().max(Vec3::ZERO).as_uvec3();
                let v1 = ((thi - min) / h - 0.5).floor().max(Vec3::ZERO).as_uvec3();
                for z in (v0.z as usize).max(z0)..=(v1.z as usize).min(z1 - 1) {
                    for y in (v0.y as usize).max(y0)..=(v1.y as usize).min(y1 - 1) {
                        for x in (v0.x as usize).max(x0)..=(v1.x as usize).min(x1 - 1) {
                            let p = vox(x, y, z);
                            let cp = closest_on_tri(p, t.a, t.b, t.c);
                            let d = (p - cp).length();
                            let l = (x - x0) + B * ((y - y0) + B * (z - z0));
                            // equally near faces (coincident faces of touching solids, e.g. a block standing on a
                            // floor): the one whose solid contains p, since p is solid if inside any of them
                            let tie = (d - best[l].0).abs() <= tie_eps;
                            if d < band && (d < best[l].0 - tie_eps || (tie && (p - cp).dot(t.n) < 0.0)) {
                                best[l] = (d, ti, cp);
                            }
                        }
                    }
                }
            }
            best.iter()
                .enumerate()
                .filter(|(_, b)| b.1 != u32::MAX)
                .map(|(l, b)| {
                    let (x, y, z) = (x0 + l % B, y0 + (l / B) % B, z0 + l / (B * B));
                    (x + nx * (y + ny * z), b.1, b.2)
                })
                .collect()
        })
        .collect();
    let mut tri_of = vec![u32::MAX; n];
    let mut cp = vec![Vec3::splat(f32::INFINITY); n];
    let mut nseed = 0;
    for s in seeds.into_iter().flatten() {
        tri_of[s.0] = s.1;
        cp[s.0] = s.2;
        nseed += 1;
    }
    let t_seed = t0.elapsed();

    // 3. 3D jump flooding over seed VOXELS: each voxel ends up with the nearest seed voxel
    //    (integer voxel distance), whose triangle then gives the distance and local side.
    let mut jf: Vec<i32> = (0..n).map(|i| if tri_of[i] != u32::MAX { i as i32 } else { -1 }).collect();
    let mut jf2 = vec![-1i32; n];
    let maxd = nx.max(ny).max(nz);
    let mut steps = vec![];
    let mut st = 1usize << ((maxd as f32).log2().ceil() as u32).saturating_sub(1);
    while st >= 1 {
        steps.push(st);
        st >>= 1;
    }
    steps.push(1);
    let coords = |i: usize| ((i % nx) as i64, ((i / nx) % ny) as i64, (i / (nx * ny)) as i64);
    for &step in &steps {
        let src = &jf;
        jf2.par_iter_mut().enumerate().for_each(|(i, out)| {
            let (x, y, z) = coords(i);
            let (mut best, mut bd) = (-1i32, i64::MAX);
            let s = step as i64;
            for dz in -1..=1i64 {
                let zz = z + dz * s;
                if zz < 0 || zz >= nz as i64 { continue; }
                for dy in -1..=1i64 {
                    let yy = y + dy * s;
                    if yy < 0 || yy >= ny as i64 { continue; }
                    for dx in -1..=1i64 {
                        let xx = x + dx * s;
                        if xx < 0 || xx >= nx as i64 { continue; }
                        let sd = src[xx as usize + nx * (yy as usize + ny * zz as usize)];
                        if sd < 0 { continue; }
                        let (sx, sy, sz) = coords(sd as usize);
                        let d = (sx - x).pow(2) + (sy - y).pow(2) + (sz - z).pow(2);
                        if d < bd { bd = d; best = sd; }
                    }
                }
            }
            *out = best;
        });
        std::mem::swap(&mut jf, &mut jf2);
    }
    drop(jf2);
    drop(cp);
    let seed_tri = tri_of;
    let tri_of: Vec<u32> = jf.iter().map(|&s| if s < 0 { u32::MAX } else { seed_tri[s as usize] }).collect();
    drop(seed_tri);
    drop(jf);
    let t_prop = t0.elapsed();

    // 4. exact distance to the propagated triangle, local side sign
    let mut dist = vec![0f32; n];
    let mut mat = vec![0u16; n];
    dist.par_iter_mut().zip(mat.par_iter_mut()).enumerate().for_each(|(i, (d, m))| {
        let ti = tri_of[i];
        if ti == u32::MAX {
            *d = 1e3;
            return;
        }
        let t = &tris[ti as usize];
        let p = vox(i % nx, (i / nx) % ny, i / (nx * ny));
        let c = closest_on_tri(p, t.a, t.b, t.c);
        let u = (p - c).length();
        *d = if (p - c).dot(t.n) >= 0.0 { u } else { -u };
        *m = t.mat;
    });
    let tri_dbg = if std::env::var("SDF_COLUMN").is_ok() { tri_of.clone() } else { vec![] };
    drop(tri_of);

    // 5. robust sign by component vote
    let surf = (SURF * h).max(opts.surf_min);
    let mut label = vec![-1i32; n];
    let mut votes: Vec<(u64, u64, bool)> = vec![];
    let mut hints: Vec<(u64, u64)> = vec![];
    let mut seen_c: Vec<bool> = vec![];
    let mut queue: Vec<usize> = Vec::new();
    for s0 in 0..n {
        if label[s0] >= 0 || dist[s0].abs() < surf {
            continue;
        }
        let c = votes.len() as i32;
        let (mut pos, mut neg, mut hp, mut hn) = (0u64, 0u64, 0u64, 0u64);
        let mut seen = opts.seen.is_empty();
        label[s0] = c;
        queue.clear();
        queue.push(s0);
        let mut qh = 0;
        while qh < queue.len() {
            let i = queue[qh];
            qh += 1;
            if dist[i] >= 0.0 { pos += 1 } else { neg += 1 }
            let (x, y, z) = (i % nx, (i / nx) % ny, i / (nx * ny));
            if !seen && dist[i] >= 0.0 {
                let p = match opts.seen_xf { Some((r, t)) => r * vox(x, y, z) + t, None => vox(x, y, z) };
                seen = opts.seen.iter().any(|(a, b)| p.cmpge(*a).all() && p.cmple(*b).all());
            }
            if let (Some(hint), 0) = (opts.sign_hint, i & 3) {
                // every 4th voxel
                match hint(x, y, z) {
                    s if s > 0 => hp += 4,
                    s if s < 0 => hn += 4,
                    _ => {}
                }
            }
            let mut push = |j: usize| {
                if label[j] < 0 && dist[j].abs() >= surf {
                    label[j] = c;
                    queue.push(j);
                }
            };
            if x > 0 { push(i - 1) }
            if x + 1 < nx { push(i + 1) }
            if y > 0 { push(i - nx) }
            if y + 1 < ny { push(i + nx) }
            if z > 0 { push(i - nx * ny) }
            if z + 1 < nz { push(i + nx * ny) }
        }
        votes.push((pos, neg, false));
        hints.push((hp, hn));
        seen_c.push(seen);
    }
    for q in outside {
        let v = ((*q - min) / h).floor();
        if v.x < 0.0 || v.y < 0.0 || v.z < 0.0 || v.x >= nx as f32 || v.y >= ny as f32 || v.z >= nz as f32 {
            continue;
        }
        let l = label[v.x as usize + nx * (v.y as usize + ny * v.z as usize)];
        if l >= 0 {
            votes[l as usize].2 = true;
        }
    }
    if std::env::var("SDF_DEBUG").is_ok() {
        let mut idx: Vec<usize> = (0..votes.len()).collect();
        idx.sort_by_key(|&c| std::cmp::Reverse(votes[c].0 + votes[c].1));
        for &c in idx.iter().take(12) {
            let first = label.iter().position(|&l| l == c as i32).unwrap();
            println!("component {c}: pos {} neg {} forced {} first voxel {:?}", votes[c].0, votes[c].1, votes[c].2,
                vox(first % nx, (first / nx) % ny, first / (nx * ny)));
        }
        if let Ok(ps) = std::env::var("SDF_PROBE") {
            for q in ps.split(';') {
                let v: Vec<f32> = q.split(',').filter_map(|x| x.trim().parse().ok()).collect();
                let g = ((Vec3::new(v[0], v[1], v[2]) - min) / h).floor();
                let i = g.x as usize + nx * (g.y as usize + ny * g.z as usize);
                let l = label[i];
                println!("probe {q}: d {:.3} label {l} votes {:?}", dist[i], if l >= 0 { Some(votes[l as usize]) } else { None });
            }
        }
        let big = idx[0] as i32;
        let mut hy = vec![(0u32, 0u32); ny];
        let (mut bxmin, mut bxmax) = (Vec3::splat(1e9), Vec3::splat(-1e9));
        for i in 0..n {
            if label[i] == big {
                let y = (i / nx) % ny;
                if dist[i] >= 0.0 { hy[y].0 += 1 } else { hy[y].1 += 1 }
                let p = vox(i % nx, y, i / (nx * ny));
                bxmin = bxmin.min(p);
                bxmax = bxmax.max(p);
            }
        }
        println!("largest component bbox {bxmin:?} .. {bxmax:?}");
        for (y, c) in hy.iter().enumerate().step_by(6) {
            println!("  y {:.2}: pos {} neg {}", min.y + (y as f32 + 0.5) * h, c.0, c.1);
        }
        if let Ok(c) = std::env::var("SDF_COLUMN") {
            let v: Vec<f32> = c.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            let g = ((Vec3::new(v[0], 0.0, v[1]) - min) / h).floor();
            for y in 0..ny {
                let i = g.x as usize + nx * (y + ny * g.z as usize);
                let yy = min.y + (y as f32 + 0.5) * h;
                if (2.6..4.2).contains(&yy) {
                    let t = tri_dbg.get(i).copied().unwrap_or(u32::MAX);
                    println!("  y {yy:.3}: d {:+.3} label {} tri {t} n {:?}", dist[i], label[i], tris.get(t as usize).map(|t| t.n));
                }
            }
        }
        if let Ok(c) = std::env::var("SDF_LEAK") {
            // BFS inside the start voxel's component to the nearest voxel with local d > 3h; report the path's
            // narrowest point (smallest |d|) = where the component squeezes through the surface band.
            let v: Vec<f32> = c.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            let g = ((Vec3::new(v[0], v[1], v[2]) - min) / h).floor();
            let s0 = g.x as usize + nx * (g.y as usize + ny * g.z as usize);
            let lab = label[s0];
            let mut par = std::collections::HashMap::new();
            par.insert(s0, s0);
            let mut q = std::collections::VecDeque::from([s0]);
            let mut end = None;
            while let Some(i) = q.pop_front() {
                if dist[i] > 3.0 * h { end = Some(i); break; }
                let (x, y, z) = (i % nx, (i / nx) % ny, i / (nx * ny));
                let mut nb = vec![];
                if x > 0 { nb.push(i - 1) } if x + 1 < nx { nb.push(i + 1) }
                if y > 0 { nb.push(i - nx) } if y + 1 < ny { nb.push(i + nx) }
                if z > 0 { nb.push(i - nx * ny) } if z + 1 < nz { nb.push(i + nx * ny) }
                for j in nb { if label[j] == lab && !par.contains_key(&j) { par.insert(j, i); q.push_back(j); } }
            }
            if let Some(mut i) = end {
                let mut path = vec![i];
                while par[&i] != i { i = par[&i]; path.push(i); }
                println!("leak path: {} voxels", path.len());
                for &i in path.iter().rev().step_by((path.len() / 25).max(1)) {
                    println!("   {:?} d {:+.3}", vox(i % nx, (i / nx) % ny, i / (nx * ny)), dist[i]);
                }
            } else { println!("no leak found"); }
        }
        let negs = dist.iter().filter(|d| **d < 0.0).count();
        println!("pre-vote negative voxels: {negs} of {n}");
    }
    let mut flipped = 0usize;
    for i in 0..n {
        let l = label[i];
        if l < 0 {
            continue;
        }
        let v = votes[l as usize];
        let (hp, hn) = hints[l as usize];
        let hv = hp + hn;
        let s = if v.2 {
            1.0
        } else if !seen_c[l as usize] {
            -1.0
        } else if hv as f64 >= 8f64.max(0.05 * (v.0 + v.1) as f64) {
            if hp >= hn { 1.0 } else { -1.0 }
        } else if v.0 >= v.1 {
            1.0
        } else {
            -1.0
        };
        let d = dist[i].abs() * s;
        if (d < 0.0) != (dist[i] < 0.0) {
            flipped += 1;
        }
        dist[i] = d;
    }
    if !opts.quiet {
    println!(
        "SDF bake: {}x{}x{} voxels (h = {:.3} m), {} tris, {} seeds, {} components, {} flipped; \
         bin {:.0} ms, seed {:.0} ms, propagate {:.0} ms, total {:.0} ms",
        nx,
        ny,
        nz,
        h,
        tris.len(),
        nseed,
        votes.len(),
        flipped,
        t_bin.as_secs_f64() * 1e3,
        (t_seed - t_bin).as_secs_f64() * 1e3,
        (t_prop - t_seed).as_secs_f64() * 1e3,
        t0.elapsed().as_secs_f64() * 1e3
    );
    }
    let vol = Volume { min, h, dims, dist, mat };
    // debug slices of the logged (scene) bake, not of the quiet per-mesh field bakes
    if let (false, Ok(ys)) = (opts.quiet, std::env::var("SDF_SLICES")) {
        for y in ys.split(',').filter_map(|v| v.trim().parse::<f32>().ok()) {
            vol.dump_slice_y(y);
        }
    }
    vol
}

impl Volume {
    /// Debug: write a horizontal slice at height y to shots/slice_y<y>.ppm (voxels, no interpolation).
    /// Outside = warm with distance bands, inside = blue, |d| < 0.55 h = black.
    pub fn dump_slice_y(&self, y: f32) {
        let [nx, ny, nz] = self.dims;
        let iy = (((y - self.min.y) / self.h - 0.5).round() as isize).clamp(0, ny as isize - 1) as usize;
        let mut img = format!("P6\n{nx} {nz}\n255\n").into_bytes();
        for z in 0..nz {
            for x in 0..nx {
                let d = self.at(x, iy, z);
                let band = ((d.abs() / self.h).fract() * 60.0) as u8;
                let px = if d.abs() < 0.55 * self.h { [0, 0, 0] } else if d > 0.0 { [255 - band, 230 - band, 190] } else { [40, 70, 200 - band] };
                img.extend_from_slice(&px);
            }
        }
        let path = format!("shots/slice_y{y:.2}.ppm");
        std::fs::write(&path, img).expect("write slice");
        println!("wrote {path} (voxel row {iy})");
    }
}
