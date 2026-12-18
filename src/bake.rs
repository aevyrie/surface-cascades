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

/// A brick of a narrow-band bake (`bake_sparse`) that holds no surface: every sample of it is at least the band from
/// one, outside or inside.
pub const EMPTY_OUT: u32 = u32::MAX - 1;
pub const EMPTY_IN: u32 = u32::MAX;

/// A narrow-band bake: samples min + (i + ½)·h for i = 0 ..= 8·nb along each axis, in bricks of 8³ cells. A brick is
/// stored where a triangle comes within the band of one of its 9³ samples (its 8³ and the next brick's first layer);
/// the others are wholly outside or inside.
pub struct SparseVolume {
    /// per brick (x fastest): its index among the stored bricks, or EMPTY_OUT / EMPTY_IN
    pub table: Vec<u32>,
    /// per stored brick, its 9³ samples (x fastest): signed distance (unsigned: its magnitude), clamped to the band;
    /// material
    pub dist: Vec<f32>,
    pub mat: Vec<u16>,
}

/// Bake the triangles' distance within `band_vox` voxels of them, on the samples of `SparseVolume` (bricks `nb`).
/// Distances are exact (the nearest triangle within the band); signs as `bake_grid`'s step 5, with components
/// over the stored samples and, for the empty bricks, whole bricks (their samples all lie beyond the surface band,
/// so each is connected); a component's vote counts the stored samples' local sides. The samples reach past the
/// triangles' bounds, so the component at their boundary is outside: it is empty when seen, whatever its vote (the
/// vote counts only samples near the surface, where an open shell's back faces can outnumber its front). `signed`
/// false: magnitudes only, every empty brick EMPTY_OUT.
#[allow(clippy::too_many_arguments)]
pub fn bake_sparse(positions: &[Vec3], indices: &[[u32; 3]], tri_mat: &[u16], min: Vec3, h: f32, nb: [usize; 3], band_vox: f32, opts: &BakeOpts, signed: bool) -> SparseVolume {
    const S: usize = B + 1;
    const S3: usize = S * S * S;
    let n = nb.map(|b| B * b + 1);
    let nbt = nb[0] * nb[1] * nb[2];
    let band = band_vox * h;
    let tie_eps = 1e-4 * h;
    let surf = (SURF * h).max(opts.surf_min);
    let sample = |v: [usize; 3]| min + (Vec3::new(v[0] as f32, v[1] as f32, v[2] as f32) + 0.5) * h;
    let tris: Vec<Tri> = indices
        .iter()
        .zip(tri_mat)
        .filter_map(|(t, &mat)| {
            let (a, b, c) = (positions[t[0] as usize], positions[t[1] as usize], positions[t[2] as usize]);
            let nn = (b - a).cross(c - a);
            (nn.length_squared() > 1e-16).then(|| Tri { a, b, c, n: nn.normalize(), mat })
        })
        .collect();

    // 1. bin: brick b holds samples 8b ..= 8b + 8
    let mut lists: Vec<Vec<u32>> = vec![Vec::new(); nbt];
    let brick_r = (B as f32 * h) * 0.5 * 3f32.sqrt();
    for (ti, t) in tris.iter().enumerate() {
        let tlo = t.a.min(t.b).min(t.c) - band;
        let thi = t.a.max(t.b).max(t.c) + band;
        let v0 = ((tlo - min) / h - 0.5).ceil().max(Vec3::ZERO);
        let v1 = ((thi - min) / h - 0.5).floor();
        if (0..3).any(|a| v1[a] < v0[a] || v0[a] > (n[a] - 1) as f32) {
            continue;
        }
        let b0 = [0, 1, 2].map(|a| (v0[a] as usize).saturating_sub(1) / B);
        let b1 = [0, 1, 2].map(|a| ((v1[a] as usize).min(n[a] - 1) / B).min(nb[a] - 1));
        for bz in b0[2]..=b1[2] {
            for by in b0[1]..=b1[1] {
                for bx in b0[0]..=b1[0] {
                    let c = min + (Vec3::new(bx as f32, by as f32, bz as f32) * B as f32 + (0.5 + 0.5 * B as f32)) * h;
                    if (c - t.a).dot(t.n).abs() > brick_r + band {
                        continue;
                    }
                    lists[bx + nb[0] * (by + nb[1] * bz)].push(ti as u32);
                }
            }
        }
    }

    // 2. per brick, the nearest triangle within the band of each sample (local side sign; INFINITY: none)
    let baked: Vec<Option<(Vec<f32>, Vec<u16>)>> = lists
        .par_iter()
        .enumerate()
        .map(|(bi, list)| {
            if list.is_empty() {
                return None;
            }
            let o = [bi % nb[0], (bi / nb[0]) % nb[1], bi / (nb[0] * nb[1])].map(|b| b * B);
            let mut best = vec![(f32::INFINITY, u32::MAX, Vec3::ZERO); S3];
            for &ti in list {
                let t = &tris[ti as usize];
                let tlo = t.a.min(t.b).min(t.c) - band;
                let thi = t.a.max(t.b).max(t.c) + band;
                let v0 = ((tlo - min) / h - 0.5).ceil().max(Vec3::ZERO);
                let v1 = ((thi - min) / h - 0.5).floor();
                let r = [0, 1, 2].map(|a| ((v0[a] as usize).max(o[a]), (v1[a].max(0.0) as usize).min(o[a] + B)));
                for z in r[2].0..=r[2].1 {
                    for y in r[1].0..=r[1].1 {
                        for x in r[0].0..=r[0].1 {
                            let p = sample([x, y, z]);
                            let cp = closest_on_tri(p, t.a, t.b, t.c);
                            let d = (p - cp).length();
                            let l = (x - o[0]) + S * ((y - o[1]) + S * (z - o[2]));
                            // as bake_grid: of equally near faces, the one whose solid contains p
                            let tie = (d - best[l].0).abs() <= tie_eps;
                            if d < band && (d < best[l].0 - tie_eps || (tie && (p - cp).dot(t.n) < 0.0)) {
                                best[l] = (d, ti, cp);
                            }
                        }
                    }
                }
            }
            if best.iter().all(|b| b.1 == u32::MAX) {
                return None;
            }
            let mut dist = vec![f32::INFINITY; S3];
            let mut mat = vec![0u16; S3];
            for (l, &(d, ti, cp)) in best.iter().enumerate() {
                if ti != u32::MAX {
                    let t = &tris[ti as usize];
                    let p = sample([o[0] + l % S, o[1] + (l / S) % S, o[2] + l / (S * S)]);
                    dist[l] = if (p - cp).dot(t.n) >= 0.0 { d } else { -d };
                    mat[l] = t.mat;
                }
            }
            Some((dist, mat))
        })
        .collect();
    drop(lists);
    let mut table = vec![EMPTY_OUT; nbt];
    let mut stored: Vec<(Vec<f32>, Vec<u16>)> = vec![];
    for (bi, b) in baked.into_iter().enumerate() {
        if let Some(b) = b {
            table[bi] = stored.len() as u32;
            stored.push(b);
        }
    }
    let ns = stored.len();
    if !signed {
        let dist = stored.iter().flat_map(|b| b.0.iter().map(|d| d.abs().min(band))).collect();
        let mat = stored.into_iter().flat_map(|b| b.1).collect();
        return SparseVolume { table, dist, mat };
    }

    // 3. components (union-find): nodes are the stored samples beyond the surface band (each by its owner brick, the
    //    one whose 8³ cells start at it; the last brick along an axis also owns the samples at 8·nb), then the empty
    //    bricks
    let owner = |v: [usize; 3]| {
        let b = [0, 1, 2].map(|a| (v[a] / B).min(nb[a] - 1));
        (b, [0, 1, 2].map(|a| v[a] - B * b[a]))
    };
    let bidx = |b: [usize; 3]| b[0] + nb[0] * (b[1] + nb[1] * b[2]);
    let lidx = |l: [usize; 3]| l[0] + S * (l[1] + S * l[2]);
    // (node, the sample's local-side distance) or None: a surface sample
    let node = |v: [usize; 3]| -> Option<(usize, f32)> {
        let (b, l) = owner(v);
        let k = bidx(b);
        match table[k] {
            EMPTY_OUT => Some((ns * S3 + k, f32::INFINITY)),
            s => {
                let d = stored[s as usize].0[lidx(l)];
                (d.abs() >= surf).then_some((s as usize * S3 + lidx(l), d))
            }
        }
    };
    let mut parent: Vec<u32> = (0..(ns * S3 + nbt) as u32).collect();
    fn find(p: &mut [u32], mut i: u32) -> u32 {
        while p[i as usize] != i {
            let g = p[p[i as usize] as usize];
            p[i as usize] = g;
            i = g;
        }
        i
    }
    let union = |p: &mut [u32], a: usize, b: usize| {
        let (ra, rb) = (find(p, a as u32), find(p, b as u32));
        if ra != rb {
            p[ra.max(rb) as usize] = ra.min(rb);
        }
    };
    let bcoord = |k: usize| [k % nb[0], (k / nb[0]) % nb[1], k / (nb[0] * nb[1])];
    for k in 0..nbt {
        let b = bcoord(k);
        if table[k] == EMPTY_OUT {
            // empty neighbours along +x, +y, +z
            for a in 0..3 {
                let mut c = b;
                c[a] += 1;
                if c[a] < nb[a] && table[bidx(c)] == EMPTY_OUT {
                    union(&mut parent, ns * S3 + k, ns * S3 + bidx(c));
                }
            }
            continue;
        }
        // the samples this brick owns, and their six neighbours
        let hi = [0, 1, 2].map(|a| if b[a] + 1 == nb[a] { B } else { B - 1 });
        for lz in 0..=hi[2] {
            for ly in 0..=hi[1] {
                for lx in 0..=hi[0] {
                    let v = [b[0] * B + lx, b[1] * B + ly, b[2] * B + lz];
                    let Some((i, _)) = node(v) else { continue };
                    for a in 0..3 {
                        for s in [-1i64, 1] {
                            let w = v[a] as i64 + s;
                            if w < 0 || w >= n[a] as i64 {
                                continue;
                            }
                            let mut u = v;
                            u[a] = w as usize;
                            if let Some((j, _)) = node(u) {
                                union(&mut parent, i, j);
                            }
                        }
                    }
                }
            }
        }
    }

    // 4. per component: votes (stored samples' local sides), an `outside` point, a seen point, the samples' boundary
    let nn = parent.len();
    let mut votes = vec![(0u64, 0u64); nn];
    let mut forced = vec![false; nn];
    let mut edge = vec![false; nn];
    for a in 0..3 {
        let (b, c) = ((a + 1) % 3, (a + 2) % 3);
        for side in [0, n[a] - 1] {
            for j in 0..n[b] {
                for k in 0..n[c] {
                    let mut v = [0; 3];
                    (v[a], v[b], v[c]) = (side, j, k);
                    if let Some((i, _)) = node(v) {
                        let r = find(&mut parent, i as u32) as usize;
                        edge[r] = true;
                    }
                }
            }
        }
    }
    let mut seen = vec![opts.seen.is_empty(); nn];
    let in_seen = |p: Vec3| {
        let p = match opts.seen_xf { Some((r, t)) => r * p + t, None => p };
        opts.seen.iter().any(|(a, b)| p.cmpge(*a).all() && p.cmple(*b).all())
    };
    for k in 0..nbt {
        let b = bcoord(k);
        if table[k] == EMPTY_OUT {
            let r = find(&mut parent, (ns * S3 + k) as u32) as usize;
            if !seen[r] {
                let lo = b.map(|x| x * B);
                seen[r] = (0..9).any(|c| {
                    let v = if c == 8 { lo.map(|x| x + B / 2) } else { [0, 1, 2].map(|a| lo[a] + if c >> a & 1 != 0 { B } else { 0 }) };
                    in_seen(sample(v))
                });
            }
            continue;
        }
        let hi = [0, 1, 2].map(|a| if b[a] + 1 == nb[a] { B } else { B - 1 });
        for lz in 0..=hi[2] {
            for ly in 0..=hi[1] {
                for lx in 0..=hi[0] {
                    let v = [b[0] * B + lx, b[1] * B + ly, b[2] * B + lz];
                    let Some((i, d)) = node(v) else { continue };
                    let r = find(&mut parent, i as u32) as usize;
                    if d.is_finite() {
                        if d >= 0.0 { votes[r].0 += 1 } else { votes[r].1 += 1 }
                    }
                    if !seen[r] && d >= 0.0 {
                        seen[r] = in_seen(sample(v));
                    }
                }
            }
        }
    }
    for q in opts.outside {
        let v = ((*q - min) / h).floor();
        if (0..3).any(|a| v[a] < 0.0 || v[a] >= n[a] as f32) {
            continue;
        }
        if let Some((i, _)) = node([v.x as usize, v.y as usize, v.z as usize]) {
            let r = find(&mut parent, i as u32) as usize;
            forced[r] = true;
        }
    }
    let sign = |r: usize| if forced[r] || (seen[r] && (edge[r] || votes[r].0 >= votes[r].1)) { 1.0 } else { -1.0 };

    // 5. signed samples; empty bricks inside
    let mut dist = Vec::with_capacity(ns * S3);
    let mut mat = Vec::with_capacity(ns * S3);
    let mut sk: Vec<usize> = (0..nbt).filter(|&k| table[k] != EMPTY_OUT).collect();
    sk.sort_by_key(|&k| table[k]);
    for (s, &k) in sk.iter().enumerate() {
        let o = bcoord(k).map(|x| x * B);
        let (sd, sm) = &stored[s];
        for l in 0..S3 {
            let v = [o[0] + l % S, o[1] + (l / S) % S, o[2] + l / (S * S)];
            let d = sd[l];
            dist.push(match node(v) {
                None => d,
                Some((i, _)) => sign(find(&mut parent, i as u32) as usize) * d.abs().min(band),
            });
            mat.push(sm[l]);
        }
    }
    for k in 0..nbt {
        if table[k] == EMPTY_OUT && sign(find(&mut parent, (ns * S3 + k) as u32) as usize) < 0.0 {
            table[k] = EMPTY_IN;
        }
    }
    SparseVolume { table, dist, mat }
}
