//! CPU signed-distance bake for triangle meshes (parallel with rayon), narrow-band (`bake_sparse`): the exact
//! distance to the nearest triangle within a band of the surface, in bricks of 8³ cells; the bricks beyond the band are
//! stored as wholly outside or inside.
//! Signs: samples with |d| < 0.55h are surface samples and keep the side of their nearest triangle's plane ("local
//! side"); all others are split into 6-connected components, and each component gets one sign by majority vote of
//! local sides (components containing an `outside` point are forced positive; with `seen` boxes, empty components
//! that reach none of them are solid: no probe or camera looks into them, and rays that start there stop at once).

use bevy::math::Vec3;
use rayon::prelude::*;

const B: usize = 8;
const SURF: f32 = 0.55;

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

/// Options of `bake_sparse`.
#[derive(Default)]
pub struct BakeOpts<'a> {
    /// points known to be in empty space (their components are forced positive)
    pub outside: &'a [Vec3],
    /// boxes (min, max) where the space is seen (the scene's probe volumes); empty = all of it
    pub seen: &'a [(Vec3, Vec3)],
    /// the frame `seen` is given in, from the grid's: world-from-local rotation and translation (None: the same)
    pub seen_xf: Option<(bevy::math::Mat3, Vec3)>,
    /// m: the flood fill's surface band is at least this wide (closes modelling gaps up to ~2·surf_min)
    pub surf_min: f32,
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
/// Distances are exact (the nearest triangle within the band); signs as in the module doc, with components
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
                            // of equally near faces, the one whose solid contains p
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
