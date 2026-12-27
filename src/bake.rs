//! CPU signed-distance bake for triangle meshes (parallel with rayon), narrow-band (`bake_sparse`): the exact
//! distance to the nearest triangle within a band of the surface, in bricks of 8³ cells; the bricks beyond the band are
//! stored as wholly outside or inside.
//! Signs: samples with |d| < 0.55h are surface samples and keep the side of their nearest triangle's plane ("local
//! side"); all others are split into 6-connected components, and each component gets one sign by majority vote of
//! local sides (components containing an `outside` point are forced positive; with `seen` boxes, empty components
//! that reach none of them are solid: no probe or camera looks into them, and rays that start there stop at once).

use bevy::math::{DVec3, Vec3};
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
/// An empty brick outside beside a brick that holds back shell (fields.rs `SHELL`): its floor is the level's less the
/// shell's depth. Every id from EMPTY_NEAR up is an empty brick.
pub const EMPTY_NEAR: u32 = u32::MAX - 2;

/// A narrow-band bake: samples min + (i + ½)·h for i = 0 ..= 8·nb along each axis, in bricks of 8³ cells. A brick is
/// stored where a triangle comes within the band of one of its 9³ samples (its 8³ and the next brick's first layer);
/// the others are wholly outside or inside. Bricks that hold the same samples share them.
pub struct SparseVolume {
    /// per brick (x fastest): its samples among the distinct bricks', or EMPTY_OUT / EMPTY_IN
    pub table: Vec<u32>,
    /// per distinct brick, its 9³ samples (x fastest): signed distance (unsigned: its magnitude), clamped to the band;
    /// material; the distance of the face it lies behind (`BEHIND`, INFINITY: none within the band); the distance of
    /// the face opposite its nearest whose prism holds it (`PRISM`, INFINITY: none within the band)
    pub dist: Vec<f32>,
    pub mat: Vec<u16>,
    pub back: Vec<f32>,
    pub opp: Vec<f32>,
}

pub(crate) const S: usize = B + 1;
pub(crate) const S3: usize = S * S * S;
/// a brick with no samples (`bake_sparse`'s shapes)
const NONE: u32 = u32::MAX;
/// a surface sample's label (it is in no component)
const SURFACE: u16 = u16::MAX;

/// FxHash, for small integer keys.
#[derive(Default, Clone, Copy)]
pub(crate) struct Fx(u64);
impl std::hash::Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for c in bytes.chunks(8) {
            let mut w = [0u8; 8];
            w[..c.len()].copy_from_slice(c);
            self.write_u64(u64::from_le_bytes(w));
        }
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    fn write_u128(&mut self, v: u128) {
        self.write_u64(v as u64);
        self.write_u64((v >> 64) as u64);
    }
    fn write_u32(&mut self, v: u32) {
        self.write_u64(v as u64)
    }
    fn write_usize(&mut self, v: usize) {
        self.write_u64(v as u64)
    }
}
pub(crate) type FxMap<K, V> = std::collections::HashMap<K, V, std::hash::BuildHasherDefault<Fx>>;

/// 128 bits of a hash of `bytes`.
pub(crate) fn hash128(bytes: &[u8]) -> u128 {
    u128::from_le_bytes(blake3::hash(bytes).as_bytes()[..16].try_into().unwrap())
}

/// The convex polygon `p` clipped to the box lo ..= hi (Sutherland–Hodgman).
fn clip_box(mut p: Vec<DVec3>, lo: DVec3, hi: DVec3) -> Vec<DVec3> {
    for a in 0..3 {
        for (bound, keep_below) in [(lo[a], false), (hi[a], true)] {
            if p.is_empty() {
                return p;
            }
            let inside = |v: DVec3| if keep_below { v[a] <= bound } else { v[a] >= bound };
            let mut out = Vec::with_capacity(p.len() + 2);
            for i in 0..p.len() {
                let (u, v) = (p[i], p[(i + 1) % p.len()]);
                if inside(u) {
                    out.push(u);
                }
                if inside(u) != inside(v) {
                    let t = (bound - u[a]) / (v[a] - u[a]);
                    let mut w = u + (v - u) * t;
                    w[a] = bound;
                    out.push(w);
                }
            }
            p = out;
        }
    }
    p
}

fn poly_area(p: &[DVec3]) -> f64 {
    (1..p.len().saturating_sub(1)).map(|i| (p[i] - p[0]).cross(p[i + 1] - p[0])).fold(DVec3::ZERO, |a, c| a + c).length() * 0.5
}

/// The area of the plane n·x = off within the box lo ..= hi.
fn section_area(n: DVec3, off: f64, lo: DVec3, hi: DVec3) -> f64 {
    let c = (lo + hi) * 0.5;
    let c = c - n * (n.dot(c) - off);
    let u = if n.x.abs() < 0.9 { DVec3::X } else { DVec3::Y }.cross(n).normalize();
    let v = n.cross(u);
    let l = 4.0 * (hi - lo).max_element();
    poly_area(&clip_box(vec![c - u * l - v * l, c + u * l - v * l, c + u * l + v * l, c - u * l + v * l], lo, hi))
}

/// What the samples of a brick (its first sample at `o`) see: the triangles of `list` clipped to the brick's reach (its
/// samples' box grown by the band: a triangle's nearest point within the band of a sample lies in it), relative to
/// `o`, rounded to h/1024; the coplanar pieces of one material that cover the reach's whole cross-section are that
/// plane. Bricks with the same key hold the same samples, up to that rounding.
fn shape_key(tris: &[Tri], list: &[u32], o: DVec3, h: f64, band: f64) -> u128 {
    let (lo, hi) = (DVec3::splat(-band), DVec3::splat(8.0 * h + band));
    let q = |x: f64| (x / h * 1024.0).round() as i64;
    let qn = |x: f64| (x * (1u64 << 20) as f64).round() as i64;
    // per plane and material: (normal, offset, area, pieces)
    let mut groups: Vec<([i64; 4], u16, DVec3, f64, f64, Vec<Vec<DVec3>>)> = vec![];
    let mut group_of: FxMap<([i64; 4], u16), usize> = FxMap::default();
    for &ti in list {
        let t = &tris[ti as usize];
        let (a, b, c) = (t.a.as_dvec3() - o, t.b.as_dvec3() - o, t.c.as_dvec3() - o);
        let poly = clip_box(vec![a, b, c], lo, hi);
        if poly.len() < 3 {
            continue;
        }
        let n = t.n.as_dvec3();
        let off = n.dot(a);
        let key = [qn(n.x), qn(n.y), qn(n.z), q(off)];
        let area = poly_area(&poly);
        match group_of.get(&(key, t.mat)) {
            Some(&g) => {
                groups[g].4 += area;
                groups[g].5.push(poly);
            }
            None => {
                group_of.insert((key, t.mat), groups.len());
                groups.push((key, t.mat, n, off, area, vec![poly]));
            }
        }
    }
    let mut entries: Vec<Vec<i64>> = vec![];
    for (key, mat, n, off, area, polys) in groups {
        let full = section_area(n, off, lo, hi);
        if full > 0.0 && (area - full).abs() <= 1e-6 * full {
            entries.push(vec![0, mat as i64, key[0], key[1], key[2], key[3]]);
        } else {
            for p in polys {
                let mut e = vec![1, mat as i64, key[0], key[1], key[2], key[3]];
                e.extend(p.iter().flat_map(|v| [q(v.x), q(v.y), q(v.z)]));
                entries.push(e);
            }
        }
    }
    entries.sort();
    let mut bytes = vec![];
    for e in &entries {
        bytes.extend((e.len() as u64).to_le_bytes());
        e.iter().for_each(|x| bytes.extend(x.to_le_bytes()));
    }
    hash128(&bytes)
}

/// Per brick of `nb`, the triangles that come within `band` of one of its samples (start offsets into the lists).
fn bin(tris: &[Tri], min: Vec3, h: f32, nb: [usize; 3], band: f32) -> (Vec<u32>, Vec<u32>) {
    let n = nb.map(|b| B * b + 1);
    let nbt = nb[0] * nb[1] * nb[2];
    let brick_r = (B as f32 * h) * 0.5 * 3f32.sqrt();
    let visit = |t: &Tri, f: &mut dyn FnMut(usize)| {
        let tlo = t.a.min(t.b).min(t.c) - band;
        let thi = t.a.max(t.b).max(t.c) + band;
        let v0 = ((tlo - min) / h - 0.5).ceil().max(Vec3::ZERO);
        let v1 = ((thi - min) / h - 0.5).floor();
        if (0..3).any(|a| v1[a] < v0[a] || v0[a] > (n[a] - 1) as f32) {
            return;
        }
        let b0 = [0, 1, 2].map(|a| (v0[a] as usize).saturating_sub(1) / B);
        let b1 = [0, 1, 2].map(|a| ((v1[a] as usize).min(n[a] - 1) / B).min(nb[a] - 1));
        for bz in b0[2]..=b1[2] {
            for by in b0[1]..=b1[1] {
                for bx in b0[0]..=b1[0] {
                    let c = min + (Vec3::new(bx as f32, by as f32, bz as f32) * B as f32 + (0.5 + 0.5 * B as f32)) * h;
                    if (c - t.a).dot(t.n).abs() <= brick_r + band {
                        f(bx + nb[0] * (by + nb[1] * bz));
                    }
                }
            }
        }
    };
    let mut start = vec![0u32; nbt + 1];
    for t in tris {
        visit(t, &mut |k| start[k + 1] += 1);
    }
    for k in 0..nbt {
        start[k + 1] += start[k];
    }
    let mut fill = start.clone();
    let mut items = vec![0u32; start[nbt] as usize];
    for (ti, t) in tris.iter().enumerate() {
        visit(t, &mut |k| {
            items[fill[k] as usize] = ti as u32;
            fill[k] += 1;
        });
    }
    (start, items)
}

/// The face a sample lies behind (fields.rs: the field's back shell): its nearest triangle, when the sample is on that
/// triangle's back side within 45° of its normal ((p - c)·n < -BEHIND |p - c| for the nearest point c), so the shell
/// wraps round a sheet's edges. A sample beside its nearest triangle, neither in front of it nor behind it by that
/// measure (off its edge: the side of a letter whose foot reaches through a sign), takes the nearest triangle that
/// has the foot of its perpendicular (FOOT), on either side, in its stead, where the edge touches that triangle (TOUCH;
/// a leaf beside another's edge is open) and no solid's front lies between them.
/// The face opposite: the nearest triangle that faces away from the nearest one (their normals within 45° of opposite)
/// and whose prism holds the sample (behind the triangle along its normal, within PRISM): a sample in front of one face
/// of a solid then lies past the solid's thickness, and one inside it between its two faces. Only a face's own prism
/// counts for the opposite face: the 45° round a face's edge would reach its neighbours' fronts (a box's bottom face to
/// the floor it stands on), and a box's side faces hold the space just above its top in their prisms.
pub const BEHIND: f32 = std::f32::consts::FRAC_1_SQRT_2;
const PRISM: f32 = 0.99;
/// (p - c)·n over |p - c| above which c is the foot of the perpendicular from p, up to rounding
const FOOT: f32 = 0.99999;
/// Voxels from a face within which an edge behind it touches it: less than the samples resolve
const TOUCH: f32 = 0.25;

/// A distinct brick's samples (the first brick of its shape's): per sample, the nearest triangle within the band, its
/// distance with the local side's sign (INFINITY: none), material, and the distances of the face it lies behind and
/// of the face opposite (`BEHIND`; INFINITY: none); None when no sample has one.
type Brick = (Vec<f32>, Vec<u16>, Vec<f32>, Vec<f32>);
/// Whether the segment from p to q enters a solid at the triangle: crosses it from its front, up to q (which may lie on
/// the edge of a front).
fn enters(p: Vec3, q: Vec3, t: &Tri) -> bool {
    let (sp, sq) = ((p - t.a).dot(t.n), (q - t.a).dot(t.n));
    if sp <= 0.0 || sq > 1e-3 * (q - p).length() {
        return false;
    }
    let x = p + (q - p) * (sp / (sp - sq));
    // (a hair wider than the triangle: a ridge between two must not let the segment through)
    let e = 1e-3 * (q - p).length();
    [(t.a, t.b), (t.b, t.c), (t.c, t.a)].iter().all(|&(u, v)| (v - u).cross(x - u).dot(t.n) >= -e * (v - u).length())
}
#[allow(clippy::too_many_arguments)]
fn eval_brick(tris: &[Tri], list: &[u32], min: Vec3, h: f32, o: [usize; 3], band: f32) -> Option<Brick> {
    let tie_eps = 1e-4 * h;
    let sample = |v: [usize; 3]| min + (Vec3::new(v[0] as f32, v[1] as f32, v[2] as f32) + 0.5) * h;
    let mut best = vec![(f32::INFINITY, u32::MAX, Vec3::ZERO); S3];
    // per sample the nearest triangle that has the foot of its perpendicular: its distance, the foot, whether the
    // sample is behind it
    let mut faced = vec![(f32::INFINITY, Vec3::ZERO, false); S3];
    // each triangle's samples within the band of its box in this brick: (sample, its index in the brick)
    let near = |t: &Tri, f: &mut dyn FnMut(Vec3, usize)| {
        let tlo = t.a.min(t.b).min(t.c) - band;
        let thi = t.a.max(t.b).max(t.c) + band;
        let v0 = ((tlo - min) / h - 0.5).ceil().max(Vec3::ZERO);
        let v1 = ((thi - min) / h - 0.5).floor();
        let r = [0, 1, 2].map(|a| ((v0[a] as usize).max(o[a]), (v1[a].max(0.0) as usize).min(o[a] + B)));
        for z in r[2].0..=r[2].1 {
            for y in r[1].0..=r[1].1 {
                for x in r[0].0..=r[0].1 {
                    f(sample([x, y, z]), (x - o[0]) + S * ((y - o[1]) + S * (z - o[2])));
                }
            }
        }
    };
    for &ti in list {
        let t = &tris[ti as usize];
        near(t, &mut |p, l| {
            let cp = closest_on_tri(p, t.a, t.b, t.c);
            let d = (p - cp).length();
            // of equally near faces, the one whose solid contains p
            let tie = (d - best[l].0).abs() <= tie_eps;
            if d < band && (d < best[l].0 - tie_eps || (tie && (p - cp).dot(t.n) < 0.0)) {
                best[l] = (d, ti, cp);
            }
            let side = (p - cp).dot(t.n);
            if d < band && side.abs() > FOOT * d && (d < faced[l].0 - tie_eps || (side < 0.0 && d <= faced[l].0 + tie_eps)) {
                faced[l] = (d, cp, side < 0.0);
            }
        });
    }
    if best.iter().all(|b| b.1 == u32::MAX) {
        return None;
    }
    // per sample the face opposite its nearest
    let mut opp = vec![f32::INFINITY; S3];
    for &ti in list {
        let t = &tris[ti as usize];
        near(t, &mut |p, l| {
            if best[l].1 == u32::MAX || t.n.dot(tris[best[l].1 as usize].n) >= -BEHIND {
                return;
            }
            let cp = closest_on_tri(p, t.a, t.b, t.c);
            let d = (p - cp).length();
            if d < band && d < opp[l] && (p - cp).dot(t.n) < -PRISM * d {
                opp[l] = d;
            }
        });
    }
    let mut dist = vec![f32::INFINITY; S3];
    let mut mat = vec![0u16; S3];
    let mut back = vec![f32::INFINITY; S3];
    for (l, &(d, ti, cp)) in best.iter().enumerate() {
        if ti != u32::MAX {
            let t = &tris[ti as usize];
            let p = sample([o[0] + l % S, o[1] + (l / S) % S, o[2] + l / (S * S)]);
            let side = (p - cp).dot(t.n);
            dist[l] = if side >= 0.0 { d } else { -d };
            mat[l] = t.mat;
            if side < -BEHIND * d {
                back[l] = d;
            } else if d > tie_eps && side <= BEHIND * d && faced[l].2 {
                // (on the triangle, its side is only rounding; not through a solid, from an edge of its front to its far
                // side)
                let (b, q, _) = faced[l];
                // how far the nearest point lies behind that face
                let deep = b - (cp - p).dot(q - p) / b;
                if deep <= TOUCH * h && !list.iter().any(|&i| enters(p, q, &tris[i as usize])) {
                    back[l] = b;
                }
            }
        }
    }
    Some((dist, mat, back, opp))
}

/// A distinct brick's components: its samples beyond the surface band (|d| ≥ surf) labelled by 6-connectivity within
/// its 9³ (SURFACE: a surface sample); per label the local sides of its owned samples (the brick's 8³: (outside,
/// inside), samples with no triangle in the band not counted) and whether any of its samples is outside (d ≥ 0); per
/// axis the labels on its first and last layer.
struct Comps {
    lab: Vec<u16>,
    n: usize,
    votes: Vec<(u64, u64)>,
    pos: Vec<bool>,
    faces: [[Vec<u16>; 2]; 3],
}

fn comps(dist: &[f32], surf: f32) -> Comps {
    let mut lab = vec![SURFACE; S3];
    let mut n = 0usize;
    let mut stack = vec![];
    for s in 0..S3 {
        if lab[s] != SURFACE || dist[s].abs() < surf {
            continue;
        }
        assert!(n < SURFACE as usize, "more than {} components in a brick", SURFACE);
        lab[s] = n as u16;
        stack.push(s);
        while let Some(i) = stack.pop() {
            let v = [i % S, (i / S) % S, i / (S * S)];
            for a in 0..3 {
                for up in [false, true] {
                    if (!up && v[a] == 0) || (up && v[a] == B) {
                        continue;
                    }
                    let mut w = v;
                    w[a] = if up { v[a] + 1 } else { v[a] - 1 };
                    let j = w[0] + S * (w[1] + S * w[2]);
                    if lab[j] == SURFACE && dist[j].abs() >= surf {
                        lab[j] = n as u16;
                        stack.push(j);
                    }
                }
            }
        }
        n += 1;
    }
    let mut votes = vec![(0u64, 0u64); n];
    let mut pos = vec![false; n];
    for s in 0..S3 {
        let l = lab[s];
        if l == SURFACE {
            continue;
        }
        let d = dist[s];
        pos[l as usize] |= d >= 0.0;
        let owned = s % S < B && (s / S) % S < B && s / (S * S) < B;
        if owned && d.is_finite() {
            if d >= 0.0 { votes[l as usize].0 += 1 } else { votes[l as usize].1 += 1 }
        }
    }
    let faces = [0, 1, 2].map(|a| {
        [0, B].map(|layer| {
            let mut f: Vec<u16> = (0..S3).filter(|&s| [s % S, (s / S) % S, s / (S * S)][a] == layer).map(|s| lab[s]).filter(|&l| l != SURFACE).collect();
            f.sort_unstable();
            f.dedup();
            f
        })
    });
    Comps { lab, n, votes, pos, faces }
}

/// The label pairs (a's on its last layer along axis ax, b's on its first) of the samples two neighbouring bricks share.
fn face_pairs(a: &Comps, b: &Comps, ax: usize) -> Vec<(u16, u16)> {
    let mut p = vec![];
    for j in 0..S {
        for i in 0..S {
            let mut v = [0; 3];
            (v[(ax + 1) % 3], v[(ax + 2) % 3]) = (i, j);
            let (mut va, vb) = (v, v);
            va[ax] = B;
            let (la, lb) = (a.lab[va[0] + S * (va[1] + S * va[2])], b.lab[vb[0] + S * (vb[1] + S * vb[2])]);
            if la != SURFACE && lb != SURFACE {
                p.push((la, lb));
            }
        }
    }
    p.sort_unstable();
    p.dedup();
    p
}

fn find(p: &mut [u32], mut i: u32) -> u32 {
    while p[i as usize] != i {
        let g = p[p[i as usize] as usize];
        p[i as usize] = g;
        i = g;
    }
    i
}

fn union(p: &mut [u32], a: usize, b: usize) {
    let (ra, rb) = (find(p, a as u32), find(p, b as u32));
    if ra != rb {
        p[ra.max(rb) as usize] = ra.min(rb);
    }
}

/// Bake the triangles' distance within `band_vox` voxels of them, on the samples of `SparseVolume` (bricks `nb`).
/// Distances are exact (the nearest triangle within the band). Bricks are binned with the triangles near them, and
/// the bricks whose samples see the same geometry (`shape_key`) are evaluated once. Signs as in the module doc, with
/// components found per distinct brick (6-connectivity within its 9³) and joined across the samples neighbouring
/// bricks share, and across the empty bricks (their samples all lie beyond the surface band, so each is connected); a
/// component's vote counts its stored samples' local sides, each sample once (in the brick whose 8³ cells start at it;
/// the last brick along an axis also owns the samples at 8·nb). The samples reach past the triangles' bounds, so the
/// component at their boundary is outside: it is empty when seen, whatever its vote (the vote counts only samples
/// near the surface, where an open shell's back faces can outnumber its front). `signed` false: magnitudes only,
/// every empty brick EMPTY_OUT.
#[allow(clippy::too_many_arguments)]
pub fn bake_sparse(positions: &[Vec3], indices: &[[u32; 3]], tri_mat: &[u16], min: Vec3, h: f32, nb: [usize; 3], band_vox: f32, opts: &BakeOpts, signed: bool) -> SparseVolume {
    let n = nb.map(|b| B * b + 1);
    let nbt = nb[0] * nb[1] * nb[2];
    let band = band_vox * h;
    let surf = (SURF * h).max(opts.surf_min);
    let sample = |v: [usize; 3]| min + (Vec3::new(v[0] as f32, v[1] as f32, v[2] as f32) + 0.5) * h;
    let bcoord = |k: usize| [k % nb[0], (k / nb[0]) % nb[1], k / (nb[0] * nb[1])];
    let tris: Vec<Tri> = indices
        .iter()
        .zip(tri_mat)
        .filter_map(|(t, &mat)| {
            let (a, b, c) = (positions[t[0] as usize], positions[t[1] as usize], positions[t[2] as usize]);
            let nn = (b - a).cross(c - a);
            (nn.length_squared() > 1e-16).then(|| Tri { a, b, c, n: nn.normalize(), mat })
        })
        .collect();

    // 1. bin; 2. the bricks' shapes, each distinct one evaluated once
    let (start, items) = bin(&tris, min, h, nb, band);
    let list = |k: usize| &items[start[k] as usize..start[k + 1] as usize];
    let cand: Vec<usize> = (0..nbt).filter(|&k| start[k + 1] > start[k]).collect();
    let keys: Vec<u128> = cand
        .par_iter()
        .map(|&k| {
            let o = bcoord(k).map(|x| x * B);
            let op = min.as_dvec3() + (DVec3::new(o[0] as f64, o[1] as f64, o[2] as f64) + 0.5) * h as f64;
            shape_key(&tris, list(k), op, h as f64, band as f64)
        })
        .collect();
    let mut ids: FxMap<u128, u32> = FxMap::default();
    let mut reps: Vec<usize> = vec![];
    let cand_shape: Vec<u32> = cand
        .iter()
        .zip(&keys)
        .map(|(&k, key)| {
            *ids.entry(*key).or_insert_with(|| {
                reps.push(k);
                reps.len() as u32 - 1
            })
        })
        .collect();
    drop(keys);
    let evals: Vec<Option<Brick>> = reps.par_iter().map(|&k| eval_brick(&tris, list(k), min, h, bcoord(k).map(|x| x * B), band)).collect();
    // per brick its shape (NONE: no sample within the band)
    let mut shape = vec![NONE; nbt];
    for (&k, &s) in cand.iter().zip(&cand_shape) {
        if evals[s as usize].is_some() {
            shape[k] = s;
        }
    }
    drop((cand, cand_shape, start, items));

    if !signed {
        let mut out_id = vec![NONE; evals.len()];
        let (mut dist, mut mat, mut back, mut opp) = (vec![], vec![], vec![], vec![]);
        for (s, e) in evals.iter().enumerate() {
            if let Some((d, m, b, q)) = e {
                out_id[s] = (dist.len() / S3) as u32;
                dist.extend(d.iter().map(|d| d.abs().min(band)));
                mat.extend_from_slice(m);
                back.extend_from_slice(b);
                opp.extend_from_slice(q);
            }
        }
        let table = shape.iter().map(|&s| if s == NONE { EMPTY_OUT } else { out_id[s as usize] }).collect();
        return SparseVolume { table, dist, mat, back, opp };
    }

    // 3. components: per distinct brick its labels; nodes are the stored bricks' labels, then the empty bricks
    let info: Vec<Option<Comps>> = evals.par_iter().map(|e| e.as_ref().map(|(d, ..)| comps(d, surf))).collect();
    let ci = |s: u32| info[s as usize].as_ref().unwrap();
    let mut base = vec![0u32; nbt];
    let mut nl = 0usize;
    for k in 0..nbt {
        if shape[k] != NONE {
            base[k] = nl as u32;
            nl += ci(shape[k]).n;
        }
    }
    let empty_node = |k: usize| nl + k;
    let nn = nl + nbt;
    assert!(nn < u32::MAX as usize, "{nn} component nodes");
    let mut parent: Vec<u32> = (0..nn as u32).collect();
    let mut pairs: FxMap<u64, Vec<(u16, u16)>> = FxMap::default();
    let stride = [1, nb[0], nb[0] * nb[1]];
    for k in 0..nbt {
        let b = bcoord(k);
        for a in 0..3 {
            if b[a] + 1 >= nb[a] {
                continue;
            }
            let c = k + stride[a];
            match (shape[k], shape[c]) {
                (NONE, NONE) => union(&mut parent, empty_node(k), empty_node(c)),
                (NONE, t) => ci(t).faces[a][0].iter().for_each(|&l| union(&mut parent, empty_node(k), base[c] as usize + l as usize)),
                (s, NONE) => ci(s).faces[a][1].iter().for_each(|&l| union(&mut parent, base[k] as usize + l as usize, empty_node(c))),
                (s, t) => {
                    let pr = pairs.entry((s as u64) << 34 | (t as u64) << 2 | a as u64).or_insert_with(|| face_pairs(ci(s), ci(t), a));
                    for &(x, y) in pr.iter() {
                        union(&mut parent, base[k] as usize + x as usize, base[c] as usize + y as usize);
                    }
                }
            }
        }
    }
    drop(pairs);
    // dense component ids (a root is the least node of its component)
    let mut comp = parent;
    let mut nc = 0u32;
    for i in 0..nn {
        // a parent is less than its child, so its id is set
        let p = comp[i] as usize;
        comp[i] = if p == i {
            nc += 1;
            nc - 1
        } else {
            comp[p]
        };
    }
    let nc = nc as usize;

    // 4. per component: votes, an `outside` point, a seen point, the samples' boundary
    let mut votes = vec![(0u64, 0u64); nc];
    let mut edge = vec![false; nc];
    let mut seen = vec![opts.seen.is_empty(); nc];
    let mut forced = vec![false; nc];
    let in_seen = |p: Vec3| {
        let p = match opts.seen_xf { Some((r, t)) => r * p + t, None => p };
        opts.seen.iter().any(|(a, b)| p.cmpge(*a).all() && p.cmple(*b).all())
    };
    for k in 0..nbt {
        let b = bcoord(k);
        let o = b.map(|x| x * B);
        let last = [0, 1, 2].map(|a| b[a] + 1 == nb[a]);
        if shape[k] == NONE {
            let r = comp[empty_node(k)] as usize;
            edge[r] |= (0..3).any(|a| b[a] == 0 || last[a]);
            if !seen[r] {
                seen[r] = (0..9).any(|c| {
                    let v = if c == 8 { o.map(|x| x + B / 2) } else { [0, 1, 2].map(|a| o[a] + if c >> a & 1 != 0 { B } else { 0 }) };
                    in_seen(sample(v))
                });
            }
            continue;
        }
        let (s, bk) = (shape[k], base[k] as usize);
        let inf = ci(s);
        let d = &evals[s as usize].as_ref().unwrap().0;
        for l in 0..inf.n {
            let r = comp[bk + l] as usize;
            votes[r].0 += inf.votes[l].0;
            votes[r].1 += inf.votes[l].1;
        }
        for a in 0..3 {
            for (layer, at) in [(0, b[a] == 0), (1, last[a])] {
                if at {
                    inf.faces[a][layer].iter().for_each(|&l| edge[comp[bk + l as usize] as usize] = true);
                }
            }
        }
        // the last brick along an axis owns its last layer's samples too
        if last.iter().any(|&x| x) {
            for t in 0..S3 {
                let v = [t % S, (t / S) % S, t / (S * S)];
                let extra = (0..3).any(|a| v[a] == B) && (0..3).all(|a| v[a] < B || last[a]);
                if extra && inf.lab[t] != SURFACE && d[t].is_finite() {
                    let r = comp[bk + inf.lab[t] as usize] as usize;
                    if d[t] >= 0.0 { votes[r].0 += 1 } else { votes[r].1 += 1 }
                }
            }
        }
        if !opts.seen.is_empty() {
            let (lo, hi) = (sample(o), sample(o.map(|x| x + B)));
            let corners: Vec<Vec3> = (0..8).map(|c| Vec3::new(if c & 1 != 0 { hi.x } else { lo.x }, if c & 2 != 0 { hi.y } else { lo.y }, if c & 4 != 0 { hi.z } else { lo.z })).collect();
            let wc: Vec<Vec3> = corners.iter().map(|&p| match opts.seen_xf { Some((r, t)) => r * p + t, None => p }).collect();
            let (wlo, whi) = wc.iter().fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(a, b), &p| (a.min(p), b.max(p)));
            if opts.seen.iter().any(|(a, b)| wlo.cmpge(*a).all() && whi.cmple(*b).all()) {
                for l in 0..inf.n {
                    if inf.pos[l] {
                        seen[comp[bk + l] as usize] = true;
                    }
                }
            } else if opts.seen.iter().any(|(a, b)| whi.cmpge(*a).all() && wlo.cmple(*b).all()) {
                for t in 0..S3 {
                    let l = inf.lab[t];
                    if l != SURFACE && d[t] >= 0.0 && !seen[comp[bk + l as usize] as usize] && in_seen(sample([o[0] + t % S, o[1] + (t / S) % S, o[2] + t / (S * S)])) {
                        seen[comp[bk + l as usize] as usize] = true;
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
        let v = [v.x as usize, v.y as usize, v.z as usize];
        let bb = [0, 1, 2].map(|a| (v[a] / B).min(nb[a] - 1));
        let k = bb[0] + nb[0] * (bb[1] + nb[1] * bb[2]);
        if shape[k] == NONE {
            forced[comp[empty_node(k)] as usize] = true;
        } else {
            let t = (v[0] - B * bb[0]) + S * ((v[1] - B * bb[1]) + S * (v[2] - B * bb[2]));
            let l = ci(shape[k]).lab[t];
            if l != SURFACE {
                forced[comp[base[k] as usize + l as usize] as usize] = true;
            }
        }
    }
    let outside = |r: usize| forced[r] || (seen[r] && (edge[r] || votes[r].0 >= votes[r].1));

    // 5. signed bricks, shared where the shape and its labels' signs are; empty bricks inside
    let mut table = vec![EMPTY_OUT; nbt];
    let mut signed_ids: FxMap<(u32, u128), u32> = FxMap::default();
    let mut todo: Vec<(u32, Vec<bool>)> = vec![];
    for k in 0..nbt {
        if shape[k] == NONE {
            if !outside(comp[empty_node(k)] as usize) {
                table[k] = EMPTY_IN;
            }
            continue;
        }
        let (s, bk) = (shape[k], base[k] as usize);
        let neg: Vec<bool> = (0..ci(s).n).map(|l| !outside(comp[bk + l] as usize)).collect();
        let bits: Vec<u8> = neg.iter().map(|&x| x as u8).collect();
        let key = (s, hash128(&bits));
        table[k] = *signed_ids.entry(key).or_insert_with(|| {
            todo.push((s, neg));
            todo.len() as u32 - 1
        });
    }
    let bricks: Vec<Vec<f32>> = todo
        .par_iter()
        .map(|(s, neg)| {
            let (d, inf) = (&evals[*s as usize].as_ref().unwrap().0, ci(*s));
            (0..S3).map(|t| if inf.lab[t] == SURFACE { d[t] } else if neg[inf.lab[t] as usize] { -d[t].abs().min(band) } else { d[t].abs().min(band) }).collect()
        })
        .collect();
    let dist = bricks.concat();
    let mat = todo.iter().flat_map(|(s, _)| evals[*s as usize].as_ref().unwrap().1.iter().copied()).collect();
    let back = todo.iter().flat_map(|(s, _)| evals[*s as usize].as_ref().unwrap().2.iter().copied()).collect();
    let opp = todo.iter().flat_map(|(s, _)| evals[*s as usize].as_ref().unwrap().3.iter().copied()).collect();
    SparseVolume { table, dist, mat, back, opp }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Per sample of a bake with 1 cm voxels from (-0.08, -0.08, -0.08): the sample, its distance, that of the face it
    /// lies behind.
    fn samples(pos: &[Vec3], idx: &[[u32; 3]]) -> Vec<(Vec3, f32, f32)> {
        let (min, h, nb) = (Vec3::splat(-0.08), 0.01, [2; 3]);
        // (its distances have no sign)
        let v = bake_sparse(pos, idx, &vec![0; idx.len()], min, h, nb, 8.0, &BakeOpts::default(), false);
        let mut out = vec![];
        for (b, &e) in v.table.iter().enumerate().filter(|b| *b.1 < EMPTY_OUT) {
            for i in 0..S3 {
                let c = [b % 2 * B + i % S, b / 2 % 2 * B + i / S % S, b / 4 * B + i / (S * S)].map(|c| c as f32 + 0.5);
                out.push((min + Vec3::from_array(c) * h, v.dist[e as usize * S3 + i], v.back[e as usize * S3 + i]));
            }
        }
        out
    }

    /// Behind a sheet, beside the foot of a letter that reaches through it, a sample lies behind the sheet.
    #[test]
    fn sheet_behind_a_letters_foot() {
        let quad = |x: f32, y: f32| [Vec3::new(-x, -y, 0.0), Vec3::new(x, -y, 0.0), Vec3::new(x, y, 0.0), Vec3::new(-x, y, 0.0)];
        let mut pos = quad(0.3, 0.3).to_vec();
        let mut idx = vec![[0, 1, 2], [0, 2, 3]];
        // the letter: a stroke 6 mm wide, its sides from 2 mm behind the sheet to 4 mm before it, and its front
        let low = quad(0.003, 0.05).map(|p| p - Vec3::Z * 0.002);
        pos.extend(low);
        pos.extend(low.map(|p| p + Vec3::Z * 0.006));
        for k in 0..4 {
            let (a, b) = (4 + k, 4 + (k + 1) % 4);
            idx.extend([[a, b, b + 4], [a, b + 4, a + 4]]);
        }
        idx.extend([[8, 9, 10], [8, 10, 11]]);
        let s = samples(&pos, &idx);
        assert!(s.iter().any(|s| s.0.z < 0.0) && s.iter().any(|s| s.0.z > 0.0));
        for (p, d, b) in s {
            assert_eq!(b < f32::INFINITY, p.z < 0.0, "{p} {d} {b}");
        }
    }

    /// Beside a sheet's edge, a farther sheet that the edge does not touch leaves the sample open.
    #[test]
    fn open_beside_a_leaf() {
        // a sheet facing +z at 0, and 2 cm behind it the upper edge of one facing +x
        let pos = [[-0.3f32, -0.3, 0.0], [0.3, -0.3, 0.0], [0.3, 0.3, 0.0], [-0.3, 0.3, 0.0], [0.001, -0.3, -0.3], [0.001, 0.3, -0.3], [0.001, 0.3, -0.02], [0.001, -0.3, -0.02]].map(Vec3::from_array);
        let s = samples(&pos, &[[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]]);
        // (beside the second one's edge: the sheet is farther than it is)
        let beside: Vec<_> = s.iter().filter(|s| s.0.z < -0.012 && s.0.z > -0.018 && s.0.x > 0.0 && s.0.x < 0.006).collect();
        assert!(!beside.is_empty() && beside.iter().all(|s| s.2 == f32::INFINITY), "{beside:?}");
    }

    /// Beside an edge of a closed solid, a sharp ridge or a thin board's, no sample lies behind the solid's far side.
    #[test]
    fn nothing_behind_a_closed_solids_edge() {
        // convex solids as the outlines they are swept along z from
        for outline in [&[[-0.01f32, -0.03], [0.01, -0.03], [0.0, 0.02]][..], &[[-0.05, 0.0], [0.05, 0.0], [0.05, 0.03], [-0.05, 0.03]][..]] {
            let n = outline.len() as u32;
            let pos: Vec<Vec3> = [-0.06f32, 0.06].iter().flat_map(|&z| outline.iter().map(move |p| Vec3::new(p[0], p[1], z))).collect();
            let mut idx: Vec<[u32; 3]> = (1..n - 1).flat_map(|k| [[0, k + 1, k], [n, n + k, n + k + 1]]).collect();
            idx.extend((0..n).flat_map(|k| [[k, (k + 1) % n, n + (k + 1) % n], [k, n + (k + 1) % n, n + k]]));
            for (p, d, b) in samples(&pos, &idx) {
                let outside = idx.iter().any(|t| {
                    let [a, b, c] = t.map(|i| pos[i as usize]);
                    (p - a).dot((b - a).cross(c - a)) > 0.0
                });
                assert!(!outside || b == f32::INFINITY || b <= d * 1.001, "{n} corners: {p} {d} {b}");
            }
        }
    }
}
