//! Skinned meshes (glTF skins), drawn by the raster pass: skinned in its vertex stage (raster.wgsl `vs_skin`,
//! linear-blend skinning by the joint matrices of Bevy's animation) into the G-buffer, where they are lit like any
//! surface. In the light transport `bodies` of rounded boxes, one per bone, stand for them (docs/ALGORITHM.md, Skinned
//! meshes).

use crate::mesh::{MatRow, MeshMaterial};
use bevy::math::{Mat3, Mat4, Vec3, Vec4};

/// at most this many bodies (the clipmap's movers hold a bit each), and bones a body
pub const MAX_BODIES: usize = 8;
pub const MAX_BONES: usize = 24;

/// A skinned mesh in its bind pose (mesh space), joints indexed into the scene's joint list.
#[derive(Default)]
pub struct SkinMesh {
    pub pos: Vec<Vec3>,
    pub nrm: Vec<Vec3>,
    pub uv: Vec<[f32; 2]>,
    pub joints: Vec<[u16; 4]>,
    pub weights: Vec<[f32; 4]>,
    pub vmat: Vec<u32>,
    pub tris: Vec<[u32; 3]>,
}

/// Raster payload: 5 vec4 per vertex ((pos, u), (normal, v), joints, weights, (material, -, -, -)) and the
/// triangles' vertex indices.
#[derive(Clone, Default)]
pub struct SkinRaster {
    pub vtx: Vec<[f32; 4]>,
    pub idx: Vec<u32>,
    pub joints: usize,
}

impl SkinRaster {
    /// Per joint that moves vertices, the box around these in the bind pose: its centre and half size.
    pub fn boxes(&self) -> Vec<(usize, Vec3, Vec3)> {
        let mut b = vec![(Vec3::INFINITY, Vec3::NEG_INFINITY); self.joints];
        for v in self.vtx.chunks_exact(5) {
            let p = Vec3::from_slice(&v[0]);
            for (&j, _) in v[2].iter().zip(&v[3]).filter(|(_, w)| **w != 0.0) {
                let (lo, hi) = &mut b[j as usize];
                (*lo, *hi) = (lo.min(p), hi.max(p));
            }
        }
        b.iter().enumerate().filter(|(_, (lo, hi))| lo.x <= hi.x).map(|(j, &(lo, hi))| (j, 0.5 * (lo + hi), 0.5 * (hi - lo))).collect()
    }
}

impl SkinMesh {
    /// The raster payload; `joints`: the scene's joint count.
    pub fn raster(&self, joints: usize) -> SkinRaster {
        let mut vtx = Vec::with_capacity(self.pos.len() * 5);
        for i in 0..self.pos.len() {
            let (p, n, uv) = (self.pos[i], self.nrm[i], self.uv[i]);
            vtx.push([p.x, p.y, p.z, uv[0]]);
            vtx.push([n.x, n.y, n.z, uv[1]]);
            vtx.push(self.joints[i].map(|j| j as f32));
            vtx.push(self.weights[i]);
            vtx.push([self.vmat[i] as f32, 0.0, 0.0, 0.0]);
        }
        SkinRaster { vtx, idx: self.tris.iter().flatten().copied().collect(), joints }
    }
}

/// A bone's shape: a rectangle of half sizes `h` in its frame's xy plane, grown by `r`: a capsule for a limb, a plate
/// with round edges for a flat body part.
#[derive(Clone, Debug)]
pub struct Bone {
    pub joint: usize,
    /// its frame in the mesh's bind pose: the world's from it = the joint's skinning matrix × this
    pub frame: Mat4,
    pub h: [f32; 2],
    pub r: f32,
    /// at rest, of the surface it stands for each material's area that shows from outside and that no shape
    /// hides (a panel's inner side), with the sum of its normals by area in the bone's frame, and of its own shape the
    /// area outside the others
    pub surface: Vec<(u32, f32, Vec3)>,
    pub area: f32,
    /// over that area, the mean normal n and the mean n nᵀ, in the bone's frame
    pub facing: (Vec3, Mat3),
    /// where its glow goes: a point with normal n (in the bone's frame) sends xyz · n + w of the material's emission
    pub glow: Vec4,
}

/// The bones of a part of the skinned meshes that hangs together (a mesh may hold several animals).
#[derive(Clone, Debug)]
pub struct Body {
    pub bones: Vec<Bone>,
    /// the material of most of its vertices, or the first of its bones' own (`materials`), one for each in their order
    pub mat: u32,
    pub own_mats: bool,
    /// the materials its surface is drawn with lie between these
    pub drawn: [u32; 2],
}

impl Body {
    pub fn bone_mat(&self, bone: usize) -> u32 {
        self.mat + if self.own_mats { bone as u32 } else { 0 }
    }
}

/// The clipmap's slots hold ids below this.
const MAX_MATS: usize = 255;

/// Gives the bones of a body of several materials one each, added to the scene's `mats` (`MeshMaterial::row`): the mean
/// of its surface's, area-weighted (a coat's roughness by its coat too, 0 where nothing is coated), and an emission that
/// sends off its shape what the surface's glowing parts send. A body for which the table has no room keeps the material
/// of most of its vertices.
pub fn materials(bodies: &mut [Body], mats: &mut Vec<MatRow>) {
    let scene = mats.len();
    for b in bodies {
        for x in b.bones.iter_mut().filter(|x| x.surface.is_empty()) {
            x.surface.push((b.mat, 1.0, Vec3::ZERO));
        }
        let one = b.bones.iter().all(|x| x.surface.iter().all(|s| s.0 == b.mat));
        if one || mats.len() + b.bones.len() > MAX_MATS || b.bones.iter().any(|x| x.surface.iter().any(|s| s.0 as usize >= scene)) {
            continue;
        }
        let first = mats.len() as u32;
        for x in &mut b.bones {
            let all = x.surface.iter().map(|s| s.1).sum::<f32>().max(1e-12);
            let sum = |f: &dyn Fn(&MatRow) -> f32| x.surface.iter().map(|&(m, a, _)| f(&mats[m as usize]) * a).sum::<f32>();
            let mut row: MatRow = std::array::from_fn(|k| sum(&|m| m[k]) / if (4..7).contains(&k) { x.area.max(0.05 * all) } else { all });
            // (no roughness or metal above 1 by the sums' rounding: the pack has no room for it)
            let [rough, metal, coat] = std::array::from_fn(|k| (sum(&|m| MeshMaterial::unpack(m)[k]) / all).min(1.0));
            let coated = sum(&|m| { let [_, _, c, cr, _] = MeshMaterial::unpack(m); c * cr });
            let coat_rough = if coat > 0.0 { (coated / (coat * all)).min(1.0) } else { 0.0 };
            [row[3], row[7]] = MeshMaterial::pack([rough, metal, coat, coat_rough, (sum(&|m| MeshMaterial::unpack(m)[4]) / all).min(1.0)]);
            row[8..].fill(0.0);   // (its glow faces the way `glow` says)
            mats.push(row);
            let sent = |m: u32| mats[m as usize][4..7].iter().sum::<f32>();
            let (p, n) = x.surface.iter().fold((0.0, Vec3::ZERO), |(p, n), &(m, a, d)| (p + sent(m) * a, n + sent(m) * d));
            if p > 0.0 {
                x.glow = glow(n / p, x.facing);
            }
        }
        (b.mat, b.own_mats) = (first, true);
    }
}

/// The glow of a shape (`Bone::glow`) whose surface sends its light along the mean normal `p`. The shape's own mean normal
/// is m, its mean n nᵀ M: a share 1 + g · n at each point has, to first order in g, the mean normal m + M g, so
/// g = M⁻¹ (p - m), no longer than 1, which leaves no point below 0. Over 1 + g · m, the mean share, the shape sends as
/// much as an even one. Light sent all round (p = m) stays even.
fn glow(p: Vec3, (m, sq): (Vec3, Mat3)) -> Vec4 {
    let g = ((sq + Mat3::from_diagonal(Vec3::splat(1e-3))).inverse() * (p - m)).clamp_length_max(1.0);
    g.extend(1.0) / (1.0 + g.dot(m)).max(1e-3)
}

/// A bone at a frame's pose (its scale taken into h and r).
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct PosedBone {
    pub rot: Mat3,
    pub pos: Vec3,
    pub h: [f32; 2],
    pub r: f32,
}

impl PosedBone {
    /// an eighth of the box around it
    fn size(&self) -> f32 {
        (self.h[0] + self.r) * (self.h[1] + self.r) * self.r
    }
    /// distance from its surface (negative inside)
    fn dist(&self, p: Vec3) -> f32 {
        let q = self.rot.transpose() * (p - self.pos);
        Vec3::new((q.x.abs() - self.h[0]).max(0.0), (q.y.abs() - self.h[1]).max(0.0), q.z).length() - self.r
    }
    /// the normal of its surface at p, in its frame
    fn normal(&self, p: Vec3) -> Vec3 {
        let q = self.rot.transpose() * (p - self.pos);
        Vec3::new(q.x - q.x.clamp(-self.h[0], self.h[0]), q.y - q.y.clamp(-self.h[1], self.h[1]), q.z).normalize_or_zero()
    }
    /// points spread over its surface, each with the area it stands for
    fn spread(&self) -> Vec<(Vec3, f32)> {
        const N: usize = 12;
        let ([a, b], r, pi) = (self.h, self.r, std::f32::consts::PI);
        let mid = |i: usize| (i as f32 + 0.5) / N as f32;
        let mut p = vec![];
        for (i, j) in (0..N * N).map(|k| (k / N, k % N)) {
            let (u, v) = (2.0 * mid(i) - 1.0, 2.0 * mid(j) - 1.0);
            let (s, c) = (pi * (mid(j) - 0.5)).sin_cos();
            for side in [1.0, -1.0] {
                p.push((Vec3::new(u * a, v * b, side * r), 4.0 * a * b / (N * N) as f32));
                p.push((Vec3::new(u * a, side * (b + c * r), s * r), 2.0 * a * pi * r / (N * N) as f32));
                p.push((Vec3::new(side * (a + c * r), u * b, s * r), 2.0 * b * pi * r / (N * N) as f32));
            }
            // (a sphere's four quarters, one at each corner)
            let (z, (s, c)) = (u, (2.0 * pi * mid(j)).sin_cos());
            let w = (1.0 - z * z).sqrt();
            p.push((Vec3::new(a.copysign(c) + c * w * r, b.copysign(s) + s * w * r, z * r), 4.0 * pi * r * r / (N * N) as f32));
        }
        p.iter().map(|&(q, w)| (self.pos + self.rot * q, w)).collect()
    }
    /// its world box
    pub fn bounds(&self) -> (Vec3, Vec3) {
        let e = self.rot.x_axis.abs() * self.h[0] + self.rot.y_axis.abs() * self.h[1] + self.r;
        (self.pos - e, self.pos + e)
    }
    /// at most how far a point of it moved since `was`
    pub fn moved(&self, was: &Self) -> f32 {
        let turn = (self.rot - was.rot).to_cols_array().iter().map(|x| x * x).sum::<f32>().sqrt();
        (self.pos - was.pos).length() + turn * (self.h[0].hypot(self.h[1]) + self.r) + (self.r - was.r).abs()
    }
    /// what the composite reads (clip_composite.wgsl bone_d): the rows of the frame from the world's, (h, r, material)
    pub fn rows(&self, mat: u32) -> [[f32; 4]; 4] {
        let row = |a: Vec3| a.extend(-a.dot(self.pos)).to_array();
        [row(self.rot.x_axis), row(self.rot.y_axis), row(self.rot.z_axis), [self.h[0], self.h[1], self.r, mat as f32]]
    }
}

impl Bone {
    /// at the skinning matrices `m`
    pub fn at(&self, m: &[Mat4]) -> PosedBone {
        let a = m[self.joint] * self.frame;
        let s = a.determinant().abs().cbrt().max(1e-9);
        // (orthonormal: a joint may be scaled along an axis)
        let x = a.x_axis.truncate().normalize_or(Vec3::X);
        let y = a.y_axis.truncate().reject_from_normalized(x).normalize_or(x.any_orthonormal_vector());
        PosedBone { rot: Mat3::from_cols(x, y, x.cross(y)), pos: a.w_axis.truncate(), h: self.h.map(|h| h * s), r: self.r * s }
    }
}

/// The principal axes of points about their mean, the longest first (Jacobi rotations of the covariance).
fn axes(p: &[Vec3]) -> [Vec3; 3] {
    let m = p.iter().sum::<Vec3>() / p.len() as f32;
    let mut c = [[0.0f32; 3]; 3];
    for q in p.iter().map(|q| *q - m) {
        for (i, row) in c.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v += q[i] * q[j];
            }
        }
    }
    let mut v = [Vec3::X, Vec3::Y, Vec3::Z];
    for k in 0..24 {
        let (a, b) = [(0, 1), (1, 2), (0, 2)][k % 3];
        if c[a][b].abs() < 1e-12 {
            continue;
        }
        let (s, co) = (0.5 * (2.0 * c[a][b]).atan2(c[a][a] - c[b][b])).sin_cos();
        let (va, vb) = (v[a], v[b]);
        (v[a], v[b]) = (va * co + vb * s, vb * co - va * s);
        for row in c.iter_mut() {
            (row[a], row[b]) = (row[a] * co + row[b] * s, row[b] * co - row[a] * s);
        }
        for j in 0..3 {
            (c[a][j], c[b][j]) = (c[a][j] * co + c[b][j] * s, c[b][j] * co - c[a][j] * s);
        }
    }
    let half = |a: Vec3| {
        let (lo, hi) = extent(p, a);
        hi - lo
    };
    v.sort_by(|a, b| half(*b).total_cmp(&half(*a)));
    v
}

fn extent(p: &[Vec3], a: Vec3) -> (f32, f32) {
    p.iter().fold((f32::MAX, f32::MIN), |(l, h), q| (l.min(q.dot(a)), h.max(q.dot(a))))
}

/// how far inside the skin a shape of thickness r lies
fn clear(r: f32) -> f32 {
    0.1 * r + 0.002
}

/// What of a body shows from outside: its depth along the 26 directions of a cube's neighbours.
struct Outside {
    /// the directions, with the two axes across, and the nearest surface along each in the map's cells
    maps: Vec<([Vec3; 3], Vec<f32>)>,
    mid: Vec3,
    cell: f32,
}

impl Outside {
    const RES: usize = 160;

    fn new(tris: &[[Vec3; 3]]) -> Self {
        let (lo, hi) = tris.iter().flatten().fold((Vec3::MAX, Vec3::MIN), |(l, h), p| (l.min(*p), h.max(*p)));
        let mut o = Self { maps: vec![], mid: 0.5 * (lo + hi), cell: ((hi - lo).length() / (Self::RES - 2) as f32).max(1e-6) };
        for k in (0..27).filter(|&k| k != 13) {
            let d = Vec3::new((k % 3) as f32 - 1.0, (k / 3 % 3) as f32 - 1.0, (k / 9) as f32 - 1.0).normalize();
            let e = d.any_orthonormal_vector();
            let ax = [d, e, d.cross(e)];
            let mut map = vec![f32::MIN; Self::RES * Self::RES];
            for &[a, b, c] in tris {
                // points at most a cell apart
                let n = ((b - a).length().max((c - a).length()).max((c - b).length()) / o.cell).ceil().max(1.0) as usize;
                for (i, j) in (0..=n).flat_map(|i| (0..=n - i).map(move |j| (i, j))) {
                    let p = a + (b - a) * (i as f32 / n as f32) + (c - a) * (j as f32 / n as f32);
                    let (at, z) = o.on(&ax, p);
                    map[at] = map[at].max(z);
                }
            }
            o.maps.push((ax, map));
        }
        o
    }
    /// a point's cell in the map of `ax`, and its depth there
    fn on(&self, ax: &[Vec3; 3], p: Vec3) -> (usize, f32) {
        let q = p - self.mid;
        let i = |a: Vec3| ((q.dot(a) / self.cell + 0.5 * Self::RES as f32) as usize).min(Self::RES - 1);
        (i(ax[1]) * Self::RES + i(ax[2]), q.dot(ax[0]))
    }
    /// whether nothing hides p, a point of the surface, in one of the directions
    fn shows(&self, p: Vec3) -> bool {
        self.maps.iter().any(|(ax, map)| {
            let (at, z) = self.on(ax, p);
            z > map[at] - 1.25 * self.cell
        })
    }
}

/// Points spread evenly over a surface (its vertices crowd where it bends).
fn samples(tris: &[([Vec3; 3], u32)]) -> Vec<Vec3> {
    const N: usize = 1500;
    let area = |t: &[Vec3; 3]| (t[1] - t[0]).cross(t[2] - t[0]).length();
    let all: f64 = tris.iter().map(|t| area(&t.0) as f64).sum();
    let (mut k, mut upto) = (0, tris.first().map_or(0.0, |t| area(&t.0) as f64));
    let mut p = Vec::with_capacity(N);
    for i in 0..if all > 0.0 { N } else { 0 } {
        while upto < (i as f64 + 0.5) / N as f64 * all && k + 1 < tris.len() {
            k += 1;
            upto += area(&tris[k].0) as f64;
        }
        let (mut u, mut v) = ((i as f64 * 0.754_877_666).fract() as f32, (i as f64 * 0.569_840_291).fract() as f32);
        if u + v > 1.0 {
            (u, v) = (1.0 - u, 1.0 - v);
        }
        let [a, b, c] = tris[k].0;
        p.push(a + (b - a) * u + (c - a) * v);
    }
    p
}

/// The shape of a bone inside the surface of its points `own` (world space, at rest, evenly over it; those that show from
/// outside), `all` the body's: the surface must stay outside, or it would shade itself. Along the points' axes, of a few lengths,
/// widths and thicknesses the ones that hold the most. It is made longer until `spare` more of all points lie inside.
fn fit(own: &[Vec3], all: &[Vec3], spare: usize) -> Option<PosedBone> {
    if own.len() < 8 {
        return None;
    }
    let ax = axes(own);
    let e: Vec<(f32, f32)> = ax.iter().map(|a| extent(own, *a)).collect();
    let half = |k: usize| 0.5 * (e[k].1 - e[k].0);
    let pos = (0..3).map(|k| ax[k] * 0.5 * (e[k].0 + e[k].1)).sum::<Vec3>();
    let mut best: Option<PosedBone> = None;
    let mut d = vec![0.0; own.len()];
    for (l, w, t) in (0..100).map(|k| (k % 5, k / 5 % 5, k / 25)) {
        let (l, w) = (half(0) * (1.0 - 0.15 * l as f32), half(1) * (1.0 - 0.15 * w as f32));
        let r = (half(2) * (1.0 - 0.2 * t as f32)).min(l).min(w);
        let mut b = PosedBone { rot: Mat3::from_cols(ax[0], ax[1], ax[0].cross(ax[1])), pos, h: [l - r, w - r], r };
        // of the bone's own points at most one in 20 lies closer than `clear`
        for (d, p) in d.iter_mut().zip(own) {
            *d = b.dist(*p);
        }
        let low = *d.select_nth_unstable_by(own.len() / 20, f32::total_cmp).1;
        b.r += (low - clear(r)).min(0.0);
        if b.r > 0.0 && best.is_none_or(|a| b.size() > a.size()) {
            best = Some(b);
        }
    }
    let mut b = best?;
    let (r, clear) = (b.r, clear(b.r));
    // on into the neighbouring bone, by at most 3/4 r, where the body goes on past the end: the joints close, and no
    // end comes through the skin of a bent one
    let inside = |b: &PosedBone| all.iter().filter(|p| b.dist(**p) < 0.5 * clear).count();
    let most = inside(&b) + spare;
    for end in [1.0, -1.0] {
        for _ in 0..3 {
            let step = 0.125 * r;
            let longer = PosedBone { pos: b.pos + ax[0] * end * step, h: [b.h[0] + step, b.h[1]], ..b };
            if inside(&longer) > most {
                break;
            }
            b = longer;
        }
    }
    Some(b)
}

/// The skinned meshes' bodies: a shape for each joint that moves vertices most, at the rest pose's skinning matrices
/// `rest`. Joints that move a triangle together, or of which one hangs from the other (`parent`), are of one body; a
/// joint that moves no vertex joins nothing (the root of several animals). The largest MAX_BODIES.
pub fn bodies(sm: &SkinMesh, rest: &[Mat4], parent: &[Option<usize>]) -> Vec<Body> {
    let n = rest.len();
    let at = |i: usize| (0..4).map(|k| rest[sm.joints[i][k] as usize].transform_point3(sm.pos[i]) * sm.weights[i][k]).sum::<Vec3>();
    let top = |i: usize| sm.joints[i][(0..4).max_by(|&a, &b| sm.weights[i][a].total_cmp(&sm.weights[i][b])).unwrap()] as usize;
    // the vertices of each joint (a few thousand say enough of its size and material)
    let step = (sm.pos.len() / 40000).max(1);
    let mut own: Vec<Vec<Vec3>> = vec![vec![]; n];
    let mut mats: Vec<Vec<u32>> = vec![vec![]; n];
    // the triangles of each joint (the one that moves the three corners most), with their material
    let mut tris: Vec<Vec<([Vec3; 3], u32)>> = vec![vec![]; n];
    for t in &sm.tris {
        let moves = |j: u16| t.iter().flat_map(|&i| (0..4).map(move |k| (sm.joints[i as usize][k], sm.weights[i as usize][k]))).filter(|w| w.0 == j).map(|w| w.1).sum::<f32>();
        let most = t.iter().flat_map(|&i| sm.joints[i as usize]).max_by(|&a, &b| moves(a).total_cmp(&moves(b)).then(b.cmp(&a))).unwrap();
        tris[most as usize].push((t.map(|i| at(i as usize)), sm.vmat[t[0] as usize]));
    }
    for i in (0..sm.pos.len()).step_by(step) {
        own[top(i)].push(at(i));
        mats[top(i)].push(sm.vmat[i]);
    }
    let mut of: Vec<usize> = (0..n).collect();
    fn root(of: &[usize], mut j: usize) -> usize {
        while of[j] != j {
            j = of[j];
        }
        j
    }
    for t in &sm.tris {
        let a = root(&of, top(t[0] as usize));
        for &i in t {
            for k in (0..4).filter(|&k| sm.weights[i as usize][k] > 0.0) {
                let b = root(&of, sm.joints[i as usize][k] as usize);
                let a = root(&of, a);
                of[b] = a;
            }
        }
    }
    for (j, p) in parent.iter().enumerate() {
        if let Some(p) = p.filter(|&p| !own[j].is_empty() && !own[p].is_empty()) {
            let (a, b) = (root(&of, p), root(&of, j));
            of[b] = a;
        }
    }
    let mut groups: Vec<Vec<usize>> = vec![];
    for j in (0..n).filter(|&j| own[j].len() >= 8) {
        let r = root(&of, j);
        match groups.iter_mut().find(|g| root(&of, g[0]) == r) {
            Some(g) => g.push(j),
            None => groups.push(vec![j]),
        }
    }
    if groups.len() > MAX_BODIES {
        let size = |g: &Vec<usize>| {
            let (lo, hi) = g.iter().flat_map(|&j| &own[j]).fold((Vec3::MAX, Vec3::MIN), |(l, h), p| (l.min(*p), h.max(*p)));
            (hi - lo).length()
        };
        groups.sort_by(|a, b| size(b).total_cmp(&size(a)));
        groups.truncate(MAX_BODIES);
    }
    // more bones than a body holds: the smallest ends join the bone they hang from (fingers the hand)
    let alone: Vec<usize> = tris.iter().map(|t| t.len()).collect();
    for g in &mut groups {
        let over = |g: &[usize], j: usize| std::iter::successors(parent[j], |&p| parent[p]).find(|p| g.contains(p));
        while g.len() > MAX_BONES {
            let ends = g.iter().filter_map(|&j| Some((j, over(g, j)?))).filter(|&(j, _)| g.iter().all(|&k| over(g, k) != Some(j)));
            let size = |j: usize| {
                let (lo, hi) = own[j].iter().fold((Vec3::MAX, Vec3::MIN), |(l, h), p| (l.min(*p), h.max(*p)));
                (hi - lo).length()
            };
            let Some((j, to)) = ends.min_by(|a, b| size(a.0).total_cmp(&size(b.0))) else { break };
            let (p, m, s) = (std::mem::take(&mut own[j]), std::mem::take(&mut mats[j]), std::mem::take(&mut tris[j]));
            own[to].extend(p);
            mats[to].extend(m);
            tris[to].extend(s);
            g.retain(|&k| k != j);
        }
    }
    groups
        .iter()
        .filter_map(|g| {
            let outside = Outside::new(&g.iter().flat_map(|&j| tris[j].iter().map(|t| t.0)).collect::<Vec<_>>());
            let seen = |t: &[([Vec3; 3], u32)]| -> Vec<Vec3> { samples(t).into_iter().filter(|p| outside.shows(*p)).collect() };
            // (the joint's own surface without that of the ends that joined it, too)
            let own: Vec<[Vec<Vec3>; 2]> = g.iter().map(|&j| [seen(&tris[j]), seen(&tris[j][..alone[j]])]).collect();
            let all: Vec<Vec3> = own.iter().flat_map(|o| o[0].iter().copied()).collect();
            let all: Vec<Vec3> = all.iter().step_by((all.len() / 4000).max(1)).copied().collect();
            let mut bones: Vec<Bone> = g
                .iter()
                .zip(&own)
                .filter_map(|(&joint, own)| {
                    let b = own.iter().filter_map(|o| fit(o, &all, all.len() / 1000)).max_by(|a, b| a.size().total_cmp(&b.size()))?;
                    Some(Bone { joint, frame: rest[joint].inverse() * Mat4::from_translation(b.pos) * Mat4::from_mat3(b.rot), h: b.h, r: b.r, surface: vec![], area: 0.0, facing: (Vec3::ZERO, Mat3::IDENTITY), glow: Vec4::W })
                })
                .collect();
            let shapes: Vec<PosedBone> = bones.iter().map(|b| PosedBone { rot: Mat3::from_mat4(rest[b.joint] * b.frame), pos: (rest[b.joint] * b.frame).w_axis.truncate(), h: b.h, r: b.r }).collect();
            for (i, b) in bones.iter_mut().enumerate() {
                let seen = |p: Vec3| shapes.iter().all(|s| s.dist(p) > 0.0);
                let mut of = std::collections::BTreeMap::<u32, (f32, Vec3)>::new();
                for &([p, q, r], m) in &tris[b.joint] {
                    let (c, n) = ((p + q + r) / 3.0, 0.5 * (q - p).cross(r - p));
                    // (the shapes lie `clear` inside the skin: a side that looks at one from there lights nothing else)
                    if outside.shows(c) && seen(c) && seen(c + n.normalize_or_zero() * (0.25 * b.r + 0.004)) {
                        let o = of.entry(m).or_default();
                        *o = (o.0 + n.length(), o.1 + shapes[i].rot.transpose() * n);
                    }
                }
                b.surface = of.into_iter().map(|(m, (a, n))| (m, a, n)).collect();
                let out = |p: Vec3| shapes.iter().enumerate().all(|(k, s)| k == i || s.dist(p) > 0.0);
                let open: Vec<(Vec3, f32)> = shapes[i].spread().into_iter().filter(|(p, _)| out(*p)).map(|(p, a)| (shapes[i].normal(p), a)).collect();
                b.area = open.iter().map(|p| p.1).sum();
                if b.area > 0.0 {
                    b.facing.0 = open.iter().map(|&(n, a)| n * (a / b.area)).sum();
                    b.facing.1 = open.iter().fold(Mat3::ZERO, |m, &(n, a)| m + Mat3::from_cols(n * n.x, n * n.y, n * n.z) * (a / b.area));
                }
            }
            // (sizes in the joints' own units: `Bone::at` scales them back)
            for b in &mut bones {
                let s = (rest[b.joint] * b.frame).determinant().abs().cbrt();
                (b.h, b.r) = (b.h.map(|h| h / s), b.r / s);
            }
            let size = |b: &Bone| (b.h[0] + b.r) * (b.h[1] + b.r) * b.r;
            bones.sort_by(|a, b| size(b).total_cmp(&size(a)));
            bones.truncate(MAX_BONES);
            let mut m: Vec<u32> = g.iter().flat_map(|&j| mats[j].iter().copied()).collect();
            m.sort_unstable();
            let drawn = g.iter().flat_map(|&j| &tris[j]).fold([u32::MAX, 0], |d, t| [d[0].min(t.1), d[1].max(t.1)]);
            let mat = m.chunk_by(|a, b| a == b).max_by_key(|c| c.len())?[0];
            (!bones.is_empty()).then_some(Body { bones, mat, own_mats: false, drawn })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tube of radius r from a to b with round ends, its vertices split between two joints at the middle.
    fn tube(sm: &mut SkinMesh, a: Vec3, b: Vec3, r: f32, j: [u16; 2]) {
        let (z, l) = ((b - a).normalize(), (b - a).length());
        let x = z.any_orthonormal_vector();
        let y = z.cross(x);
        let v0 = sm.pos.len() as u32;
        let (nu, nv) = (24u32, 40u32);
        for i in 0..=nv {
            // along the profile: a quarter circle, the side, a quarter circle
            let t = i as f32 / nv as f32 * 3.0;
            let (h, w) = match t {
                t if t < 1.0 => (-(t * 1.5708).cos() * r, (t * 1.5708).sin() * r),
                t if t < 2.0 => ((t - 1.0) * l, r),
                t => (l + ((t - 2.0) * 1.5708).sin() * r, ((t - 2.0) * 1.5708).cos() * r),
            };
            for k in 0..nu {
                let (s, c) = (k as f32 / nu as f32 * std::f32::consts::TAU).sin_cos();
                sm.pos.push(a + z * h + (x * c + y * s) * w);
                let f = ((h / l - 0.4) * 5.0).clamp(0.0, 1.0);
                sm.joints.push([j[0], j[1], 0, 0]);
                sm.weights.push([1.0 - f, f, 0.0, 0.0]);
                sm.vmat.push(3);
                if i < nv {
                    let (p, q) = (v0 + i * nu + k, v0 + i * nu + (k + 1) % nu);
                    sm.tris.extend([[p, q, p + nu], [q, q + nu, p + nu]]);
                }
            }
        }
    }

    /// A hand of 30 fingers, more bones than a body holds: the smallest join the hand, which keeps a shape, and
    /// their surface counts as its own, but for what its shape hides.
    #[test]
    fn small_ends_join_their_bone() {
        let mut sm = SkinMesh::default();
        tube(&mut sm, Vec3::ZERO, Vec3::X * 3.48, 0.05, [0, 0]);
        for i in 0..30u16 {
            let (a, l) = (Vec3::new(0.12 * i as f32, 0.03, 0.0), 0.1 + 0.004 * i as f32);
            tube(&mut sm, a, a + Vec3::Y * l, 0.02, [i + 1, i + 1]);
        }
        let rest = vec![Mat4::IDENTITY; 31];
        let parent: Vec<Option<usize>> = (0..31).map(|i| (i > 0).then_some(0)).collect();
        let b = bodies(&sm, &rest, &parent);
        assert_eq!(b.len(), 1);
        assert_eq!(b[0].bones.len(), MAX_BONES);
        assert!(b[0].bones.iter().any(|b| b.joint == 0), "the hand has a shape");
        assert!((1..=7).all(|j| b[0].bones.iter().all(|b| b.joint != j)), "the shortest are the hand's");
        let sum: f32 = b[0].bones.iter().flat_map(|b| &b.surface).map(|s| s.1).sum();
        let all: f32 = sm.tris.iter().map(|t| t.map(|i| sm.pos[i as usize])).map(|[a, b, c]| 0.5 * (b - a).cross(c - a).length()).sum();
        assert!(sum < 1.001 * all && sum > 0.6 * all, "{sum} of {all}");
    }

    /// What lies inside a limb and shows from nowhere outside takes no thickness from its shape.
    #[test]
    fn a_core_inside_leaves_the_shape() {
        let mut sm = SkinMesh::default();
        tube(&mut sm, Vec3::ZERO, Vec3::Y * 0.6, 0.07, [0, 0]);
        let plain = bodies(&sm, &[Mat4::IDENTITY], &[None]);
        tube(&mut sm, Vec3::Y * 0.1, Vec3::Y * 0.5, 0.02, [0, 0]);
        let cored = bodies(&sm, &[Mat4::IDENTITY], &[None]);
        let (a, b) = (&plain[0].bones[0], &cored[0].bones[0]);
        assert!((a.r - b.r).abs() < 0.003 && b.r > 0.8 * 0.07, "{a:?} {b:?}");
    }

    /// Bones of two materials get one each: the surface's mean colour, and an emission that sends off the bone's shape
    /// what the glowing part sends. A body of one material keeps it, and so does one that the table has no room for.
    #[test]
    fn bones_carry_their_surfaces_colour_and_glow() {
        let mut sm = SkinMesh::default();
        tube(&mut sm, Vec3::ZERO, Vec3::Y, 0.07, [0, 1]);
        for i in 0..sm.pos.len() {
            sm.vmat[i] = if sm.pos[i].y > 0.6 { 1 } else { 0 };
        }
        let rest = [Mat4::IDENTITY; 2];
        let new = || bodies(&sm, &rest, &[None, Some(0)]);
        let scene = vec![[1.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.5, 2.0, 4.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0]];
        let (mut b, mut mats) = (new(), scene.clone());
        materials(&mut b, &mut mats);
        assert_eq!((b.len(), mats.len()), (1, 2 + b[0].bones.len()));
        let glow: f32 = sm.tris.iter().filter(|t| sm.vmat[t[0] as usize] == 1).map(|t| t.map(|i| sm.pos[i as usize])).map(|[a, b, c]| 0.5 * (b - a).cross(c - a).length()).sum();
        let sent: f32 = b[0].bones.iter().enumerate().map(|(i, x)| mats[b[0].bone_mat(i) as usize][5] * x.area).sum();
        assert!((sent / (4.0 * glow) - 1.0).abs() < 1e-3, "{sent} of {}", 4.0 * glow);
        for i in 0..b[0].bones.len() {
            let m = mats[b[0].bone_mat(i) as usize];
            assert!((m[0] + m[2] - 1.0).abs() < 1e-4 && (m[3] - 0.5).abs() < 1e-4, "{m:?}");
        }
        let (mut b, mut full) = (new(), vec![scene[0]; MAX_MATS - 1]);
        materials(&mut b, &mut full);
        assert!(full.len() == MAX_MATS - 1 && !b[0].own_mats && b[0].bone_mat(1) == b[0].mat);
    }

    /// A bone over a coated and a bare material has a mean of each value, not of the packed rows: roughness, metal and
    /// coat within the two's, whatever the shares, the coat's roughness that of the only coat, 0 without one.
    #[test]
    fn a_bones_values_lie_within_its_materials() {
        let coated = |rough, metal, coat, coat_rough| {
            let [r, m] = MeshMaterial::pack([rough, metal, coat, coat_rough, 1.0]);
            [1.0, 0.15, 0.0, r, 0.0, 0.0, 0.0, m, 0.0, 0.0, 0.0, 0.0]
        };
        let (orange, green, chrome) = (coated(0.703, 0.453, 1.0, 0.04), coated(0.599, 0.465, 0.0, 0.0), coated(1.0, 1.0, 0.0, 0.0));
        for (one, two) in [(orange, green), (orange, chrome), (green, chrome)] {
            for i in 0..=100 {
                let t = i as f32 / 100.0;
                let mut sm = SkinMesh::default();
                tube(&mut sm, Vec3::ZERO, Vec3::Y, 0.07, [0, 0]);
                let mut b = bodies(&sm, &[Mat4::IDENTITY], &[None]);
                for x in &mut b[0].bones {
                    x.surface = vec![(0, 0.3 * t, Vec3::ZERO), (1, 0.3 * (1.0 - t), Vec3::ZERO)];
                }
                let mut mats = vec![one, two];
                materials(&mut b, &mut mats);
                assert!(mats.len() > 2);
                let (p, q) = (MeshMaterial::unpack(&one), MeshMaterial::unpack(&two));
                for m in &mats[2..] {
                    let v = MeshMaterial::unpack(m);
                    for k in 0..3 {
                        let mean = t * p[k] + (1.0 - t) * q[k];
                        assert!((v[k] - mean).abs() < 0.0021, "share {t}: value {k} is {}, not {mean}", v[k]);
                    }
                    let cr = if p[2].max(q[2]) * t > 0.0 { p[3] } else { 0.0 };
                    assert!((v[3] - cr).abs() < 1e-4, "share {t}: the coat's roughness is {}, not {cr}", v[3]);
                }
            }
        }
    }

    /// A strip along one side of a limb sends its light to that side, twice as much as an even glow at most and none
    /// behind, and the same in all; strips all round stay an even glow. It turns with the bone.
    #[test]
    fn a_bones_glow_faces_its_strips_way() {
        let scene = vec![[1.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.5, 2.0, 4.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0]];
        let limb = |lit: &dyn Fn(Vec3) -> bool| {
            let mut sm = SkinMesh::default();
            tube(&mut sm, Vec3::ZERO, Vec3::Y, 0.07, [0, 0]);
            for t in sm.tris.clone() {
                let c = t.iter().map(|&i| sm.pos[i as usize]).sum::<Vec3>() / 3.0;
                sm.vmat[t[0] as usize] = lit(c) as u32;
            }
            let mut b = bodies(&sm, &[Mat4::IDENTITY], &[None]);
            materials(&mut b, &mut scene.clone());
            assert!(b[0].own_mats);
            b.remove(0).bones.remove(0)
        };
        for turn in [0.0f32, 1.0] {
            let to = Mat3::from_rotation_y(turn);
            let one = limb(&|c| c.x > 0.05);
            let at = one.at(&[Mat4::from_mat3(to)]);
            let share = |n: Vec3| one.glow.truncate().dot(at.rot.transpose() * n) + one.glow.w;
            assert!(share(to * Vec3::X) > 1.8 && share(to * -Vec3::X) < 0.1, "{} {}", share(to * Vec3::X), share(to * -Vec3::X));
            let all: f32 = at.spread().iter().map(|&(p, a)| share(at.rot * at.normal(p)) * a).sum::<f32>() / at.spread().iter().map(|p| p.1).sum::<f32>();
            assert!((all - 1.0).abs() < 1e-3, "{all}");
            assert!(at.spread().iter().all(|&(p, _)| share(at.rot * at.normal(p)) > -1e-4));
        }
        let round = limb(&|c| (c.y - 0.5).abs() < 0.2);
        assert!(round.glow.truncate().length() < 0.1 && (round.glow.w - 1.0).abs() < 0.01, "{}", round.glow);
    }

    /// Two limbs of two bones each, neither hanging from the other: two bodies whose shapes lie inside the surface at
    /// rest and bent, fill most of its width, and close at the joint.
    #[test]
    fn bones_lie_inside_the_skin() {
        let mut sm = SkinMesh::default();
        tube(&mut sm, Vec3::ZERO, Vec3::Y, 0.07, [0, 1]);
        tube(&mut sm, Vec3::new(3.0, 0.2, 0.0), Vec3::new(3.6, 0.9, 0.3), 0.05, [2, 3]);
        // (joints in units of their own)
        let bind = [0.01, 0.01, 1.0, 1.0].map(|s| Mat4::from_scale(Vec3::splat(s)));
        for i in 0..sm.pos.len() {
            let j = sm.joints[i][0] as usize;
            sm.pos[i] /= bind[j].x_axis.x;
        }
        let rest = bind;
        // (one body where the second limb hangs from the first)
        assert_eq!(bodies(&sm, &rest, &[None, Some(0), Some(0), Some(2)]).len(), 1);
        let b = bodies(&sm, &rest, &[None, Some(0), None, Some(2)]);
        assert_eq!(b.len(), 2);
        assert!(b.iter().all(|b| b.bones.len() == 2 && b.mat == 3), "{b:?}");
        for bend in [0.0f32, 0.3] {
            let knee = Mat4::from_translation(Vec3::Y * 0.5) * Mat4::from_rotation_x(bend) * Mat4::from_translation(Vec3::Y * -0.5);
            let m = [rest[0], knee * rest[1], rest[2], rest[3]];
            for b in &b {
                let posed: Vec<PosedBone> = b.bones.iter().map(|b| b.at(&m)).collect();
                let d = |p: Vec3| posed.iter().map(|b| b.dist(p)).fold(f32::MAX, f32::min);
                let mut far = 0.0f32;
                for i in (0..sm.pos.len()).filter(|&i| b.bones.iter().any(|b| b.joint == sm.joints[i][0] as usize)) {
                    let p = (0..2).map(|k| m[sm.joints[i][k] as usize].transform_point3(sm.pos[i]) * sm.weights[i][k]).sum::<Vec3>();
                    let v = d(p);
                    assert!(v > -0.004, "bend {bend}: skin {v} inside a bone");
                    far = far.max(v);
                }
                assert!(far < 0.045, "bend {bend}: a bone {far} short of the skin");
                assert!(posed.iter().all(|b| b.r > 0.035));
            }
            let limb: Vec<PosedBone> = b.iter().find(|b| b.bones[0].joint < 2).unwrap().bones.iter().map(|b| b.at(&m)).collect();
            assert!(limb.iter().all(|b| b.dist(Vec3::Y * 0.5) < 0.0), "bend {bend}: open at the joint {limb:?}");
        }
    }
}
