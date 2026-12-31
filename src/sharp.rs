//! Sharp corners in the clipmap's bricks: a brick's distances, read linearly between voxels, are exact beside a flat face
//! but not where faces meet, where the distance is the least or the greatest of theirs. So beside its distances a slot
//! holds, per block of 2³ voxel cells, which planes the surface near it lies in (at most PLANES) and which of the regions
//! they cut the block into are solid (`Record`): a point's side of each plane gives its region, so inside or outside,
//! and the least way over planes into a region of the other kind is a bound on its distance, exact beside the faces and
//! at every edge and corner the planes make, inside or outside ones or both at once.
//!
//! The clipmap's composite (shaders/clip_composite.wgsl) makes the records from the triangles; this is the same on the
//! CPU, which the tests check against the true distance.

use bevy::math::Vec3;

use crate::fields::{Bvh, MeshSrc};

/// planes a record holds at most
pub const PLANES: usize = 4;
/// voxels: the faces within this of a block make its record, so its distances are bounds up to it
pub const REACH: f32 = 1.0;
/// m: solids thinner than this are widened to it about their middle, that a march's steps keep a sample inside
/// (lookup.wgsl SH_WALL)
pub const THIN: f32 = 0.0625;
/// voxels: faces nearer to one plane than this are one
const SAME: f32 = 0.03;
/// voxels: strips of a face narrower than this may be missing, and faces left out of the planes may lie this far from
/// the record's surface
const SLACK: f32 = 0.12;
/// most planes met near a block before it is crowded
const CANDS: usize = 12;

/// The fields' triangles for the composite (clip_composite.wgsl `gather`), vec4 words: per field (its tree's first word, its
/// nodes, its triangles' first word, -); per tree node two (least corner, the node past its subtree) and (greatest
/// corner, a leaf's first triangle << 3 | their number; 0: an inner node); per triangle its corners, in the trees' order.
#[derive(Default)]
pub struct Faces {
    fields: Vec<[u32; 4]>,
    words: Vec<[u32; 4]>,
}

impl Faces {
    /// The next field's triangles.
    pub fn add(&mut self, m: Option<&MeshSrc>) {
        let corners = |t: &[u32; 3]| t.map(|i| m.unwrap().positions[i as usize]);
        // (those the bake takes: bake.rs)
        let tris: Vec<[Vec3; 3]> = m.map_or(vec![], |m| m.indices.iter().map(corners).filter(|[a, b, c]| (*b - *a).cross(*c - *a).length_squared() > 1e-16).collect());
        let tree = Bvh::new(tris.iter().map(|[a, b, c]| (a.min(*b).min(*c), a.max(*b).max(*c))).collect());
        let (nodes, items) = tree.flat();
        let v = |p: Vec3, w: usize| [p.x.to_bits(), p.y.to_bits(), p.z.to_bits(), w as u32];
        let at = self.words.len();
        self.fields.push([at as u32, nodes.len() as u32, (at + 2 * nodes.len()) as u32, 0]);
        for (lo, hi, skip, first, n) in nodes {
            self.words.extend([v(lo, skip), v(hi, if n > 0 { first << 3 | n } else { 0 })]);
        }
        self.words.extend(items.iter().flat_map(|&i| tris[i]).map(|p| v(p, 0)));
    }

    /// The words, the fields' first.
    pub fn data(&self) -> Vec<[u32; 4]> {
        let n = self.fields.len() as u32;
        self.fields.iter().map(|f| [f[0] + n, f[1], f[2] + n, 0]).chain(self.words.iter().copied()).collect()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Tri {
    pub p: [Vec3; 3],
    /// unit normal
    pub n: Vec3,
    /// its instance
    pub inst: u32,
}

impl Tri {
    pub fn new(a: Vec3, b: Vec3, c: Vec3, inst: u32) -> Self {
        Self { p: [a, b, c], n: (b - a).cross(c - a).normalize(), inst }
    }
}

/// A block's surface: planes (normal, offset: n·p - offset is a point's height over it) and per region a bit, 1 solid; the
/// region's number has bit i where the point is over plane i.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Record {
    pub planes: [(Vec3, f32); PLANES],
    pub solid: u16,
}

impl Record {
    /// The signed distance at p, a bound on it (up to REACH), as far as the planes tell.
    pub fn eval(&self, p: Vec3) -> f32 {
        let s = self.planes.map(|(n, o)| n.dot(p) - o);
        let r = (0..PLANES).fold(0, |r, i| r | ((s[i] > 0.0) as usize) << i);
        let here = self.solid >> r & 1;
        let mut best = f32::INFINITY;
        for flip in 1..1 << PLANES {
            if self.solid >> (r ^ flip) & 1 != here {
                best = best.min((0..PLANES).filter(|i| flip >> i & 1 != 0).fold(0.0, |m, i| m.max(s[i].abs())));
            }
        }
        if here == 1 { -best } else { best }
    }
}

/// The distance a lookup takes at a point: d the voxels' there, v the record's (`Record::eval`), voxel h. The record's near
/// the surface; from half a voxel on it goes over to the voxels', which no more than REACH may fall short of.
pub fn join(d: f32, v: f32, h: f32) -> f32 {
    let (s, a) = (if v < 0.0 { -1.0 } else { 1.0 }, v.abs().min(REACH * h));
    let far = (d * s).max(a);
    s * (a + (far - a) * (2.0 * a / h - 1.0).clamp(0.0, 1.0))
}

/// A convex polygon in a box, cut by planes.
#[derive(Clone, Copy)]
struct Poly {
    v: [Vec3; 14],
    n: usize,
}

impl Poly {
    fn new(p: &[Vec3]) -> Self {
        let mut v = [Vec3::ZERO; 14];
        v[..p.len()].copy_from_slice(p);
        Self { v, n: p.len() }
    }
    /// what of it has n·p > o
    fn cut(&self, n: Vec3, o: f32) -> Self {
        let mut out = Self { v: self.v, n: 0 };
        for i in 0..self.n {
            let (a, b) = (self.v[i], self.v[(i + 1) % self.n]);
            let (da, db) = (n.dot(a) - o, n.dot(b) - o);
            if da > 0.0 && out.n < 14 {
                out.v[out.n] = a;
                out.n += 1;
            }
            if (da > 0.0) != (db > 0.0) && out.n < 14 {
                out.v[out.n] = a + (b - a) * (da / (da - db));
                out.n += 1;
            }
        }
        out
    }
    fn boxed(&self, lo: Vec3, hi: Vec3) -> Self {
        let mut p = *self;
        for a in [Vec3::X, Vec3::Y, Vec3::Z] {
            p = p.cut(a, a.dot(lo)).cut(-a, -a.dot(hi));
        }
        p
    }
    fn area(&self) -> f32 {
        (1..self.n.max(1) - (self.n > 0) as usize).map(|i| (self.v[i] - self.v[0]).cross(self.v[i + 1] - self.v[0])).fold(Vec3::ZERO, |a, b| a + b).length() * 0.5
    }
    fn middle(&self) -> Vec3 {
        self.v[..self.n].iter().fold(Vec3::ZERO, |a, b| a + *b) / self.n as f32
    }
}

/// Why a block has no record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Not {
    /// too many planes
    Crowded,
    /// a face ends where none of the planes cuts it
    Ends,
    /// faces left out lie off the record's surface
    Off,
    /// the faces disagree about a region, or with the field
    Torn,
}

/// The record of the block lo .. hi (voxel h) from the triangles near it; `inside(k)`: whether instance k of `insts` holds the block's
/// middle, asked where none of its faces is near; `voxels`: samples of the clipmap's distance in the block.
pub fn record(tris: &[Tri], insts: &[u32], lo: Vec3, hi: Vec3, h: f32, inside: impl Fn(u32) -> bool, voxels: &[(Vec3, f32)]) -> Result<Record, Not> {
    let (a, b) = (lo - REACH * h, hi + REACH * h);
    let mid = (lo + hi) * 0.5;
    // the planes near, each with the area of its faces in the box
    let mut planes: Vec<(Vec3, f32, f32)> = vec![];
    let mut of: Vec<(usize, Poly, u32, bool)> = vec![]; // per piece: plane, polygon, instance, faces along the plane's normal
    for t in tris {
        let p = Poly::new(&t.p).boxed(a, b);
        let s = p.area();
        if p.n < 3 || s < 1e-4 * h * h {
            continue;
        }
        let c = p.middle();
        let k = planes.iter().position(|q| q.0.dot(t.n).abs() > 0.9998 && (q.0.dot(c) - q.1).abs() < SAME * h);
        let k = match k {
            Some(k) => k,
            None => {
                if planes.len() == CANDS {
                    return Err(Not::Crowded);
                }
                planes.push((t.n, t.n.dot(c), 0.0));
                planes.len() - 1
            }
        };
        planes[k].2 += s;
        of.push((k, p, t.inst, planes[k].0.dot(t.n) > 0.0));
    }
    // those of the most area
    let mut order: Vec<usize> = (0..planes.len()).collect();
    order.sort_by(|&i, &j| planes[j].2.total_cmp(&planes[i].2));
    let n = order.len().min(PLANES);
    let mut rec = Record { planes: [(Vec3::Y, mid.y + 100.0 * h); PLANES], solid: 0 };
    for i in 0..n {
        rec.planes[i] = (planes[order[i]].0, planes[order[i]].1);
    }
    let least = SLACK * h * (b - a).max_element();
    // plane i's part in the box between the regions r and r | 1 << i
    let pl = rec.planes;
    let part = |i: usize, r: usize, p: Poly| -> Poly {
        (0..n).filter(|&j| j != i).fold(p, |p, j| if r >> j & 1 == 1 { p.cut(pl[j].0, pl[j].1) } else { p.cut(-pl[j].0, -pl[j].1) })
    };
    let mut whole = [[0f32; 16]; PLANES];
    for i in 0..n {
        let (pn, po) = rec.planes[i];
        let c = mid - pn * (pn.dot(mid) - po);
        let u = if pn.x.abs() < 0.9 { Vec3::X } else { Vec3::Y }.cross(pn).normalize();
        let w = pn.cross(u);
        let l = 4.0 * (b - a).max_element();
        let sheet = Poly::new(&[c - u * l - w * l, c + u * l - w * l, c + u * l + w * l, c - u * l + w * l]).boxed(a, b);
        for r in (0..1 << n).filter(|r| r >> i & 1 == 0) {
            whole[i][r] = part(i, r, sheet).area();
        }
    }
    for &k in insts {
        if !of.iter().any(|p| p.2 == k) {
            if inside(k) {
                rec.solid = u16::MAX;
            }
            continue;
        }
        // 1 outside, 2 solid
        let mut is = [0u8; 16];
        let mut open = [[false; 16]; PLANES];
        for i in 0..n {
            for r in (0..1 << n).filter(|r| r >> i & 1 == 0) {
                let full = whole[i][r];
                if full < least {
                    continue;
                }
                let mut s = [0f32; 2];
                for (_, p, _, along) in of.iter().filter(|p| p.2 == k && p.0 == order[i]) {
                    s[*along as usize] += part(i, r, *p).area();
                }
                if s[0] + s[1] < least {
                    open[i][r] = true;
                    continue;
                }
                if s[0].max(s[1]) < full - least {
                    return Err(Not::Ends);
                }
                let up = r | 1 << i;
                if s[1] >= least {
                    is[up] |= 1;
                    is[r] |= 2;
                }
                if s[0] >= least {
                    is[up] |= 2;
                    is[r] |= 1;
                }
            }
        }
        for v in is.iter_mut() {
            if *v == 3 {
                *v = 2;
            }
        }
        // regions with no face between them are one; a region too small to tell goes with a neighbour
        for loose in [false, true] {
            for _ in 0..PLANES {
                for i in 0..n {
                    for r in (0..1 << n).filter(|r| r >> i & 1 == 0) {
                        let up = r | 1 << i;
                        if open[i][r] || loose && whole[i][r] < least {
                            if is[r] == 0 {
                                is[r] = is[up];
                            } else if is[up] == 0 {
                                is[up] = is[r];
                            } else if is[r] != is[up] && !loose {
                                return Err(Not::Torn);
                            }
                        }
                    }
                }
            }
        }
        for r in 0..16 {
            if is[r & ((1 << n) - 1)] == 2 {
                rec.solid |= 1 << r;
            }
        }
    }
    // the clipmap's voxels: what it holds as solid (space nothing sees into) is; solid it holds as open is a sheet's back
    for &(p, d) in voxels {
        let r = (0..PLANES).fold(0, |r, i| r | ((rec.planes[i].0.dot(p) - rec.planes[i].1 > 0.0) as usize) << i);
        if d <= -0.9 * h && rec.solid >> r & 1 == 0 {
            // (every number of it: unused planes)
            for q in 0..16 {
                if (q ^ r) & ((1 << n) - 1) == 0 {
                    rec.solid |= 1 << q;
                }
            }
        } else if d >= 0.9 * h && rec.solid >> r & 1 == 1 {
            return Err(Not::Torn);
        }
    }
    // the faces left out
    for (k, p, ..) in &of {
        if !order[..n].contains(k) && p.v[..p.n].iter().any(|&v| rec.eval(v).abs() > SLACK * h) {
            return Err(Not::Off);
        }
    }
    // thin solids
    let thin = THIN.min(1.75 * h);
    for i in 0..n {
        for j in i + 1..n {
            let ((ni, oi), (nj, oj)) = (rec.planes[i], rec.planes[j]);
            let c = ni.dot(nj);
            // their heights along plane i's normal
            let (xi, xj) = (oi, c.signum() * oj);
            let w = (xi - xj).abs();
            if c.abs() < 0.98 || w >= thin {
                continue;
            }
            // a point between them is over plane i, over plane j
            let (bi, bj) = ((xi < xj) as usize, ((xi > xj) == (c > 0.0)) as usize);
            let solid = |r: usize, x: usize, y: usize| rec.solid >> (r & !(1 << i | 1 << j) | x << i | y << j) & 1 == 1;
            if (0..16).any(|r| solid(r, bi, bj) && !solid(r, 1 - bi, bj) && !solid(r, bi, 1 - bj)) {
                let e = 0.5 * (thin - w);
                rec.planes[i].1 += if bi == 0 { e } else { -e };
                rec.planes[j].1 += if bj == 0 { e } else { -e };
            }
        }
    }
    Ok(rec)
}
