//! Exact triangle BVH for the path-traced reference (reference.rs / shaders/reference.wgsl).
//!
//! Binned-SAH BVH2 over triangle bounds (16 bins on the longest centroid axis, leaves of at most 8 triangles,
//! subtrees over 32k triangles built in parallel with rayon). It is only an acceleration structure for exact
//! ray/triangle tests, so its quality affects speed, never the image.
//!
//! GPU layout (2 × vec4 per node): (min.xyz, first), (max.xyz, count) with `first`/`count` stored as u32 bits.
//! count = 0: interior node whose children are nodes `first` and `first + 1`; otherwise a leaf over triangles
//! [first, first + count) of `order` (the triangle permutation the caller writes its triangle data in).

use bevy::math::Vec3;

const BINS: usize = 16;
const MAX_LEAF: usize = 8;
const MAX_DEPTH: u32 = 60; // the shader's traversal stack holds 64 entries
const PAR: usize = 32 * 1024;

#[derive(Clone, Copy)]
struct Aabb {
    lo: Vec3,
    hi: Vec3,
}

impl Aabb {
    const EMPTY: Self = Self { lo: Vec3::splat(f32::INFINITY), hi: Vec3::splat(f32::NEG_INFINITY) };
    fn grow(&mut self, b: &Aabb) {
        self.lo = self.lo.min(b.lo);
        self.hi = self.hi.max(b.hi);
    }
    fn grow_p(&mut self, p: Vec3) {
        self.lo = self.lo.min(p);
        self.hi = self.hi.max(p);
    }
    fn area(&self) -> f32 {
        let d = (self.hi - self.lo).max(Vec3::ZERO);
        d.x * d.y + d.y * d.z + d.z * d.x
    }
}

enum Node {
    Leaf { b: Aabb, first: u32, count: u32 },
    Inner { b: Aabb, l: Box<Node>, r: Box<Node> },
}

pub struct Bvh {
    /// 8 floats per node (see the module docs)
    pub nodes: Vec<[f32; 8]>,
    /// triangle permutation: leaf ranges index into it
    pub order: Vec<u32>,
    pub depth: u32,
}

struct Ctx<'a> {
    boxes: &'a [Aabb],
    cent: &'a [Vec3],
}

/// `tris`: triangle vertex positions.
pub fn build(tris: &[[Vec3; 3]]) -> Bvh {
    let boxes: Vec<Aabb> = tris
        .iter()
        .map(|t| {
            let mut b = Aabb::EMPTY;
            t.iter().for_each(|p| b.grow_p(*p));
            b
        })
        .collect();
    let cent: Vec<Vec3> = boxes.iter().map(|b| (b.lo + b.hi) * 0.5).collect();
    let mut order: Vec<u32> = (0..tris.len() as u32).collect();
    let ctx = Ctx { boxes: &boxes, cent: &cent };
    let mut depth = 0;
    let mut nodes = vec![[0.0; 8]];
    assert!(!tris.is_empty(), "BVH over no triangles");
    let root = build_rec(&ctx, &mut order, 0, 0);
    flatten(&root, 0, &mut nodes, 1, &mut depth);
    Bvh { nodes, order, depth }
}

fn pack(b: &Aabb, first: u32, count: u32) -> [f32; 8] {
    [b.lo.x, b.lo.y, b.lo.z, f32::from_bits(first), b.hi.x, b.hi.y, b.hi.z, f32::from_bits(count)]
}

fn flatten(n: &Node, at: usize, nodes: &mut Vec<[f32; 8]>, d: u32, depth: &mut u32) {
    *depth = (*depth).max(d);
    match n {
        Node::Leaf { b, first, count } => nodes[at] = pack(b, *first, *count),
        Node::Inner { b, l, r } => {
            let c = nodes.len();
            nodes.push([0.0; 8]);
            nodes.push([0.0; 8]);
            nodes[at] = pack(b, c as u32, 0);
            flatten(l, c, nodes, d + 1, depth);
            flatten(r, c + 1, nodes, d + 1, depth);
        }
    }
}

fn build_rec(ctx: &Ctx, idx: &mut [u32], offset: u32, depth: u32) -> Node {
    let n = idx.len();
    let mut b = Aabb::EMPTY;
    let mut cb = Aabb::EMPTY;
    for &i in idx.iter() {
        b.grow(&ctx.boxes[i as usize]);
        cb.grow_p(ctx.cent[i as usize]);
    }
    let leaf = |idx: &[u32]| Node::Leaf { b, first: offset, count: idx.len() as u32 };
    if n <= 2 || depth >= MAX_DEPTH {
        return leaf(idx);
    }
    let ext = cb.hi - cb.lo;
    let axis = if ext.x >= ext.y && ext.x >= ext.z { 0 } else if ext.y >= ext.z { 1 } else { 2 };
    let mut mid = 0;
    if ext[axis] > 0.0 {
        let scale = BINS as f32 / ext[axis];
        let bin_of = |i: u32| (((ctx.cent[i as usize][axis] - cb.lo[axis]) * scale) as usize).min(BINS - 1);
        let mut bins = [(Aabb::EMPTY, 0usize); BINS];
        for &i in idx.iter() {
            let k = bin_of(i);
            bins[k].0.grow(&ctx.boxes[i as usize]);
            bins[k].1 += 1;
        }
        // sweep: right-side areas/counts, then the best split
        let mut ra = [0.0f32; BINS];
        let mut rn = [0usize; BINS];
        let (mut acc, mut cnt) = (Aabb::EMPTY, 0);
        for k in (1..BINS).rev() {
            acc.grow(&bins[k].0);
            cnt += bins[k].1;
            ra[k] = acc.area();
            rn[k] = cnt;
        }
        let (mut acc, mut cnt) = (Aabb::EMPTY, 0);
        let (mut best, mut best_k) = (f32::INFINITY, 0);
        for k in 1..BINS {
            acc.grow(&bins[k - 1].0);
            cnt += bins[k - 1].1;
            if cnt == 0 || rn[k] == 0 {
                continue;
            }
            let c = acc.area() * cnt as f32 + ra[k] * rn[k] as f32;
            if c < best {
                best = c;
                best_k = k;
            }
        }
        // SAH: traversal step ~1 triangle test
        let pa = b.area().max(1e-30);
        if best_k > 0 && (n > MAX_LEAF || 1.0 + best / pa < n as f32) {
            // partition in place: bins below best_k first
            let (mut i, mut j) = (0, n);
            while i < j {
                if bin_of(idx[i]) < best_k {
                    i += 1;
                } else {
                    j -= 1;
                    idx.swap(i, j);
                }
            }
            mid = i;
        } else if n <= MAX_LEAF {
            return leaf(idx);
        }
    } else if n <= MAX_LEAF {
        return leaf(idx);
    }
    if mid == 0 || mid == n {
        // coincident centroids (or no useful split): halve by position along the axis
        idx.sort_unstable_by(|a, c| ctx.cent[*a as usize][axis].total_cmp(&ctx.cent[*c as usize][axis]));
        mid = n / 2;
    }
    let (l, r) = idx.split_at_mut(mid);
    let off_r = offset + mid as u32;
    let (ln, rn) = if n > PAR {
        rayon::join(|| build_rec(ctx, l, offset, depth + 1), || build_rec(ctx, r, off_r, depth + 1))
    } else {
        (build_rec(ctx, l, offset, depth + 1), build_rec(ctx, r, off_r, depth + 1))
    };
    Node::Inner { b, l: Box::new(ln), r: Box::new(rn) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Brute-force closest hit vs BVH traversal (CPU mirror of the shader's loop) on a random soup.
    #[test]
    fn bvh_matches_brute_force() {
        let mut s = 12345u32;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s as f32 / u32::MAX as f32
        };
        let tris: Vec<[Vec3; 3]> = (0..5000)
            .map(|_| {
                let c = Vec3::new(rnd(), rnd(), rnd()) * 10.0;
                [c, c + Vec3::new(rnd(), rnd(), rnd()) * 0.5, c + Vec3::new(rnd(), rnd(), rnd()) * 0.5]
            })
            .collect();
        let bvh = build(&tris);
        let mut seen = vec![false; tris.len()];
        bvh.order.iter().for_each(|&i| seen[i as usize] = true);
        assert!(seen.iter().all(|x| *x), "order is a permutation");
        for _ in 0..500 {
            let ro = Vec3::new(rnd(), rnd(), rnd()) * 12.0 - 1.0;
            let rd = (Vec3::new(rnd(), rnd(), rnd()) - 0.5).normalize();
            let brute = tris.iter().filter_map(|t| hit(ro, rd, t)).fold(f32::INFINITY, f32::min);
            let mut best = f32::INFINITY;
            let mut stack = vec![0usize];
            while let Some(ni) = stack.pop() {
                let n = bvh.nodes[ni];
                let (lo, hi) = (Vec3::new(n[0], n[1], n[2]), Vec3::new(n[4], n[5], n[6]));
                let t0 = (lo - ro) / rd;
                let t1 = (hi - ro) / rd;
                if t0.min(t1).max_element().max(0.0) > t0.max(t1).min_element().min(best) {
                    continue;
                }
                let (first, count) = (n[3].to_bits() as usize, n[7].to_bits() as usize);
                if count > 0 {
                    for k in first..first + count {
                        if let Some(t) = hit(ro, rd, &tris[bvh.order[k] as usize]) {
                            best = best.min(t);
                        }
                    }
                } else {
                    stack.extend([first, first + 1]);
                }
            }
            assert_eq!(best, brute);
        }
    }

    fn hit(ro: Vec3, rd: Vec3, t: &[Vec3; 3]) -> Option<f32> {
        let (e1, e2) = (t[1] - t[0], t[2] - t[0]);
        let p = rd.cross(e2);
        let det = e1.dot(p);
        if det == 0.0 {
            return None;
        }
        let tv = ro - t[0];
        let u = tv.dot(p) / det;
        let q = tv.cross(e1);
        let v = rd.dot(q) / det;
        let tt = e2.dot(q) / det;
        (u >= 0.0 && v >= 0.0 && u + v <= 1.0 && tt > 0.0).then_some(tt)
    }
}
