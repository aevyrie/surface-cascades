//! Skinned meshes (glTF skins). Primary visibility draws the mesh itself, skinned in the raster pass's vertex stage
//! (raster.wgsl `vs_skin`, linear-blend skinning by the joint matrices of Bevy's animation). Every other consumer
//! sees the mesh as a few rigid parts: at load the triangles are partitioned by dominant joint into segments, each
//! segment's open cuts are capped, and the segment becomes a mesh mover in its joint's bind frame
//! (scenes/gltf_scene.rs), posed every frame by the joint's world transform: its distance field occludes, shadows
//! and bounces like any mover's. The segments carry no probes: the skin reads the world probes. Where a joint bends,
//! neighbouring segments overlap on the inside of the bend and open a gap on the outside (docs/ALGORITHM.md, Skinned
//! meshes).

use bevy::math::{Mat4, Vec3};
use std::collections::HashMap;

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

/// The rigid-segment error check: (vertex, its segment's joint) pairs; a vertex on a segment cut appears once per
/// segment.
#[derive(Clone)]
pub struct RigidCheck {
    pos: Vec<Vec3>,
    joints: Vec<[u16; 4]>,
    weights: Vec<[f32; 4]>,
    seg: Vec<u16>,
}

impl RigidCheck {
    /// The largest distance between a vertex's skinned position (Σ wⱼ Mⱼ v) and where its segment's joint alone moves
    /// it (M_seg v), for joint matrices `m` (joint world × inverse bind).
    pub fn max_error(&self, m: &[Mat4]) -> f32 {
        let mut e = 0f32;
        for k in 0..self.pos.len() {
            let v = self.pos[k];
            let (j, w) = (self.joints[k], self.weights[k]);
            let s = (0..4).fold(Vec3::ZERO, |a, i| a + w[i] * m[j[i] as usize].transform_point3(v));
            e = e.max((s - m[self.seg[k] as usize].transform_point3(v)).length());
        }
        e
    }
}

impl SkinMesh {
    /// The error check for segments (joint, triangles) as `segments` returns them.
    pub fn rigid_check(&self, segs: &[(usize, Vec<usize>)]) -> RigidCheck {
        let mut c = RigidCheck { pos: vec![], joints: vec![], weights: vec![], seg: vec![] };
        for (j, tris) in segs {
            let mut vs: Vec<u32> = tris.iter().flat_map(|&t| self.tris[t]).collect();
            vs.sort_unstable();
            vs.dedup();
            for v in vs {
                c.pos.push(self.pos[v as usize]);
                c.joints.push(self.joints[v as usize]);
                c.weights.push(self.weights[v as usize]);
                c.seg.push(*j as u16);
            }
        }
        c
    }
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

    fn area(&self, t: usize) -> f32 {
        let [a, b, c] = self.tris[t].map(|i| self.pos[i as usize]);
        0.5 * (b - a).cross(c - a).length()
    }

    /// Joint of triangle t: the largest weight summed over its vertices.
    fn dominant(&self, t: usize) -> usize {
        let mut acc: [(u16, f32); 12] = [(u16::MAX, 0.0); 12];
        for &v in &self.tris[t] {
            for k in 0..4 {
                let (j, w) = (self.joints[v as usize][k], self.weights[v as usize][k]);
                if w <= 0.0 {
                    continue;
                }
                if let Some(e) = acc.iter_mut().find(|e| e.0 == j || e.0 == u16::MAX) {
                    *e = (j, e.1 + w);
                }
            }
        }
        acc.iter().filter(|e| e.0 != u16::MAX).max_by(|a, b| a.1.total_cmp(&b.1)).map_or(0, |e| e.0 as usize)
    }

    /// Triangles grouped by dominant joint: (joint, triangles). A segment with less than `min_frac` of the surface
    /// area joins its nearest ancestor's segment (`parent`: parent joint), and while there are more than `max`, the
    /// smallest does.
    pub fn segments(&self, parent: &[Option<usize>], max: usize, min_frac: f32) -> Vec<(usize, Vec<usize>)> {
        let mut segs: HashMap<usize, (f32, Vec<usize>)> = HashMap::new();
        for t in 0..self.tris.len() {
            let e = segs.entry(self.dominant(t)).or_default();
            e.0 += self.area(t);
            e.1.push(t);
        }
        let total: f32 = segs.values().map(|s| s.0).sum();
        loop {
            // smallest first (ties: lowest joint), so the result does not depend on the map's order
            let Some((&j, s)) = segs.iter().min_by(|a, b| a.1 .0.total_cmp(&b.1 .0).then(a.0.cmp(b.0))) else { break };
            if segs.len() <= 1 || (s.0 >= min_frac * total && segs.len() <= max) {
                break;
            }
            // nearest ancestor with a segment, else the largest segment
            let mut a = parent.get(j).copied().flatten();
            while let Some(k) = a {
                if segs.contains_key(&k) {
                    break;
                }
                a = parent.get(k).copied().flatten();
            }
            let to = a.unwrap_or_else(|| *segs.iter().filter(|e| *e.0 != j).max_by(|x, y| x.1 .0.total_cmp(&y.1 .0).then(y.0.cmp(x.0))).unwrap().0);
            let (area, tris) = segs.remove(&j).unwrap();
            let e = segs.get_mut(&to).unwrap();
            e.0 += area;
            e.1.extend(tris);
        }
        let mut out: Vec<(usize, Vec<usize>)> = segs.into_iter().map(|(j, s)| (j, s.1)).collect();
        out.sort_by_key(|s| s.0);
        out
    }

    /// Triangles `tris` transformed by `m`, with every boundary loop (where the segment was cut from its
    /// neighbours) closed by a fan about the loop's centroid, so the segment is a closed surface for the field's
    /// sign.
    pub fn closed(&self, tris: &[usize], m: Mat4) -> Vec<[Vec3; 3]> {
        // weld by position (glTF splits vertices at normal / uv seams)
        let mut id: HashMap<[i32; 3], u32> = HashMap::new();
        let mut pts: Vec<Vec3> = vec![];
        let mut weld = |p: Vec3| {
            let k = (p * 1e5).round().as_ivec3().to_array();
            *id.entry(k).or_insert_with(|| {
                pts.push(p);
                pts.len() as u32 - 1
            })
        };
        let wt: Vec<[u32; 3]> = tris.iter().map(|&t| self.tris[t].map(|v| weld(self.pos[v as usize]))).filter(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2]).collect();
        let mut edges: HashMap<(u32, u32), i32> = HashMap::new();
        for t in &wt {
            for k in 0..3 {
                *edges.entry((t[k], t[(k + 1) % 3])).or_default() += 1;
            }
        }
        // boundary edge a -> b: no triangle runs b -> a (in order, so the loops do not depend on the map's order)
        let mut bnd: Vec<(u32, u32)> = edges.keys().filter(|e| !edges.contains_key(&(e.1, e.0))).copied().collect();
        bnd.sort();
        let mut next: std::collections::BTreeMap<u32, u32> = Default::default();
        for (a, b) in bnd {
            next.insert(a, b);
        }
        let mut out: Vec<[Vec3; 3]> = wt.iter().map(|t| t.map(|v| m.transform_point3(pts[v as usize]))).collect();
        loop {
            let Some(start) = next.keys().next().copied() else { break };
            let mut lp = vec![start];
            let mut v = next.remove(&start).unwrap();
            while v != start {
                lp.push(v);
                match next.remove(&v) {
                    Some(n) => v = n,
                    None => break,
                }
            }
            if lp.len() < 3 {
                continue;
            }
            let c = lp.iter().map(|&v| pts[v as usize]).sum::<Vec3>() / lp.len() as f32;
            for k in 0..lp.len() {
                let (a, b) = (pts[lp[k] as usize], pts[lp[(k + 1) % lp.len()] as usize]);
                out.push([b, a, c].map(|p| m.transform_point3(p)));
            }
        }
        out
    }
}
