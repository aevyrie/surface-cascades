//! Snapper: places probes on surfaces for each cascade level, inside the scene's probe volumes when it has any. A
//! cell's probe depends only on the geometry around that cell and its neighbour (`snap_cell`), so the probe rings
//! (rings.rs) snap any window of cells the same way the whole grid is snapped here.

use crate::fields::{Bvh, CpuInstanceSdf, FieldLib};
use crate::scenes::{Bounds, ProbeConfig};
use bevy::math::{IVec3, Vec3};

/// The clearance a probe needs from every surface: the traces' hit tolerance (trace() in the shaders, 2 mm).
const CLEAR: f32 = 0.002;

/// CPU signed distance to static geometry.
pub type SdfFn = dyn Fn(Vec3) -> f32 + Send + Sync;

/// The static geometry probes snap to: the distance field every secondary ray traces, and the scene's triangles where
/// it has them.
pub trait Surface: Sync {
    fn dist(&self, p: Vec3) -> f32;
    /// The surface point nearest p within r that bounds the field's free space, and its normal there toward that
    /// space (MeshSurface::nearest); None without triangles.
    fn face(&self, _p: Vec3, _r: f32, _tau: f32) -> Option<(Vec3, Vec3)> {
        None
    }
}

impl Surface for SdfFn {
    fn dist(&self, p: Vec3) -> f32 {
        self(p)
    }
}

/// A scene's CPU geometry: its distance field, and for mesh scenes the triangles the field was built from.
pub struct Geometry {
    pub sdf: Box<SdfFn>,
    pub mesh: Option<MeshSurface>,
    /// what `sdf` reads where that is a library's static instances (`fields`): the library, and the scene's bounds
    pub fields: Option<(std::sync::Arc<FieldLib>, Bounds)>,
}

impl Geometry {
    pub fn field(sdf: Box<SdfFn>) -> Self {
        Self { sdf, mesh: None, fields: None }
    }
    /// The static instances' distances within bounds `b`, and the triangles.
    pub fn fields(cpu: std::sync::Arc<CpuInstanceSdf>, b: Bounds, mesh: Option<MeshSurface>) -> Self {
        Self { fields: Some((cpu.lib.clone(), b)), sdf: Box::new(move |p| cpu.eval(p)), mesh }
    }
}

impl Surface for Geometry {
    fn dist(&self, p: Vec3) -> f32 {
        (self.sdf)(p)
    }
    /// A face bounds free space at q where the field clears CLEAR somewhere within τ in front of it (winding's side
    /// first), sampled at τ, τ/2, .. τ/16. A face between touching solids has none; one in a crevice that opens from
    /// a contact (a ball resting on a floor) has it from where the crevice is a few CLEAR wide, its free space
    /// running out before τ.
    fn face(&self, p: Vec3, r: f32, tau: f32) -> Option<(Vec3, Vec3)> {
        let free = |q: Vec3, n: Vec3| (0..5).any(|k| (self.sdf)(q + n * (tau / (1 << k) as f32)) > CLEAR);
        self.mesh.as_ref()?.nearest(p, r, |q, f| [f, -f].into_iter().find(|&n| free(q, n)))
    }
}

/// Triangles in a BVH, for nearest-point queries.
pub struct MeshSurface {
    tri: Vec<[Vec3; 3]>,
    /// face normal by winding
    nrm: Vec<Vec3>,
    /// vertex (shading) normals; zero where the mesh has none
    vn: Vec<[Vec3; 3]>,
    bvh: Bvh,
}

fn face_normal(a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    (b - a).cross(c - a).normalize_or_zero()
}

fn tri_box(t: &[Vec3; 3]) -> (Vec3, Vec3) {
    (t[0].min(t[1]).min(t[2]), t[0].max(t[1]).max(t[2]))
}

impl MeshSurface {
    /// `vn`: per-vertex normals (empty, or zero per vertex, where absent).
    #[cfg(test)]
    pub fn new(pos: &[Vec3], idx: &[[u32; 3]], vn: &[Vec3]) -> Self {
        crate::job::now(Self::paced(pos, idx, vn, &crate::job::Pace::free()))
    }

    /// `new`, with checkpoints.
    pub async fn paced(pos: &[Vec3], idx: &[[u32; 3]], vn: &[Vec3], pace: &crate::job::Pace) -> Self {
        let (mut tri, mut nrm, mut vns) = (vec![], vec![], vec![]);
        for (i, t) in idx.iter().enumerate() {
            if i % 4096 == 0 {
                pace.tick().await;
            }
            let [a, b, c] = t.map(|i| pos[i as usize]);
            let n = face_normal(a, b, c);
            if n != Vec3::ZERO {
                tri.push([a, b, c]);
                nrm.push(n);
                vns.push(t.map(|i| vn.get(i as usize).copied().unwrap_or(Vec3::ZERO)));
            }
        }
        let bvh = Bvh::paced(tri.iter().map(tri_box).collect(), pace).await;
        Self { tri, nrm, vn: vns, bvh }
    }

    /// The triangles for a copy (`read`), which makes the rest again from them.
    pub fn write(&self, w: &mut crate::snap_work::Writer) {
        for v in [&self.tri, &self.vn] {
            w.put(v.len(), v.iter().map(|t| t.map(|p| p.to_array())));
        }
    }

    pub fn read(r: &mut crate::snap_work::Reader) -> Option<Self> {
        let mut next = || Some(r.get::<[[f32; 3]; 3]>()?.into_iter().map(|t| t.map(Vec3::from_array)).collect::<Vec<_>>());
        let (tri, vn) = (next()?, next()?);
        let nrm = tri.iter().map(|&[a, b, c]| face_normal(a, b, c)).collect();
        let bvh = Bvh::new(tri.iter().map(tri_box).collect());
        (tri.len() == vn.len()).then_some(Self { tri, nrm, vn, bvh })
    }

    /// Adds what the surface is made of to a hash.
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    pub async fn hash(&self, h: &mut blake3::Hasher, pace: &crate::job::Pace) {
        h.update(&(self.tri.len() as u64).to_le_bytes());
        for v in [&self.tri, &self.vn] {
            for part in v.chunks(4096) {
                pace.tick().await;
                h.update(bytemuck::cast_slice(&part.iter().map(|t| t.map(|p| p.to_array())).collect::<Vec<_>>()));
            }
        }
    }

    /// The normal of triangle i at its point q: the vertex normals interpolated as the raster interpolates them (the
    /// G-buffer's shading normal), else the face's.
    fn normal_at(&self, i: usize, q: Vec3) -> Vec3 {
        let ([a, b, c], f) = (self.tri[i], self.nrm[i]);
        let vn = self.vn[i];
        if vn.contains(&Vec3::ZERO) {
            return f;
        }
        let (e0, e1, e2) = (b - a, c - a, q - a);
        let (d00, d01, d11, d20, d21) = (e0.dot(e0), e0.dot(e1), e1.dot(e1), e2.dot(e0), e2.dot(e1));
        let den = d00 * d11 - d01 * d01;
        let (v, w) = ((d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den);
        let n = (vn[0] * (1.0 - v - w) + vn[1] * v + vn[2] * w).normalize_or_zero();
        // vertex normals wound against the face: keep the face's side
        if n.dot(f) > 0.0 { n } else if n.dot(f) < 0.0 { -n } else { f }
    }

    /// The point of the mesh nearest p, if within r, of a face that `side` accepts, and the normal there (normal_at)
    /// on the side it picks. side(q, face normal) returns the face normal or its negation, toward the space the face
    /// bounds, or None for a face that bounds none (between touching solids: a floor running under a wall). Of faces
    /// equally near (p is nearest an edge or corner they share), the one whose face normal lies most nearly along the
    /// line from that point to p: the face p is in front of (or behind), not one it is only beside.
    pub fn nearest(&self, p: Vec3, r: f32, side: impl Fn(Vec3, Vec3) -> Option<Vec3>) -> Option<(Vec3, Vec3)> {
        let at = |i: usize| crate::bake::closest_on_tri(p, self.tri[i][0], self.tri[i][1], self.tri[i][2]);
        // the least distance so far: `side`, which costs the most, is asked only of a nearer face, and once of each
        let least = std::cell::Cell::new(r);
        let mut asked: Vec<(usize, Option<Vec3>)> = vec![];
        let d = self.bvh.nearest(p, |i| {
            let q = at(i);
            let d = (q - p).length();
            if d >= least.get() {
                return f32::INFINITY;
            }
            let f = side(q, self.nrm[i]);
            asked.push((i, f));
            if f.is_none() {
                return f32::INFINITY;
            }
            least.set(d);
            d
        }, r);
        if d >= r {
            return None;
        }
        let tie = d + 1e-5 + 1e-4 * d;
        let mut best: Option<(f32, Vec3, usize, Vec3)> = None;
        self.bvh.overlap(p - tie, p + tie, |i| {
            let q = at(i);
            let v = p - q;
            let along = v.dot(self.nrm[i]).abs();
            if v.length() <= tie && best.is_none_or(|b| along > b.0) {
                if let Some(f) = asked.iter().find(|a| a.0 == i).map_or_else(|| side(q, self.nrm[i]), |a| a.1) {
                    best = Some((along, q, i, f));
                }
            }
        });
        best.map(|(_, q, i, f)| {
            let n = self.normal_at(i, q);
            (q, if n.dot(f) < 0.0 { -n } else { n })
        })
    }
}

pub struct Level {
    /// grid spacing (m)
    pub s: f32,
    pub dims: [usize; 3],
    /// cell x + nx*(y + ny*z) -> probe index or -1
    pub index: Vec<i32>,
    pub pos: Vec<Vec3>,
    pub nrm: Vec<Vec3>,
    /// grid origin: cell i spans min + [i, i + 1)·s
    pub min: Vec3,
}

impl Level {
    pub fn n(&self) -> usize {
        self.pos.len()
    }
}

fn grad<S: Surface + ?Sized>(geo: &S, p: Vec3) -> Vec3 {
    let e = 1e-3;
    let sdf = |q: Vec3| geo.dist(q);
    let g = Vec3::new(
        sdf(p + Vec3::X * e) - sdf(p - Vec3::X * e),
        sdf(p + Vec3::Y * e) - sdf(p - Vec3::Y * e),
        sdf(p + Vec3::Z * e) - sdf(p - Vec3::Z * e),
    );
    let l = g.length();
    if l > 0.0 { g / l } else { g }
}

/// A level's lattice over the scene bounds: cell a (a < dims) is centred at min + (a + 0.5)·s. At least one cell along
/// each axis: a level coarser than the scene is high still has probes, as the finer levels merge into it and only the
/// last sees the sky.
#[derive(Clone, Copy)]
pub struct Grid {
    pub min: Vec3,
    pub dims: IVec3,
    pub s: f32,
}

impl Grid {
    /// The cells of size s from the bounds' lowest corner on, along each axis until a cell's centre lies beyond the bounds: a
    /// surface on the far side has cells centred in front of it, whose nearest surface it is. A thin solid that no centre
    /// lies in front of gets its probes on its other faces.
    pub fn new(bounds: &Bounds, s: f32) -> Self {
        Self { min: bounds.min, dims: (bounds.size / s + 0.5).floor().as_ivec3() + 1, s }
    }
    pub fn contains(&self, a: IVec3) -> bool {
        a.cmpge(IVec3::ZERO).all() && a.cmplt(self.dims).all()
    }
    fn centre(&self, a: IVec3) -> Vec3 {
        self.min + (a.as_vec3() + 0.5) * self.s
    }
}

/// The cell centre c moved to its nearest surface and offset along that surface's normal (offset); None outside the
/// volumes. With triangles, the surface is the mesh's nearest c that bounds the field's free space (Surface::face,
/// with free space within τ, half a level-0 spacing, in front: a face between touching solids, such as a floor running
/// under a wall, bounds none) and lies where the field puts c's surface (within τ of its distance d0), the normal the mesh's
/// there, and the probe sits in front of that point. The field alone
/// resolves a surface only to its voxel: it rounds a concave edge (where a wall meets the floor) into a fillet about a
/// voxel wide, whose gradient turns between the two faces, and projecting onto it slides a cell centre near the edge
/// into the corner. Without triangles (analytic scenes, whose field is exact) the centre is projected onto the field's
/// surface along its gradient. So is it where the mesh point has no free space of the field in front of it (a centre
/// nearest a concave edge itself); the normal is then the mesh's at its point nearest the probe, which lies in free
/// space.
fn snap<S: Surface + ?Sized>(geo: &S, cfg: &ProbeConfig, c: Vec3, d0: f32, s: f32) -> Option<(Vec3, Vec3)> {
    let tau = 0.5 * cfg.s0;
    let face = geo.face(c, d0.abs() + tau, tau);
    if let Some((p, n)) = face.and_then(|(q, n)| Some((offset(geo, cfg, q, n)?, n))) {
        return inside(cfg, p).then_some((p, n));
    }
    let mut p = c;
    for _ in 0..4 {
        let d = geo.dist(p);
        p -= d * grad(geo, p);
    }
    let g = grad(geo, p);
    let p = offset(geo, cfg, p, g)?;
    let n = geo.face(p, s, tau).map_or(g, |f| f.1);
    inside(cfg, p).then_some((p, n))
}

/// The probe in front of surface point q along its normal n: where the field's free space begins (beyond the
/// field's solid when q lies inside it, as on a fillet; None if that is more than a level-0 spacing out), plus the
/// offset, or half the free space along n where less (a crevice where an object touches the surface: the probe sits
/// between the two).
fn offset<S: Surface + ?Sized>(geo: &S, cfg: &ProbeConfig, q: Vec3, n: Vec3) -> Option<Vec3> {
    let mut t0 = 0.0;
    loop {
        let d = geo.dist(q + n * t0);
        if d > 1e-4 {
            break;
        }
        if t0 > cfg.s0 {
            return None;
        }
        t0 += (-d).max(1e-3);
    }
    let mut t = 1e-3;
    while t < 2.0 * cfg.offset {
        let d = geo.dist(q + n * (t0 + t));
        if d < 1e-4 {
            break;
        }
        t += d;
    }
    Some(q + n * (t0 + cfg.offset.min(0.5 * t)))
}

/// Is p inside the probe volumes (anywhere when there are none)?
fn inside(cfg: &ProbeConfig, p: Vec3) -> bool {
    cfg.volumes.is_empty() || cfg.volumes.iter().any(|v| (p - v.min).cmpge(Vec3::ZERO).all() && (v.min + v.size - p).cmpge(Vec3::ZERO).all())
}

/// The probe of an empty-side cell: one whose centre is on the empty side at most one spacing from a surface. Along the
/// axis nearest the surface normal, consecutive centres' distances differ by at most s, so the half-open (0, s] holds
/// one of every column (a centre on the surface leaves the next one at exactly s).
fn snap_empty<S: Surface + ?Sized>(geo: &S, g: &Grid, cfg: &ProbeConfig, a: IVec3) -> Option<(Vec3, Vec3)> {
    let c = g.centre(a);
    let d0 = geo.dist(c);
    if d0 <= 0.0 || d0 > g.s {
        return None;
    }
    snap(geo, cfg, c, d0, g.s)
}

/// The probe of cell a of grid g (position, normal), or None.
///
/// An empty-side cell takes a probe (snap_empty). Where a surface meets another in a concave corner (an object resting
/// on a floor), that column's empty cell is nearer the other surface and its probe goes there, leaving the surface
/// without a facing probe next to the corner. The column's cell on the solid side, within one spacing of the surface,
/// then takes it: a solid cell snaps when the empty cell one step along its surface normal has no probe facing the same
/// way (within 60°). Elsewhere that empty cell holds the column's probe, so no surface gets two. Only the column's
/// solid cell nearest the surface does: one whose next cell along the normal lies no farther out than its probe (a
/// centre on the surface, or behind it) leaves the probe to that cell.
pub fn snap_cell<S: Surface + ?Sized>(geo: &S, g: &Grid, cfg: &ProbeConfig, a: IVec3) -> Option<(Vec3, Vec3)> {
    snap_near(geo, g, cfg, a, near_surface(geo, g, a)?, &Empties::default())
}

/// A cell's probe: position, normal.
pub type Probe = (Vec3, Vec3);

/// The probes found for empty-side cells (`snap_empty`) of one grid: a solid cell asks for the one across its surface.
pub type Empties = bevy::platform::collections::HashMap<IVec3, Option<Probe>>;

/// The probes of these cells near a surface, each given with its centre's distance (near_surface), in their order.
pub fn snap_all<S: Surface + ?Sized>(geo: &S, g: &Grid, cfg: &ProbeConfig, near: &[(IVec3, f32)]) -> Vec<Option<Probe>> {
    use rayon::prelude::*;
    let none = Empties::default();
    let empties: Empties = near.par_iter().filter(|c| c.1 > 0.0).map(|&(a, d0)| (a, snap_near(geo, g, cfg, a, d0, &none))).collect::<Vec<_>>().into_iter().collect();
    near.par_iter().map(|&(a, d0)| if d0 > 0.0 { empties[&a] } else { snap_near(geo, g, cfg, a, d0, &empties) }).collect()
}

/// Cell a's centre distance d0 where the cell may hold a probe (-s < d0 ≤ s: the surface passes within a spacing
/// of its centre); the rest of snap_cell, which costs the most, is `snap_near`.
pub fn near_surface<S: Surface + ?Sized>(geo: &S, g: &Grid, a: IVec3) -> Option<f32> {
    if !g.contains(a) {
        return None;
    }
    let d0 = geo.dist(g.centre(a));
    (d0 > -g.s && d0 <= g.s).then_some(d0)
}

/// Whether the block of n³ cells from cell o may hold one near a surface (near_surface). The field is a distance bound, so
/// between its centre and a cell's it changes by at most their distance; a tenth more for its interpolation.
pub fn near_block<S: Surface + ?Sized>(geo: &S, g: &Grid, o: IVec3, n: i32) -> bool {
    let c = g.min + (o.as_vec3() + 0.5 * n as f32) * g.s;
    geo.dist(c).abs() <= g.s * (1.0 + 1.1 * 0.5 * 3f32.sqrt() * (n - 1) as f32)
}

/// snap_cell of cell a whose centre distance is d0 (near_surface), with the empty-side cells' probes found so far.
pub fn snap_near<S: Surface + ?Sized>(geo: &S, g: &Grid, cfg: &ProbeConfig, a: IVec3, d0: f32, empties: &Empties) -> Option<Probe> {
    let c = g.centre(a);
    if d0 > 0.0 {
        return snap(geo, cfg, c, d0, g.s);
    }
    let (p, n) = snap(geo, cfg, c, d0, g.s)?;
    // the empty-side cell across the surface: one step along the normal's dominant axis
    let m = n.abs();
    let step = if m.x >= m.y && m.x >= m.z {
        IVec3::X * n.x.signum() as i32
    } else if m.y >= m.z {
        IVec3::Y * n.y.signum() as i32
    } else {
        IVec3::Z * n.z.signum() as i32
    };
    if (g.centre(a + step) - p).dot(n) <= 0.0 {
        return None;
    }
    let across = a + step;
    let faced = g.contains(across)
        && empties.get(&across).copied().unwrap_or_else(|| snap_empty(geo, g, cfg, across)).is_some_and(|(_, n2)| n2.dot(n) > 0.5);
    if faced || geo.dist(p) <= 0.0 {
        return None;
    }
    Some((p, n))
}

/// The probes of every cell of grid g.
pub async fn place_level<S: Surface + ?Sized>(geo: &S, g: &Grid, cfg: &ProbeConfig, pace: &crate::job::Pace) -> Level {
    use rayon::prelude::*;
    let dims = g.dims.max(IVec3::ZERO).to_array().map(|d| d as usize);
    // by blocks, in parallel (rayon: the calling thread on wasm), those far from every surface passed by; then in cell order
    const SIDE: i32 = 8;
    let blocks = (g.dims.max(IVec3::ZERO) + SIDE - 1) / SIDE;
    let n = blocks.element_product();
    // blocks between two checkpoints
    let group = if pace.sliced() { 4 } else { n.max(1) };
    let mut found: Vec<(usize, Vec3, Vec3)> = vec![];
    for from in (0..n).step_by(group as usize) {
        pace.tick().await;
        found.par_extend(
            (from..n.min(from + group))
                .into_par_iter()
                .map(|i| IVec3::new(i % blocks.x, i / blocks.x % blocks.y, i / (blocks.x * blocks.y)) * SIDE)
                .filter(|&lo| near_block(geo, g, lo, SIDE))
                .flat_map_iter(|lo| (0..SIDE * SIDE * SIDE).map(move |c| lo + IVec3::new(c % SIDE, c / SIDE % SIDE, c / (SIDE * SIDE))))
                .filter(|a| a.cmplt(g.dims).all())
                .filter_map(|a| snap_cell(geo, g, cfg, a).map(|(p, n)| (a.x as usize + dims[0] * (a.y as usize + dims[1] * a.z as usize), p, n))),
        );
    }
    found.sort_unstable_by_key(|f| f.0);
    let mut index = vec![-1i32; dims[0] * dims[1] * dims[2]];
    let (mut pos, mut nrm) = (Vec::new(), Vec::new());
    for (c, p, n) in found {
        index[c] = pos.len() as i32;
        pos.push(p);
        nrm.push(n);
    }
    Level { s: g.s, dims, index, pos, nrm, min: g.min }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::job::{now, Pace};

    /// A thin slab that ends on the bounds, or a little short of them, has probes on its end at every level it is wide enough
    /// for, wherever the levels' cells fall.
    #[test]
    fn a_slab_at_the_bounds_has_probes_on_its_end() {
        for size in [4.0f32, 4.01, 4.05, 4.06, 4.12, 4.2, 4.3, 4.45] {
            for gap in [0.0, 0.05] {
                let end = size - gap;
                // a slab 0.15 thick about y = 0.125, with cell centres in it at each of the levels, its end facing +z
                let field = move |p: Vec3| {
                    let q = Vec3::new((p.x - 2.0).abs() - 9.0, (p.y - 0.125).abs() - 0.075, (p.z - end).max(-9.0 - p.z));
                    q.max(Vec3::ZERO).length() + q.max_element().min(0.0)
                };
                let geo = Geometry::field(Box::new(field));
                let bounds = Bounds { min: Vec3::ZERO, size: Vec3::new(4.0, 2.0, size) };
                for lv in 0..3 {
                    let g = Grid::new(&bounds, 0.0625 * (1 << lv) as f32);
                    let cfg = ProbeConfig { s0: 0.0625, ..Default::default() };
                    let row = |x: i32| (0..g.dims.z).any(|z| (0..g.dims.y).any(|y| snap_cell(&geo, &g, &cfg, IVec3::new(x, y, z)).is_some_and(|(_, n)| n.z > 0.9)));
                    assert!((0..g.dims.x).all(row), "size {size}, gap {gap}, level {lv}");
                }
            }
        }
    }

    /// place_level gives the probes of every cell in turn, in cell order, whatever blocks it passes by.
    #[test]
    fn a_level_holds_every_cells_probe() {
        let sdf: Box<SdfFn> = Box::new(|p: Vec3| (p.y + 1.3).min(p.distance(Vec3::new(0.4, 0.2, -0.3)) - 0.9));
        let geo = Geometry::field(sdf);
        let cfg = ProbeConfig { s0: 0.17, levels: 1, ..Default::default() };
        let g = Grid::new(&Bounds { min: Vec3::new(-3.1, -2.0, -4.3), size: Vec3::new(6.8, 7.2, 7.2) }, cfg.s0);
        let l = now(place_level(&geo, &g, &cfg, &Pace::free()));
        let cells = (0..g.dims.z).flat_map(|z| (0..g.dims.y).flat_map(move |y| (0..g.dims.x).map(move |x| IVec3::new(x, y, z))));
        let (mut n, mut found) = (0, vec![]);
        for a in cells {
            let probe = snap_cell(&geo, &g, &cfg, a);
            assert_eq!(l.index[n], probe.map_or(-1, |_| found.len() as i32), "cell {a}");
            found.extend(probe);
            n += 1;
        }
        assert!(found.len() > 1000);
        assert_eq!(found, l.pos.iter().copied().zip(l.nrm.iter().copied()).collect::<Vec<_>>());
    }

    /// A wall meeting a floor, whose field rounds the concave edge into a fillet (as a voxel field does): probes near
    /// the edge take the normal of the floor or the wall from the triangles, where the field's own gradient blends them.
    #[test]
    fn probes_at_a_concave_edge_face_one_surface() {
        // floor y = 0 and wall z = 0, solid below and behind; smooth minimum: a fillet of radius ~k at the edge
        let k = 0.1;
        let sdf: Box<SdfFn> = Box::new(move |p: Vec3| {
            let h = (0.5 + 0.5 * (p.z - p.y) / k).clamp(0.0, 1.0);
            p.z + (p.y - p.z) * h - k * h * (1.0 - h)
        });
        let (l, o) = (4.0, -1.0);
        let pos = [
            Vec3::new(o, 0.0, 0.0), Vec3::new(l, 0.0, 0.0), Vec3::new(l, 0.0, l), Vec3::new(o, 0.0, l),
            Vec3::new(o, 0.0, 0.0), Vec3::new(o, l, 0.0), Vec3::new(l, l, 0.0), Vec3::new(l, 0.0, 0.0),
        ];
        let idx = [[0, 2, 1], [0, 3, 2], [4, 6, 5], [4, 7, 6]];
        let bounds = Bounds { min: Vec3::new(0.0, -0.5, -0.5), size: Vec3::splat(2.0) };
        let cfg = ProbeConfig { s0: 0.25, levels: 1, ..Default::default() };
        let g = Grid::new(&bounds, cfg.s0);
        let off_axis = |l: &Level| l.nrm.iter().filter(|n| n.y.abs().max(n.z.abs()) < 0.999).count();
        let field = now(place_level(&*sdf, &g, &cfg, &Pace::free()));
        assert!(off_axis(&field) > 0, "the fillet's gradient turns between the faces");
        let geo = Geometry { sdf, mesh: Some(MeshSurface::new(&pos, &idx, &[])), fields: None };
        let mesh = now(place_level(&geo, &g, &cfg, &Pace::free()));
        assert_eq!(off_axis(&mesh), 0);
        assert!(mesh.nrm.iter().any(|n| n.y > 0.999) && mesh.nrm.iter().any(|n| n.z > 0.999));
        // every probe is in front of its face and in the field's free space
        for (p, n) in mesh.pos.iter().zip(&mesh.nrm) {
            assert!((geo.sdf)(*p) > 0.0 && (if n.y > 0.5 { p.y } else { p.z }) > 0.0);
        }
    }

    /// A box resting on a floor (its bottom face on the floor's plane): no probe snaps to the floor under it or to its
    /// bottom face, which bound no free space; the floor around it and the box's sides keep theirs.
    #[test]
    fn no_probes_between_touching_solids() {
        let h = Vec3::new(0.3, 0.2, 0.3);
        let c = Vec3::new(0.0, 0.2, 0.0);
        let sdf: Box<SdfFn> = Box::new(move |p: Vec3| {
            let q = (p - c).abs() - h;
            let b = q.max(Vec3::ZERO).length() + q.x.max(q.y).max(q.z).min(0.0);
            p.y.min(b)
        });
        let l = 1.0;
        let mut pos = vec![Vec3::new(-l, 0.0, -l), Vec3::new(l, 0.0, -l), Vec3::new(l, 0.0, l), Vec3::new(-l, 0.0, l)];
        let mut idx = vec![[0, 2, 1], [0, 3, 2]];
        for s in [-1.0f32, 1.0] {
            for ax in 0..3 {
                // the box's face at c + s h_ax along axis ax, as two triangles
                let (u, v) = ((ax + 1) % 3, (ax + 2) % 3);
                let corner = |a: f32, b: f32| {
                    let mut o = [0.0f32; 3];
                    o[ax] = s * h[ax];
                    o[u] = a * h[u];
                    o[v] = b * h[v];
                    c + Vec3::from_array(o)
                };
                let k = pos.len() as u32;
                pos.extend([corner(-1.0, -1.0), corner(1.0, -1.0), corner(1.0, 1.0), corner(-1.0, 1.0)]);
                idx.extend([[k, k + 1, k + 2], [k, k + 2, k + 3]]);
            }
        }
        let geo = Geometry { sdf, mesh: Some(MeshSurface::new(&pos, &idx, &[])), fields: None };
        let bounds = Bounds { min: Vec3::new(-0.9, -0.3, -0.9), size: Vec3::splat(1.8) };
        let cfg = ProbeConfig { s0: 0.1, levels: 1, ..Default::default() };
        let lv = now(place_level(&geo, &Grid::new(&bounds, cfg.s0), &cfg, &Pace::free()));
        let under = |p: &Vec3| p.x.abs() < h.x && p.z.abs() < h.z && p.y < 2.0 * h.y;
        for (p, n) in lv.pos.iter().zip(&lv.nrm) {
            assert!(!under(p), "probe {p} (normal {n}) inside the box's footprint below its top");
            assert!(n.y > -0.5, "probe {p} faces the floor from the box's bottom");
        }
        assert!(lv.pos.iter().zip(&lv.nrm).any(|(p, n)| n.y > 0.999 && p.y < 0.05), "the floor keeps its probes");
        assert!(lv.nrm.iter().any(|n| n.x.abs() > 0.999), "the box's sides keep theirs");
    }
}
