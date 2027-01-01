//! Snapping cells away from the rings (crew.rs): the geometry and the probes' settings as bytes, from which a helper makes
//! its own copy (`Snapper`), and the jobs (`job`) and answers (`found`). A helper snaps with the same code on the same
//! data, so a cell's probe is the same whoever snaps it.

use crate::fields::{CpuInstanceSdf, FieldLib};
use crate::scenes::{Bounds, ProbeConfig};
use crate::snapper::{near_surface, snap_all, Geometry, Grid, MeshSurface};
use bevy::math::{IVec3, Vec3};
use std::sync::Arc;

/// Decoded pages, and decoded chunks, a helper's copy of the fields holds at most, bytes.
const HELD: usize = 32 << 20;

/// Arrays of numbers, one after another, each after its length in bytes.
#[derive(Default)]
pub struct Writer(pub Vec<u8>);

impl Writer {
    pub fn put<T: bytemuck::NoUninit>(&mut self, n: usize, v: impl Iterator<Item = T>) {
        self.0.extend_from_slice(&((n * size_of::<T>()) as u32).to_le_bytes());
        self.0.reserve(n * size_of::<T>());
        let from = self.0.len();
        v.for_each(|x| self.0.extend_from_slice(bytemuck::bytes_of(&x)));
        assert_eq!(self.0.len() - from, n * size_of::<T>());
    }
    pub fn slice<T: bytemuck::NoUninit>(&mut self, v: &[T]) {
        self.0.extend_from_slice(&(size_of_val(v) as u32).to_le_bytes());
        self.0.extend_from_slice(bytemuck::cast_slice(v));
    }
}

pub struct Reader<'a>(pub &'a [u8]);

impl Reader<'_> {
    pub fn get<T: bytemuck::AnyBitPattern>(&mut self) -> Option<Vec<T>> {
        let (n, rest) = self.0.split_first_chunk::<4>()?;
        let (v, rest) = rest.split_at_checked(u32::from_le_bytes(*n) as usize)?;
        self.0 = rest;
        Some(v.chunks_exact(size_of::<T>()).map(bytemuck::pod_read_unaligned).collect())
    }
}

/// A helper's side: its copy of what snapping reads.
pub struct Snapper {
    geo: Geometry,
    cfg: ProbeConfig,
}

impl Snapper {
    /// What `from_bytes` makes one of; None for a scene whose distances are a function, not fields.
    pub fn bytes(geo: &Geometry, cfg: &ProbeConfig) -> Option<Vec<u8>> {
        let (lib, b) = geo.fields.as_ref()?;
        let box_ = |b: &Bounds| [b.min.to_array(), b.size.to_array()];
        let mut w = Writer::default();
        w.slice(&[cfg.s0, cfg.offset]);
        w.put(cfg.volumes.len(), cfg.volumes.iter().map(box_));
        w.slice(&[box_(b)]);
        lib.write_statics(&mut w);
        if let Some(m) = &geo.mesh {
            m.write(&mut w);
        }
        Some(w.0)
    }

    pub fn from_bytes(b: &[u8]) -> Option<Self> {
        let mut r = Reader(b);
        let bounds = |b: [[f32; 3]; 2]| Bounds { min: b[0].into(), size: b[1].into() };
        let [s0, offset] = r.get::<f32>()?.try_into().ok()?;
        // (kept for good, as a scene's are: a helper has one scene)
        let volumes = Vec::leak(r.get()?.into_iter().map(bounds).collect());
        let b = bounds(*r.get()?.first()?);
        let lib = Arc::new(FieldLib::read_statics(&mut r, HELD)?);
        let mesh = if r.0.is_empty() { None } else { Some(MeshSurface::read(&mut r)?) };
        Some(Self { geo: Geometry::fields(Arc::new(CpuInstanceSdf::new(lib, b.min, b.size)), b, mesh), cfg: ProbeConfig { s0, offset, volumes, ..Default::default() } })
    }

    /// A job's answer; None if it isn't a job.
    pub fn run(&self, job: &[u8]) -> Option<Vec<u8>> {
        let mut r = Reader(job);
        let [x, y, z, s] = r.get::<f32>()?.try_into().ok()?;
        let dims = *r.get::<[i32; 3]>()?.first()?;
        let g = Grid { min: Vec3::new(x, y, z), dims: dims.into(), s };
        let near: Vec<(IVec3, f32)> = r.get::<[i32; 3]>()?.into_iter().filter_map(|a| near_surface(&self.geo, &g, a.into()).map(|d0| (a.into(), d0))).collect();
        let mut out = vec![];
        for ((a, _), probe) in near.iter().zip(snap_all(&self.geo, &g, &self.cfg, &near)) {
            if let Some((p, n)) = probe {
                out.extend_from_slice(bytemuck::bytes_of(&a.to_array()));
                out.extend_from_slice(bytemuck::bytes_of(&[p.to_array(), n.to_array()]));
            }
        }
        Some(out)
    }
}

/// The job of snapping these cells of grid g.
pub fn job(g: &Grid, cells: &[IVec3]) -> Vec<u8> {
    let mut w = Writer::default();
    w.slice(&[g.min.x, g.min.y, g.min.z, g.s]);
    w.slice(&[g.dims.to_array()]);
    w.put(cells.len(), cells.iter().map(|c| c.to_array()));
    w.0
}

/// The probes in a job's answer: (cell, position, normal), in the cells' order.
pub fn found(answer: &[u8]) -> Vec<(IVec3, Vec3, Vec3)> {
    let at = |b: &[u8], i: usize| -> [u8; 12] { b[12 * i..][..12].try_into().unwrap() };
    let v = |b: &[u8], i: usize| Vec3::from_array(bytemuck::pod_read_unaligned(&at(b, i)));
    answer.chunks_exact(36).map(|b| (IVec3::from_array(bytemuck::pod_read_unaligned(&at(b, 0))), v(b, 1), v(b, 2))).collect()
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::snapper::snap_cell;
    use bevy::math::Mat3;

    /// Two boxes, one of them turned, on a floor: fields and triangles.
    pub fn geometry(b: Bounds) -> Geometry {
        use crate::fields::{build_field, FieldSrc, MeshBuilder};
        let mut m = MeshBuilder::default();
        m.cube(Vec3::ZERO, Vec3::new(0.8, 0.6, 0.7), 0);
        let mut floor = MeshBuilder::default();
        floor.cube(Vec3::ZERO, Vec3::new(4.0, 0.3, 4.0), 0);
        let src = |m: MeshBuilder| FieldSrc { mesh: m.build("solid"), h: 0.1, single: false, seen: vec![], xf: (Mat3::IDENTITY, Vec3::ZERO) };
        let (a, f) = (src(m), src(floor));
        let mut lib = FieldLib::default();
        let ids = lib.add_built(vec![build_field(&a), build_field(&f)]);
        let placed = [(ids[0], 0.0, Vec3::new(1.5, 0.6, 1.4)), (ids[0], 0.6, Vec3::new(-1.3, 0.7, 0.4)), (ids[1], 0.0, Vec3::new(0.0, -0.3, 0.0))];
        for (f, a, t) in placed {
            lib.add_instance(f, Mat3::from_rotation_y(a), t, false);
        }
        // (a mover: no part of what probes snap to)
        lib.add_instance(ids[0], Mat3::IDENTITY, Vec3::new(0.0, 2.0, 0.0), true);
        let mut pos: Vec<Vec3> = vec![];
        let mut idx: Vec<[u32; 3]> = vec![];
        for (f, a, t) in placed {
            let mesh = if f == ids[0] { &src_mesh(0.8, 0.6, 0.7) } else { &src_mesh(4.0, 0.3, 4.0) };
            let o = pos.len() as u32;
            pos.extend(mesh.0.iter().map(|&p| Mat3::from_rotation_y(a) * p + t));
            idx.extend(mesh.1.iter().map(|t| t.map(|i| i + o)));
        }
        let mesh = MeshSurface::new(&pos, &idx, &[]);
        Geometry::fields(Arc::new(CpuInstanceSdf::new(Arc::new(lib), b.min, b.size)), b, Some(mesh))
    }

    /// A box's corners and triangles, wound outward.
    fn src_mesh(x: f32, y: f32, z: f32) -> (Vec<Vec3>, Vec<[u32; 3]>) {
        let e = Vec3::new(x, y, z);
        let pos = (0..8).map(|k| e * Vec3::new((k & 1) as f32 * 2.0 - 1.0, (k >> 1 & 1) as f32 * 2.0 - 1.0, (k >> 2) as f32 * 2.0 - 1.0)).collect();
        let quads = [[0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4], [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6]];
        (pos, quads.iter().flat_map(|q| [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]).collect())
    }

    /// A helper finds the probes that snapping in place does, bit for bit.
    #[test]
    fn a_helper_snaps_the_same() {
        let b = Bounds { min: Vec3::new(-3.0, -1.0, -3.0), size: Vec3::new(6.0, 3.0, 6.0) };
        let geo = geometry(b);
        static VOLUME: [Bounds; 1] = [Bounds { min: Vec3::new(-2.6, -1.0, -3.0), size: Vec3::new(5.0, 3.0, 6.0) }];
        for volumes in [&[][..], &VOLUME] {
            let cfg = ProbeConfig { s0: 0.125, volumes, ..Default::default() };
            let bytes = Snapper::bytes(&geo, &cfg).unwrap();
            let helper = Snapper::from_bytes(&bytes).unwrap();
            for s in [0.125, 0.5] {
                let g = Grid::new(&b, s);
                let cells: Vec<IVec3> = (0..g.dims.z).flat_map(|z| (0..g.dims.y).flat_map(move |y| (0..g.dims.x).map(move |x| IVec3::new(x, y, z)))).collect();
                let here: Vec<_> = cells.iter().filter_map(|&a| snap_cell(&geo, &g, &cfg, a).map(|(p, n)| (a, p, n))).collect();
                assert!(here.len() > 50);
                assert_eq!(found(&helper.run(&job(&g, &cells)).unwrap()), here);
            }
            assert!(Snapper::from_bytes(&bytes[..bytes.len() - 5]).is_none() && Snapper::from_bytes(&[]).is_none());
        }
        assert!(Snapper::bytes(&Geometry::field(Box::new(|p: Vec3| p.y)), &ProbeConfig::default()).is_none());
    }
}
