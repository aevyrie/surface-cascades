//! The probes' CPU work (probe_job.rs) away from the page: what its state starts from (`Init`), the orders and the batches
//! as bytes. A worker keeps the state from the scene's start on and runs the same code on it, so its batches are the same.

use crate::linker::ParentLink;
use crate::lod::{LodWork, MovedPose};
use crate::probe_job::{Batch, Dst, CellIndex, Init, InitEntry, Order, PoolData, Writes};
use crate::rings::{EntryUpdate, PoolUpdate, RingUpdate};
use crate::snap_work::{Reader, Writer};
use bevy::math::{IVec3, Vec3};
use bevy::platform::time::Instant;

type Box3 = Option<([f32; 3], [f32; 3])>;

/// A box or none, as (there, low, high).
fn put_boxes(w: &mut Writer, v: &[Box3]) {
    w.put(v.len(), v.iter().map(|b| b.map_or([0.0; 7], |(a, b)| [1.0, a[0], a[1], a[2], b[0], b[1], b[2]])));
}

fn boxes(r: &mut Reader) -> Option<Vec<Box3>> {
    Some(r.get::<[f32; 7]>()?.into_iter().map(|b| (b[0] != 0.0).then_some(([b[1], b[2], b[3]], [b[4], b[5], b[6]]))).collect())
}

/// (slot, entry, position, normal) as words
fn slot(&(k, e, p, n): &(u32, u32, Vec3, Vec3)) -> [u32; 8] {
    let (p, n) = (p.to_array().map(f32::to_bits), n.to_array().map(f32::to_bits));
    [k, e, p[0], p[1], p[2], n[0], n[1], n[2]]
}

impl Init {
    pub fn bytes(&self) -> Vec<u8> {
        let mut w = Writer::default();
        w.slice(&[self.n_total, self.pools.len() as u32, self.entries.len() as u32]);
        w.slice(&self.emitters);
        for p in &self.pools {
            w.slice(&[p.base, p.tex, p.r, p.lr]);
            w.slice(&p.pos);
            w.slice(&p.nrm);
            w.slice(&p.links);
        }
        for e in &self.entries {
            let d = e.dims.map(|d| d as u32);
            w.slice(&[d[0], d[1], d[2], e.index.at]);
            w.slice(&[e.s, e.start, e.end, e.min[0], e.min[1], e.min[2]]);
            put_boxes(&mut w, &[e.inner]);
            w.slice(&e.index.cells);
        }
        w.0
    }

    pub fn from_bytes(b: &[u8]) -> Option<Self> {
        let mut r = Reader(b);
        let [n_total, levels, n] = r.get::<u32>()?.try_into().ok()?;
        let emitters = r.get()?;
        let mut pool = || {
            let [base, tex, res, lr] = r.get::<u32>()?.try_into().ok()?;
            Some(PoolData { pos: r.get()?, nrm: r.get()?, links: r.get()?, base, tex, r: res, lr })
        };
        let pools = (0..levels).map(|_| pool()).collect::<Option<_>>()?;
        let mut entry = || {
            let [dx, dy, dz, at] = r.get::<u32>()?.try_into().ok()?;
            let [s, start, end, x, y, z] = r.get::<f32>()?.try_into().ok()?;
            let inner = *boxes(&mut r)?.first()?;
            Some(InitEntry { s, dims: [dx, dy, dz].map(|d| d as usize), start, end, min: [x, y, z], inner, index: CellIndex { cells: r.get()?, at } })
        };
        let entries = (0..n).map(|_| entry()).collect::<Option<_>>()?;
        Some(Self { n_total, emitters, pools, entries })
    }
}

impl Order {
    /// (without `asked`: the clocks of two threads differ)
    pub fn bytes(&self) -> Vec<u8> {
        let mut w = Writer::default();
        w.slice(&[self.marked as u32, self.track as u32, self.lists as u32, self.stamp, self.marks.is_some() as u32, self.rings.len() as u32]);
        w.slice(&[self.budget]);
        w.slice(&[self.cam[0], self.cam[1], self.cam[2], self.r]);
        w.slice(&[self.edges.0, self.edges.1]);
        put_boxes(&mut w, &self.inner);
        w.slice(self.marks.as_deref().unwrap_or_default());
        w.slice(&self.moved);
        for u in &self.rings {
            w.slice(&[u.cam.to_array()]);
            w.slice(&u.reach);
            w.slice(&[u.entries.len() as u32, u.pools.len() as u32]);
            for e in &u.entries {
                w.slice(&[e.e as u32]);
                w.slice(&[e.min.to_array()]);
                w.slice(&[e.torus, e.lattice.0, e.lattice.1].map(|v| v.to_array()));
                w.put(e.cells.len(), e.cells.iter().map(|c| [c.0, c.1 as u32]));
            }
            for p in &u.pools {
                w.slice(&[p.l as u32]);
                w.put(p.slots.len(), p.slots.iter().map(slot));
                w.put(p.links.len(), p.links.iter().map(|l| l.0));
                w.put(p.links.len(), p.links.iter().map(|l| l.1));
                w.put(p.fresh.len(), p.fresh.iter().map(|f| [f.0, f.1 as u32]));
                w.put(p.light.len(), p.light.iter().map(|l| l.0));
                w.put(p.light.len(), p.light.iter().map(|l| l.1));
            }
        }
        w.0
    }

    pub fn from_bytes(b: &[u8]) -> Option<Self> {
        let mut r = Reader(b);
        let [marked, track, lists, stamp, marks, updates] = r.get::<u32>()?.try_into().ok()?;
        let budget = *r.get()?.first()?;
        let [x, y, z, range] = r.get::<f32>()?.try_into().ok()?;
        let edges: [_; 2] = r.get()?.try_into().ok()?;
        let inner = boxes(&mut r)?;
        let words = r.get()?;
        let moved = r.get::<MovedPose>()?;
        let mut rings = vec![];
        for _ in 0..updates {
            let cam = Vec3::from_array(*r.get()?.first()?);
            let reach = r.get()?.try_into().ok()?;
            let [n, levels] = r.get::<u32>()?.try_into().ok()?;
            let mut entry = || {
                let e = *r.get::<u32>()?.first()? as usize;
                let min = Vec3::from_array(*r.get()?.first()?);
                let [torus, lo, hi] = <[[i32; 3]; 3]>::try_from(r.get()?).ok()?.map(IVec3::from_array);
                let cells = r.get::<[u32; 2]>()?.into_iter().map(|c| (c[0], c[1] as i32)).collect();
                Some(EntryUpdate { e, min, torus, lattice: (lo, hi), cells })
            };
            let entries = (0..n).map(|_| entry()).collect::<Option<_>>()?;
            let mut pool = || {
                let l = *r.get::<u32>()?.first()? as usize;
                let v = |w: &[u32]| Vec3::from_array([w[0], w[1], w[2]].map(f32::from_bits));
                let slots = r.get::<[u32; 8]>()?.into_iter().map(|w| (w[0], w[1], v(&w[2..5]), v(&w[5..]))).collect();
                let links = r.get::<u32>()?.into_iter().zip(r.get::<ParentLink>()?).collect();
                let fresh = r.get::<[u32; 2]>()?.into_iter().map(|f| (f[0], f[1] != 0)).collect();
                let light = r.get::<u32>()?.into_iter().zip(r.get()?).collect();
                Some(PoolUpdate { l, slots, links, fresh, light })
            };
            let pools = (0..levels).map(|_| pool()).collect::<Option<_>>()?;
            rings.push(RingUpdate { cam, reach, entries, pools });
        }
        Some(Self {
            rings,
            edges: (edges[0], edges[1]),
            inner,
            marks: (marks != 0).then_some(words),
            moved,
            cam: [x, y, z],
            r: range,
            marked: marked != 0,
            budget,
            stamp,
            lists: lists as usize,
            track: track != 0,
            asked: Instant::now(),
        })
    }
}

/// A buffer as (kind, level).
fn dst_words(d: Dst) -> [u32; 2] {
    match d {
        Dst::Pn => [0, 0],
        Dst::Pos(l) => [1, l as u32],
        Dst::Index => [2, 0],
        Dst::Links => [3, 0],
        Dst::Irr => [4, 0],
    }
}

fn dst([kind, l]: [u32; 2]) -> Option<Dst> {
    Some(match kind {
        0 => Dst::Pn,
        1 => Dst::Pos(l as usize),
        2 => Dst::Index,
        3 => Dst::Links,
        4 => Dst::Irr,
        _ => return None,
    })
}

impl Batch {
    /// The writes' data first, which `from_bytes` then keeps in place; the length of it last. (Without `asked`.)
    pub fn into_bytes(mut self) -> Vec<u8> {
        let data = std::mem::take(&mut self.writes.data);
        let n = data.len() as u32;
        let mut w = Writer(data);
        let c = &self.writes.copies;
        w.put(c.len(), c.iter().map(|c| dst_words(c.0)));
        w.put(c.len(), c.iter().map(|c| [c.1, c.2.start as u64, c.2.end as u64]));
        let v = &self.writes.windows;
        w.put(v.len(), v.iter().map(|v| v.0 as u32));
        w.put(v.len(), v.iter().map(|v| v.1.to_array()));
        w.put(v.len(), v.iter().map(|v| [v.2, v.3.0, v.3.1].map(|i| i.to_array())));
        w.slice(&self.writes.resets);
        w.slice(&[self.edges.0, self.edges.1]);
        w.slice(&[self.cam[0], self.cam[1], self.cam[2], self.r]);
        w.slice(&[self.ms]);
        w.slice(&self.parts);
        w.slice(&self.n_act);
        w.slice(&[self.active.len() as u32, self.lists.len() as u32]);
        self.active.iter().for_each(|a| w.slice(a));
        for l in &self.lists {
            w.slice(&[l.texels, l.work]);
            w.slice(&[l.stamp, l.irr.0, l.irr.1, l.near.0, l.near.1, l.near_irr]);
            w.slice(&l.wake);
            w.put(l.seg.len(), l.seg.iter().map(|s| [s.0, s.1]));
            w.put(l.sub.len(), l.sub.iter().map(|s| [s.0, s.1]));
            w.put(l.dirs.len(), l.dirs.iter().map(|s| [s.0, s.1, s.2]));
            w.slice(&l.list);
        }
        w.0.extend_from_slice(&n.to_le_bytes());
        w.0
    }

    pub fn from_bytes(mut b: Vec<u8>) -> Option<Self> {
        let (rest, n) = b.split_last_chunk::<4>()?;
        let n = u32::from_le_bytes(*n) as usize;
        let mut r = Reader(rest.get(n..)?);
        let kinds = r.get::<[u32; 2]>()?;
        let copies = kinds.into_iter().zip(r.get::<[u64; 3]>()?).map(|(k, c)| Some((dst(k)?, c[0], c[1] as usize..c[2] as usize))).collect::<Option<_>>()?;
        let (es, mins) = (r.get::<u32>()?, r.get::<[f32; 3]>()?);
        let windows = es.into_iter().zip(mins).zip(r.get::<[[i32; 3]; 3]>()?).map(|((e, m), i)| {
            let [t, lo, hi] = i.map(IVec3::from_array);
            (e as usize, Vec3::from_array(m), t, (lo, hi))
        });
        let windows = windows.collect();
        let resets = r.get()?;
        let edges: [_; 2] = r.get()?.try_into().ok()?;
        let [x, y, z, range] = r.get::<f32>()?.try_into().ok()?;
        let ms = *r.get()?.first()?;
        let parts = r.get()?.try_into().ok()?;
        let n_act = r.get()?;
        let [n_active, n_lists] = r.get::<u32>()?.try_into().ok()?;
        let active = (0..n_active).map(|_| r.get()).collect::<Option<_>>()?;
        let mut list = || {
            let [texels, work] = r.get()?.try_into().ok()?;
            let [stamp, i0, i1, n0, n1, near_irr] = r.get()?.try_into().ok()?;
            let wake = r.get()?;
            let mut pairs = || Some(r.get::<[u32; 2]>()?.into_iter().map(|s| (s[0], s[1])).collect());
            let (seg, sub) = (pairs()?, pairs()?);
            let dirs = r.get::<[u32; 3]>()?.into_iter().map(|s| (s[0], s[1], s[2])).collect();
            Some(LodWork { texels, work, wake, stamp, seg, sub, dirs, irr: (i0, i1), near: (n0, n1), near_irr, list: r.get()? })
        };
        let lists = (0..n_lists).map(|_| list()).collect::<Option<_>>()?;
        b.truncate(n);
        Some(Self { writes: Writes { data: b, copies, windows, resets }, edges: (edges[0], edges[1]), cam: [x, y, z], r: range, lists, n_act, active, asked: None, ms, parts })
    }
}
