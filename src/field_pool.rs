//! The fields' pages on the GPU (fields.wgsl f_pool and f_data's page directories and blocks), in memory of a fixed
//! size: a pool of POOL_BYTES of brick slots and a block per POOL_SLOTS_PER_BLOCK slots.
//!
//! A page is needed while a composite job reads it (clipmap.rs): the clipmap keeps what its jobs composite, so each
//! frame `require` marks the pages this frame's jobs read (per listed instance, the pages of its field's levels from
//! the job's level to the coarsest that the job's brick covers) and `upload` makes them resident before the jobs run:
//! it drops the pages read least recently (not this frame) until they fit, decodes them and the chunks of their bricks
//! not resident, and writes their slots, blocks and directory entries. What a job reads is then a function of the job
//! alone, not of earlier frames. The dynamic instances' fields and every field's coarsest level stay resident (a read
//! never lacks a level to end at); a scene whose pages all fit is resident whole from the start. A frame that needs
//! more than the pool holds leaves the rest out: field_d reads such a page's points from the next coarser resident
//! level (a looser lower bound) and the overflow is counted.
//!
//! A field's bricks are distinct (fields.rs); identical bricks of different fields (a mesh's colour variants, walls
//! alike) share a slot too: a resident slot is found by its contents' hash, and a page's block names it as any
//! other; a slot is freed when no resident page names it.

use rayon::prelude::*;
use std::collections::HashMap;

use crate::bake::EMPTY_OUT;
use crate::bake::{EMPTY_IN, EMPTY_NEAR};
use crate::fields::{dir_empty, level_nb, level_np, world_box, FieldLib, CHUNK, PB, PB3, S3};

/// Bytes of brick slots on the GPU at most.
pub const POOL_BYTES: usize = 256 << 20;
/// A block (a resident page's brick table) per this many slots of the pool.
const POOL_SLOTS_PER_BLOCK: usize = 16;
/// Slots along x and y of the pool (WebGPU's maxTextureDimension3D, 2048, over 9).
const POOL_AXIS: usize = 2048 / 9;
const SLOT_BYTES: usize = S3 * 2;
/// `used` of a page that stays resident
const PINNED: u32 = u32::MAX;

/// A resident page: its block and slots.
struct Res {
    block: u32,
    slots: Vec<u32>,
}

pub struct FieldPool {
    tex: wgpu::Texture,
    pub view: wgpu::TextureView,
    /// slots along x, y; capacity; blocks
    px: usize,
    py: usize,
    cap: usize,
    n_blocks: usize,
    free: Vec<u32>,
    free_blocks: Vec<u32>,
    /// resident slots by their contents' hash: (slot, pages' bricks naming it); per slot its hash
    shared: HashMap<u128, (u32, u32)>,
    hash: Vec<u128>,
    /// per library brick, its contents' hash once known (0: not yet)
    brick_hash: Vec<u128>,
    /// per library page: resident (pages wholly empty never are: their directory entry says so)
    res: Vec<Option<Res>>,
    resident: Vec<u32>,
    /// per library page: the frame a job last read it (PINNED: always resident)
    used: Vec<u32>,
    frame: u32,
    /// this frame's pages not resident
    need: Vec<u32>,
    /// directory entries changed since the last upload
    changed: Vec<(u32, f32)>,
    /// f_data elements of the directories and blocks
    dir: usize,
    blocks: usize,
    /// since the last report: frames, pages and slots uploaded, decode (and hash) ms, write ms, pages dropped and left
    /// out, the slowest frame's ms; and in all, pages left out
    stats: (u32, usize, usize, f64, f64, usize, usize, f64),
    /// the resident pages' bricks (slots named, shared or not)
    named: usize,
    pub overflow: usize,
    /// env CLIP_STATS: print the report every STATS_FRAMES frames
    print_stats: bool,
}

/// 128 bits that tell a brick's contents from any other's (within a run); never 0.
fn brick_hash(bytes: &[u8]) -> u128 {
    use bevy::platform::hash::FixedState;
    use std::hash::{BuildHasher, Hasher};
    let half = |seed: u64| {
        let mut h = FixedState::with_seed(seed).build_hasher();
        h.write(bytes);
        h.finish() as u128
    };
    (half(1) << 64 | half(2)).max(1)
}

/// frames between reports
const STATS_FRAMES: u32 = 240;

impl FieldPool {
    /// The pool for `lib`: (its slots, its blocks, whether every page fits): all of its pages if they fit, else the
    /// budget.
    pub fn size(lib: &FieldLib) -> (usize, usize, bool) {
        let slots = lib.n_bricks;
        let mixed = lib.pages.iter().filter(|p| p.kind < EMPTY_OUT).count();
        let cap = POOL_BYTES / SLOT_BYTES;
        if slots <= cap && mixed <= cap.div_ceil(POOL_SLOTS_PER_BLOCK) {
            (slots.max(1), mixed.max(1), true)
        } else {
            (cap, cap.div_ceil(POOL_SLOTS_PER_BLOCK), false)
        }
    }

    /// An empty pool of `size` (FieldPool::size); the pages of the dynamic instances' fields and every field's
    /// coarsest level (all of them when they fit) are resident at the first `upload`. `f_off` gets the pool's slots
    /// along x and y, and `f_pool` its texel size.
    pub fn new(device: &wgpu::Device, lib: &FieldLib, (cap, n_blocks, all): (usize, usize, bool), dir: usize, blocks: usize, f_off: &mut [i32; 4], f_pool: &mut [f32; 4]) -> Self {
        let px = cap.min(POOL_AXIS);
        let py = cap.div_ceil(px).min(POOL_AXIS);
        let pz = cap.div_ceil(px * py);
        assert!(pz <= POOL_AXIS, "field brick pool: {cap} slots exceed {POOL_AXIS}^3");
        let dims = [px * 9, py * 9, pz * 9];
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("field bricks"),
            size: wgpu::Extent3d { width: dims[0] as u32, height: dims[1] as u32, depth_or_array_layers: dims[2] as u32 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rg8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        f_off[2] = px as i32;
        f_off[3] = py as i32;
        *f_pool = [1.0 / dims[0] as f32, 1.0 / dims[1] as f32, 1.0 / dims[2] as f32, 0.0];
        let np = lib.pages.len();
        let mut used = vec![0u32; np];
        let mut pin = |pi: usize| {
            if lib.pages[pi].kind < EMPTY_OUT {
                used[pi] = PINNED;
            }
        };
        let dynamic: Vec<bool> = (0..lib.fields.len()).map(|f| lib.instances.iter().any(|i| i.dynamic && i.field == f)).collect();
        for (fi, f) in lib.fields.iter().enumerate() {
            let end = lib.fields.get(fi + 1).map_or(np, |n| n.levels[0].page);
            let from = if all || dynamic[fi] { f.levels[0].page } else { f.levels.last().unwrap().page };
            (from..end).for_each(&mut pin);
        }
        let need = (0..np as u32).filter(|&p| used[p as usize] == PINNED).collect();
        Self {
            view: tex.create_view(&Default::default()),
            tex,
            px,
            py,
            cap,
            n_blocks,
            free: (0..cap as u32).rev().collect(),
            free_blocks: (0..n_blocks as u32).rev().collect(),
            shared: HashMap::new(),
            hash: vec![0; cap],
            brick_hash: vec![0; lib.n_bricks],
            res: (0..np).map(|_| None).collect(),
            resident: vec![],
            used,
            frame: 1,
            need,
            changed: vec![],
            dir,
            blocks,
            stats: (0, 0, 0, 0.0, 0.0, 0, 0, 0.0),
            named: 0,
            overflow: 0,
            print_stats: std::env::var_os("CLIP_STATS").is_some(),
        }
    }

    /// The pages a composite job reads: instance `inst` over the world box (lo, hi), from level k0 (fields.wgsl
    /// field_d's mip; the dynamic instances' fields are resident).
    pub fn require(&mut self, lib: &FieldLib, inst: usize, lo: bevy::math::Vec3, hi: bevy::math::Vec3, k0: usize) {
        let i = &lib.instances[inst];
        if i.dynamic {
            return;
        }
        let f = &lib.fields[i.field];
        let rt = i.r.transpose();
        let (llo, lhi) = world_box(rt, -(rt * i.t), lo, hi);
        let nb = f.dims.map(|d| (d - 1) / 8);
        for k in k0.min(f.levels.len() - 1)..f.levels.len() {
            let hk = f.h * (1u32 << k) as f32;
            let nbk = level_nb(nb, k);
            let np = level_np(nbk);
            // the bricks of the samples a read of the box takes (field_d clamps to the samples)
            let brick = |q: bevy::math::Vec3| {
                let g = ((q - f.min) / hk - 0.5).max(bevy::math::Vec3::ZERO);
                [0, 1, 2].map(|a| ((g[a] / 8.0) as usize).min(nbk[a] - 1) / PB)
            };
            let (p0, p1) = (brick(llo), brick(lhi));
            for z in p0[2]..=p1[2] {
                for y in p0[1]..=p1[1] {
                    for x in p0[0]..=p1[0] {
                        let pi = f.levels[k].page + x + np[0] * (y + np[1] * z);
                        let u = &mut self.used[pi];
                        if *u == PINNED || *u == self.frame || lib.pages[pi].kind >= EMPTY_OUT {
                            continue;
                        }
                        *u = self.frame;
                        if self.res[pi].is_none() {
                            self.need.push(pi as u32);
                        }
                    }
                }
            }
        }
    }

    /// Make this frame's pages resident (before the jobs that read them).
    pub fn upload(&mut self, queue: &wgpu::Queue, lib: &FieldLib, data: &wgpu::Buffer) {
        let t0 = bevy::platform::time::Instant::now();
        let need = std::mem::take(&mut self.need);
        let (want, want_blocks) = (need.iter().map(|&p| lib.pages[p as usize].n as usize).sum::<usize>(), need.len());
        // drop the pages read least recently (not this frame) until the need fits
        let mut dropped = 0;
        if self.free.len() < want || self.free_blocks.len() < want_blocks {
            let mut old: Vec<(u32, u32)> = self.resident.iter().map(|&p| (self.used[p as usize], p)).filter(|&(u, _)| u < self.frame).collect();
            old.sort_unstable();
            for (_, p) in old {
                if self.free.len() >= want && self.free_blocks.len() >= want_blocks {
                    break;
                }
                let r = self.res[p as usize].take().unwrap();
                self.named -= r.slots.len();
                for s in r.slots {
                    let h = self.hash[s as usize];
                    let e = self.shared.get_mut(&h).unwrap();
                    e.1 -= 1;
                    if e.1 == 0 {
                        self.shared.remove(&h);
                        self.free.push(s);
                    }
                }
                self.free_blocks.push(r.block);
                self.changed.push((p, dir_empty(lib.pages[p as usize].kind)));
                dropped += 1;
            }
            self.resident.retain(|&p| self.res[p as usize].is_some());
        }
        let t1 = bevy::platform::time::Instant::now();
        let pages: Vec<_> = need.par_iter().map(|&p| (p, lib.page(p as usize))).collect();
        // the hashes of the bricks not seen yet, a chunk at a time
        let mut todo: Vec<u32> = pages.iter().flat_map(|(_, d)| d.table.iter().copied()).filter(|&e| e < EMPTY_NEAR && self.brick_hash[e as usize] == 0).collect();
        todo.sort_unstable();
        todo.dedup();
        let by_chunk: Vec<&[u32]> = todo.chunk_by(|a, b| *a as usize / CHUNK == *b as usize / CHUNK).collect();
        let hashed: Vec<(u32, u128)> = by_chunk
            .par_iter()
            .flat_map_iter(|ids| {
                let c = lib.chunk(ids[0] as usize / CHUNK);
                ids.iter().map(move |&e| {
                    let k = e as usize % CHUNK;
                    (e, brick_hash(bytemuck::cast_slice(&c[k * S3..(k + 1) * S3])))
                })
            })
            .collect();
        for (e, h) in hashed {
            self.brick_hash[e as usize] = h;
        }
        let t2 = bevy::platform::time::Instant::now();
        let mut left = 0;
        // the slots that take in a brick
        let mut fresh: Vec<(u32, u32)> = vec![];
        for (p, d) in pages {
            let stored: Vec<u32> = d.table.iter().copied().filter(|&e| e < EMPTY_NEAR).collect();
            if self.free_blocks.is_empty() || self.free.len() < stored.iter().filter(|&&e| !self.shared.contains_key(&self.brick_hash[e as usize])).count() {
                left += 1;
                continue;
            }
            let block = self.free_blocks.pop().unwrap();
            let mut slots = Vec::with_capacity(stored.len());
            for &e in &stored {
                let h = self.brick_hash[e as usize];
                if let Some(en) = self.shared.get_mut(&h) {
                    en.1 += 1;
                    slots.push(en.0);
                    continue;
                }
                let s = self.free.pop().unwrap();
                self.shared.insert(h, (s, 1));
                self.hash[s as usize] = h;
                slots.push(s);
                fresh.push((s, e));
            }
            let mut k = 0;
            let entries: Vec<f32> = d
                .table
                .iter()
                .map(|&e| match e {
                    EMPTY_OUT => -1.0,
                    EMPTY_IN => -2.0,
                    EMPTY_NEAR => -4.0,
                    _ => {
                        k += 1;
                        slots[k - 1] as f32
                    }
                })
                .collect();
            debug_assert_eq!(entries.len(), PB3);
            queue.write_buffer(data, ((self.blocks + PB3 * block as usize) * 4) as u64, bytemuck::cast_slice(&entries));
            self.changed.push((p, block as f32));
            self.named += slots.len();
            self.res[p as usize] = Some(Res { block, slots });
            self.resident.push(p);
        }
        let slots_up = fresh.len();
        self.write_bricks(queue, lib, fresh);
        for &(p, v) in &self.changed {
            queue.write_buffer(data, ((self.dir + p as usize) * 4) as u64, bytemuck::bytes_of(&v));
        }
        self.changed.clear();
        self.overflow += left;
        let ms = |a: bevy::platform::time::Instant, b: bevy::platform::time::Instant| (b - a).as_secs_f64() * 1e3;
        let t3 = bevy::platform::time::Instant::now();
        let st = &mut self.stats;
        *st = (st.0 + 1, st.1 + want_blocks - left, st.2 + slots_up, st.3 + ms(t1, t2), st.4 + ms(t2, t3), st.5 + dropped, st.6 + left, st.7.max(ms(t0, t3)));
        if st.0 == STATS_FRAMES {
            // (a line written takes a frame milliseconds)
            if self.print_stats {
                println!("{}", self.report());
            }
            self.stats = (0, 0, 0, 0.0, 0.0, 0, 0, 0.0);
        }
        self.frame += 1;
    }

    /// Writes library bricks into slots, (slot, brick): neighbours along x in one write.
    fn write_bricks(&self, queue: &wgpu::Queue, lib: &FieldLib, mut fresh: Vec<(u32, u32)>) {
        fresh.sort_unstable();
        let row = |s: u32| s as usize / self.px;
        let mut texels: Vec<[u8; 2]> = vec![];
        for run in fresh.chunk_by(|a, b| b.0 == a.0 + 1 && row(a.0) == row(b.0)) {
            let n = run.len();
            texels.resize(n * S3, [0; 2]);
            for (i, &(_, e)) in run.iter().enumerate() {
                let c = lib.chunk(e as usize / CHUNK);
                for (j, line) in c[e as usize % CHUNK * S3..][..S3].chunks_exact(9).enumerate() {
                    texels[(j * n + i) * 9..][..9].copy_from_slice(line);
                }
            }
            let s = run[0].0 as usize;
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x: (s % self.px * 9) as u32, y: (row(s as u32) % self.py * 9) as u32, z: (row(s as u32) / self.py * 9) as u32 },
                    aspect: wgpu::TextureAspect::All,
                },
                bytemuck::cast_slice(&texels),
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(18 * n as u32), rows_per_image: Some(9) },
                wgpu::Extent3d { width: 9 * n as u32, height: 9, depth_or_array_layers: 9 },
            );
        }
    }

    /// Resident MB and capacity; the uploads since the last report.
    pub fn report(&self) -> String {
        let mb = 1.0 / 1048576.0;
        let used = (self.cap - self.free.len()) * SLOT_BYTES + (self.n_blocks - self.free_blocks.len()) * PB3 * 4;
        let cap = self.cap * SLOT_BYTES + self.n_blocks * PB3 * 4;
        let st = &self.stats;
        let n = st.0.max(1) as f64;
        format!(
            "field pool: {:.1} of {:.1} MB resident ({} pages, {} bricks in {} slots); {} frames: {:.1} pages ({:.1} MB) uploaded a frame, decode {:.2} ms and write {:.2} ms a frame ({:.3} and {:.3} ms a page), slowest frame {:.1} ms, {} dropped, {} left out ({} in all)",
            used as f32 * mb,
            cap as f32 * mb,
            self.resident.len(),
            self.named,
            self.cap - self.free.len(),
            st.0,
            st.1 as f64 / n,
            (st.2 * SLOT_BYTES) as f64 / n * mb as f64,
            st.3 / n,
            st.4 / n,
            st.3 / st.1.max(1) as f64,
            st.4 / st.1.max(1) as f64,
            st.7,
            st.5,
            st.6,
            self.overflow
        )
    }
}
