//! Per-pass GPU timestamps.
//!
//! Each GI pass is its own compute pass with `timestamp_writes`, which only needs
//! `Features::TIMESTAMP_QUERY` (works on Metal, unlike timestamps inside passes/encoders).
//! Results go through a small ring of readback buffers, so they lag a frame or two.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex};

const MAX_PASSES: u32 = 32;
const FREE: u8 = 0;
const COPIED: u8 = 1;
const MAPPING: u8 = 2;
const MAPPED: u8 = 3;

/// Smoothed per-pass GPU time in ms, shared with the main world for the HUD.
#[derive(Default)]
pub struct PerfData {
    pub supported: bool,
    /// the last timed frame's passes: (pass order, label) -> EMA ms
    pub passes: BTreeMap<(usize, String), f64>,
    /// EMA ms per (label, its occurrence in the frame): a pass keeps its average while passes before it come and go
    /// (a conditional pass, an overlay, a debug view)
    ema: std::collections::HashMap<(String, usize), f64>,
    pub total_ms: f64,
    pub samples: u64,
    /// GPU frames timed during a benchmark warm-up
    pub warm_samples: u32,
    /// reference views: complete passes, paths per frame, internal resolution, error stats
    /// (relL1, MRE, MAE, RMSE, samples at measurement, gradL1: relative L1 of the luminance gradient,
    /// ratio: mean rc / mean reference luminance)
    pub ref_samples: u32,
    pub ref_paths: u32,
    pub ref_res: [u32; 2],
    pub ref_err: Option<[f64; 7]>,
    /// benchmark: when Some, every resolved frame's per-pass GPU ms is appended (label, ms)
    pub log: Option<Vec<Vec<(String, f64)>>>,
}

pub type SharedPerf = Arc<Mutex<PerfData>>;

struct Slot {
    buf: wgpu::Buffer,
    state: Arc<AtomicU8>,
    labels: Vec<String>,
    /// benchmark phase of the frame these timestamps belong to (FrameState::bench)
    bench: u8,
}

pub struct GpuTimer {
    qs: Option<wgpu::QuerySet>,
    resolve: Option<wgpu::Buffer>,
    slots: Vec<Slot>,
    labels: Vec<String>,
    period_ns: f32,
}

impl GpuTimer {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, perf: &SharedPerf) -> Self {
        let supported = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        perf.lock().unwrap().supported = supported;
        let size = (MAX_PASSES * 2) as u64 * 8;
        let (qs, resolve, slots) = if supported {
            let qs = device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("gi timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count: MAX_PASSES * 2,
            });
            let resolve = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gi timestamps resolve"),
                size,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let slots = (0..8)
                .map(|_| Slot {
                    buf: device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("gi timestamps readback"),
                        size,
                        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                        mapped_at_creation: false,
                    }),
                    state: Arc::new(AtomicU8::new(FREE)),
                    labels: vec![], bench: 0,
                })
                .collect();
            (Some(qs), Some(resolve), slots)
        } else {
            (None, None, vec![])
        };
        Self { qs, resolve, slots, labels: vec![], period_ns: queue.get_timestamp_period() }
    }

    pub fn frame_begin(&mut self) {
        self.labels.clear();
    }

    /// Timestamp writes for the next compute pass, labelled `label` (None if unsupported/full).
    pub fn writes(&mut self, label: &str) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        let qs = self.qs.as_ref()?;
        let i = self.labels.len() as u32;
        if i >= MAX_PASSES {
            return None;
        }
        self.labels.push(label.to_string());
        Some(wgpu::ComputePassTimestampWrites {
            query_set: qs,
            beginning_of_pass_write_index: Some(2 * i),
            end_of_pass_write_index: Some(2 * i + 1),
        })
    }

    pub fn render_writes(&mut self, label: &str) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        let qs = self.qs.as_ref()?;
        let i = self.labels.len() as u32;
        if i >= MAX_PASSES {
            return None;
        }
        self.labels.push(label.to_string());
        Some(wgpu::RenderPassTimestampWrites {
            query_set: qs,
            beginning_of_pass_write_index: Some(2 * i),
            end_of_pass_write_index: Some(2 * i + 1),
        })
    }

    /// Resolve this frame's queries into a free readback slot (dropped if none is free).
    pub fn frame_end(&mut self, enc: &mut wgpu::CommandEncoder, bench: u8) {
        let (Some(qs), Some(resolve)) = (&self.qs, &self.resolve) else { return };
        let n = self.labels.len() as u32;
        if n == 0 {
            return;
        }
        let Some(slot) = self.slots.iter_mut().find(|s| s.state.load(Ordering::Acquire) == FREE) else { return };
        enc.resolve_query_set(qs, 0..2 * n, resolve, 0);
        enc.copy_buffer_to_buffer(resolve, 0, &slot.buf, 0, 2 * n as u64 * 8);
        slot.labels = std::mem::take(&mut self.labels);
        slot.bench = bench;
        slot.state.store(COPIED, Ordering::Release);
    }

    /// Call after the frame's command buffers were submitted.
    pub fn after_submit(&mut self, perf: &SharedPerf) {
        for slot in &mut self.slots {
            match slot.state.load(Ordering::Acquire) {
                COPIED => {
                    slot.state.store(MAPPING, Ordering::Release);
                    let st = slot.state.clone();
                    slot.buf.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                        st.store(if r.is_ok() { MAPPED } else { FREE }, Ordering::Release);
                    });
                }
                MAPPED => {
                    let n = slot.labels.len();
                    let ticks: Vec<u64> = {
                        let Ok(view) = slot.buf.slice(..(2 * n as u64 * 8)).get_mapped_range() else { slot.state.store(FREE, Ordering::Release); continue };
                        bytemuck::cast_slice::<u8, u64>(&view).to_vec()
                    };
                    slot.buf.unmap();
                    slot.state.store(FREE, Ordering::Release);
                    let mut p = perf.lock().unwrap();
                    let a = if p.samples == 0 { 1.0 } else { 0.05 };
                    let mut total = 0.0;
                    p.passes.clear();
                    for (i, label) in slot.labels.iter().enumerate() {
                        let ms = ticks[2 * i + 1].saturating_sub(ticks[2 * i]) as f64 * self.period_ns as f64 / 1e6;
                        total += ms;
                        let nth = slot.labels[..i].iter().filter(|l| *l == label).count();
                        let e = p.ema.entry((label.clone(), nth)).or_insert(ms);
                        *e += (ms - *e) * a;
                        let v = *e;
                        p.passes.insert((i, label.clone()), v);
                    }
                    p.total_ms += (total - p.total_ms) * a;
                    if let (Some(log), 2) = (p.log.as_mut(), slot.bench) {
                        let mut v: Vec<(String, f64)> = slot.labels.iter().enumerate().map(|(i, l)| {
                            (l.clone(), ticks[2 * i + 1].saturating_sub(ticks[2 * i]) as f64 * self.period_ns as f64 / 1e6)
                        }).collect();
                        v.push(("total".into(), total));
                        log.push(v);
                    }
                    p.samples += 1;
                    if slot.bench == 1 {
                        p.warm_samples += 1;
                    }
                }
                _ => {}
            }
        }
    }
}
