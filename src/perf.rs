//! Per-pass GPU timestamps.
//!
//! Each GI pass is its own compute pass with `timestamp_writes`, which only needs
//! `Features::TIMESTAMP_QUERY` (works on Metal, unlike timestamps inside passes/encoders).
//! Results go through a small ring of readback buffers, so they lag a frame or two.
//!
//! A frame's timestamps are resolved by the next frame, from the other of two query sets. On Metal the resolve is a
//! blit in the same command buffer that does not wait for the counter samples of the passes before it: resolved in
//! their own frame, the last pass's samples could still be the previous frame's, and its time read as anything up to
//! a frame. One frame later every sample has long been written.
//!
//! A pair of its own round the whole frame (`PerfData::frame_ms`) also counts what no pass times: copies, clears, and
//! Bevy's own passes (the output on the window, the UI). Beside it, the frame's CPU sections (`PerfData::cpu`): on the
//! main thread `main` (the app's update) and `sync` (extraction; natively also the wait for the render thread), then on
//! the render thread (the same thread on the web) `render`, its total without the waits, of which `prepare` (with its
//! own parts before it), `encode`, `submit` and `present`; `acquire` and `gpu wait` are the waits.

use bevy::platform::time::Instant;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};

const MAX_PASSES: u32 = 64;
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
    /// EMA of the frame's span: first pass's start to last pass's end (diagnostic: passes that overlap or wait)
    pub span_ms: f64,
    /// the last timed frame's passes as (label, start, end) in ms from the frame's first start (PERF_TRACE)
    pub trace: Vec<(String, f64, f64)>,
    /// EMA of the whole frame's GPU time, from before its first command to after Bevy's last pass
    pub frame_ms: f64,
    /// EMA ms per CPU section, in the order first seen
    pub cpu: Vec<(String, f64)>,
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
    /// PERF_TRACE, --timing: every timed frame's ms per (label, its occurrence in the frame), in the order first seen,
    /// the passes' total (label "total"), the whole frame ("frame"), the CPU sections ("cpu <section>") and the main
    /// world's frame interval ("interval"); `run_stats` reads them
    pub run: Option<Vec<((String, usize), Vec<f64>)>>,
}

/// One line of `PerfData::run_stats`: a pass (label, its occurrence in the frame) or a summary.
pub struct RunStat {
    pub label: String,
    pub nth: usize,
    pub mean: f64,
    pub p95: f64,
    pub worst: f64,
    pub frames: usize,
}

impl PerfData {
    /// A frame's CPU section (ms).
    pub fn cpu(&mut self, label: &str, ms: f64) {
        match self.cpu.iter_mut().find(|(l, _)| l == label) {
            Some((_, e)) => *e += (ms - *e) * 0.05,
            None => self.cpu.push((label.into(), ms)),
        }
        if self.run.is_some() {
            self.log_run(format!("cpu {label}"), 0, ms);
        }
        if let Some(f) = CPU_FRAMES.lock().unwrap().as_mut().filter(|f| f.len() < MAX_MARKS) {
            if label == "main" {
                f.push(vec![]);
            }
            if let Some(f) = f.last_mut() {
                f.push((label.into(), ms));
            }
        }
    }

    pub fn log_run(&mut self, label: String, nth: usize, ms: f64) {
        let Some(run) = self.run.as_mut() else { return };
        match run.iter_mut().find(|(k, _)| k.1 == nth && k.0 == label) {
            Some((_, v)) => v.push(ms),
            None => run.push(((label, nth), vec![ms])),
        }
    }

    /// Per pass, then the summaries, over the frames that ran it: those logged from `from` (0..1) of the way on.
    pub fn run_stats(&self, from: f64) -> Vec<RunStat> {
        let Some(run) = &self.run else { return vec![] };
        let total = |k: &(String, usize)| matches!(k.0.as_str(), "total" | "frame" | "total B" | "frame B") || k.0 == "interval" || k.0.starts_with("cpu ");
        run.iter()
            .filter(|(k, _)| !total(k))
            .chain(run.iter().filter(|(k, _)| total(k)))
            .filter_map(|((l, nth), v)| {
                let mut h: Vec<f64> = v[(v.len() as f64 * from) as usize..].to_vec();
                if h.is_empty() {
                    return None;
                }
                let mean = h.iter().sum::<f64>() / h.len() as f64;
                h.sort_by(|a, b| a.total_cmp(b));
                let p95 = h[((h.len() as f64 * 0.95).ceil() as usize).clamp(1, h.len()) - 1];
                Some(RunStat { label: l.clone(), nth: *nth, mean, p95, worst: h[h.len() - 1], frames: h.len() })
            })
            .collect()
    }
}

pub type SharedPerf = Arc<Mutex<PerfData>>;

/// The web page reads the frames' GPU times (web.rs rc_timed). Frames are timed for it, for the HUD, in scripted runs and for the
/// reference (viewer.rs publish_state); others have no timestamps, as each costs the GPU time.
pub static TIMED: AtomicBool = AtomicBool::new(false);

/// Timed frames' own times, once asked for (web.rs rc_marks takes them): the frame's number, then on the GPU's clock (ms)
/// its start and end marks (the times `PerfData::frame_ms` lies between) and the end of its last pass.
pub static MARKS: Mutex<Option<Vec<[f64; 4]>>> = Mutex::new(None);
/// Every frame's CPU sections, once asked for (web.rs rc_cpu takes them): a frame starts at its `main`, and what the frame
/// before it did after its timing had closed (`sync` to `render`) stands in it.
pub static CPU_FRAMES: Mutex<Option<Vec<Vec<(String, f64)>>>> = Mutex::new(None);
/// frames kept while nobody takes them
const MAX_MARKS: usize = 4096;

struct Slot {
    buf: wgpu::Buffer,
    state: Arc<AtomicU8>,
    labels: Vec<String>,
    /// benchmark phase of the frame these timestamps belong to (FrameState::bench)
    bench: u8,
    /// the frame's CPU sections (GpuTimer::cpu)
    cpu: Vec<(String, f64)>,
    /// the frame's number (GpuTimer::frame)
    frame: u64,
}

pub struct GpuTimer {
    /// two query sets: this frame writes qs[cur], and resolves the previous frame's (qs[1 - cur], `prev`). Queries 0 and
    /// 1 are the whole frame's, 2 + 2i and 3 + 2i its pass i's
    qs: Vec<wgpu::QuerySet>,
    cur: usize,
    resolve: Option<wgpu::Buffer>,
    slots: Vec<Slot>,
    labels: Vec<String>,
    /// the previous frame's labels, benchmark phase and CPU sections, resolved this frame
    prev: (Vec<String>, u8, Vec<(String, f64)>),
    /// frames ended so far
    frame: u64,
    /// this frame's CPU sections so far
    cpu: Vec<(String, f64)>,
    /// between frame_begin and frame_end
    open: bool,
    /// this frame is timed
    timed: bool,
    period_ns: f32,
}

impl GpuTimer {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, perf: &SharedPerf) -> Self {
        let supported = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        {
            let mut p = perf.lock().unwrap();
            p.supported = supported;
            if std::env::var_os("PERF_TRACE").is_some() || crate::render::TIMING.load(Ordering::Relaxed) {
                p.run = Some(Vec::new());
            }
        }
        let size = (2 + MAX_PASSES * 2) as u64 * 8;
        let (qs, resolve, slots) = if supported {
            let qs = (0..2)
                .map(|_| device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("gi timestamps"),
                    ty: wgpu::QueryType::Timestamp,
                    count: 2 + MAX_PASSES * 2,
                }))
                .collect();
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
                    labels: vec![], bench: 0, cpu: vec![], frame: 0,
                })
                .collect();
            (qs, Some(resolve), slots)
        } else {
            (vec![], None, vec![])
        };
        Self { qs, cur: 0, resolve, slots, labels: vec![], prev: (vec![], 0, vec![]), frame: 0, cpu: vec![], open: false, timed: false, period_ns: queue.get_timestamp_period() }
    }

    /// A CPU section of this frame (ms), for `PerfData::cpu`, and logged with its passes in a benchmark (as
    /// "cpu <label>", not in the frame's GPU total). One that ends after frame_end goes with the next frame.
    pub fn cpu(&mut self, label: &str, ms: f64) {
        self.cpu.push((label.into(), ms));
    }

    pub fn frame_begin(&mut self, enc: &mut wgpu::CommandEncoder, timed: bool) {
        self.labels.clear();
        (self.open, self.timed) = (true, timed && !self.qs.is_empty());
        self.frame_stamp(enc, 0);
    }

    /// The whole frame's timestamp `i` (0 start, 1 end), written by an empty pass: timestamps outside passes are not in
    /// WebGPU. The end is the pass's own: a pass may begin while the ones before it still run.
    fn frame_stamp(&self, enc: &mut wgpu::CommandEncoder, i: u32) {
        let Some(query_set) = self.qs.get(self.cur).filter(|_| self.timed) else { return };
        enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("frame timestamp"),
            timestamp_writes: Some(wgpu::ComputePassTimestampWrites { query_set, beginning_of_pass_write_index: (i == 0).then_some(i), end_of_pass_write_index: (i == 1).then_some(i) }),
        });
    }

    /// Timestamp writes for the next compute pass, labelled `label` (None if the frame isn't timed, or has too many).
    pub fn writes(&mut self, label: &str) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        let qs = self.qs.get(self.cur).filter(|_| self.timed)?;
        let i = self.labels.len() as u32;
        if i >= MAX_PASSES {
            return None;
        }
        self.labels.push(label.to_string());
        Some(wgpu::ComputePassTimestampWrites {
            query_set: qs,
            beginning_of_pass_write_index: Some(2 + 2 * i),
            end_of_pass_write_index: Some(3 + 2 * i),
        })
    }

    pub fn render_writes(&mut self, label: &str) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        let qs = self.qs.get(self.cur).filter(|_| self.timed)?;
        let i = self.labels.len() as u32;
        if i >= MAX_PASSES {
            return None;
        }
        self.labels.push(label.to_string());
        Some(wgpu::RenderPassTimestampWrites {
            query_set: qs,
            beginning_of_pass_write_index: Some(2 + 2 * i),
            end_of_pass_write_index: Some(3 + 2 * i),
        })
    }

    /// After the frame's last pass (nothing if no frame_begin): resolve the previous frame's queries into a free readback
    /// slot (dropped if none is free), and switch query sets.
    pub fn frame_end(&mut self, enc: &mut wgpu::CommandEncoder, bench: u8, perf: &SharedPerf) {
        if !std::mem::take(&mut self.open) {
            self.cpu.clear();
            return;
        }
        {
            let mut p = perf.lock().unwrap();
            for (l, ms) in &self.cpu {
                p.cpu(l, *ms);
            }
        }
        if !self.timed {
            // (what was timed before is not a later frame's)
            self.cpu.clear();
            self.prev = Default::default();
            let mut p = perf.lock().unwrap();
            p.passes.clear();
            p.ema.clear();
            p.samples = 0;
            return;
        }
        self.frame_stamp(enc, 1);
        self.frame += 1;
        // PERF_SAME_FRAME: resolve in the frame itself (shows the race this avoids)
        let same = std::env::var_os("PERF_SAME_FRAME").is_some();
        let now = (std::mem::take(&mut self.labels), bench, std::mem::take(&mut self.cpu));
        let (labels, bench, cpu) = if same { now } else { std::mem::replace(&mut self.prev, now) };
        let qs = &self.qs[if same { self.cur } else { 1 - self.cur }];
        if !same {
            self.cur = 1 - self.cur;
        }
        let n = labels.len() as u32;
        let (Some(resolve), true) = (&self.resolve, n > 0) else { return };
        let Some(slot) = self.slots.iter_mut().find(|s| s.state.load(Ordering::Acquire) == FREE) else { return };
        enc.resolve_query_set(qs, 0..2 + 2 * n, resolve, 0);
        enc.copy_buffer_to_buffer(resolve, 0, &slot.buf, 0, (2 + 2 * n) as u64 * 8);
        slot.labels = labels;
        slot.bench = bench;
        slot.cpu = cpu;
        slot.frame = self.frame - !same as u64;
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
                    let (frame, ticks): ([u64; 2], Vec<u64>) = {
                        let Ok(view) = slot.buf.slice(..(2 + 2 * n as u64) * 8).get_mapped_range() else { slot.state.store(FREE, Ordering::Release); continue };
                        let t = bytemuck::cast_slice::<u8, u64>(&view);
                        ([t[0], t[1]], t[2..].to_vec())
                    };
                    slot.buf.unmap();
                    slot.state.store(FREE, Ordering::Release);
                    if let Some(m) = MARKS.lock().unwrap().as_mut().filter(|m| m.len() < MAX_MARKS) {
                        let last = (0..n).map(|i| ticks[2 * i + 1]).max().unwrap_or(0);
                        let [start, end, last] = [frame[0], frame[1], last].map(|t| t as f64 * self.period_ns as f64 / 1e6);
                        m.push([slot.frame as f64, start, end, last]);
                    }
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
                    let t0 = (0..n).map(|i| ticks[2 * i]).min().unwrap_or(0);
                    let t1 = (0..n).map(|i| ticks[2 * i + 1]).max().unwrap_or(0);
                    let ms_of = |t: u64| t.saturating_sub(t0) as f64 * self.period_ns as f64 / 1e6;
                    p.span_ms += (ms_of(t1) - p.span_ms) * a;
                    let frame = frame[1].saturating_sub(frame[0]) as f64 * self.period_ns as f64 / 1e6;
                    p.frame_ms += (frame - p.frame_ms) * a;
                    p.trace = slot.labels.iter().enumerate().map(|(i, l)| (l.clone(), ms_of(ticks[2 * i]), ms_of(ticks[2 * i + 1]))).collect();
                    // (a frame of the view's changed side, viewer.rs VIEW_AB, whose passes are " B", goes under a label of its own)
                    let b = if slot.labels.iter().any(|l| l.ends_with(" B")) { " B" } else { "" };
                    if let (Some(log), 2) = (p.log.as_mut(), slot.bench) {
                        let mut v: Vec<(String, f64)> = slot.labels.iter().enumerate().map(|(i, l)| {
                            (l.clone(), ticks[2 * i + 1].saturating_sub(ticks[2 * i]) as f64 * self.period_ns as f64 / 1e6)
                        }).collect();
                        v.push((format!("total{b}"), total));
                        v.push((format!("frame{b}"), frame));
                        v.extend(slot.cpu.iter().map(|(l, ms)| (format!("cpu {l}"), *ms)));
                        log.push(v);
                    }
                    if p.run.is_some() {
                        for (i, label) in slot.labels.iter().enumerate() {
                            let nth = slot.labels[..i].iter().filter(|l| *l == label).count();
                            p.log_run(label.clone(), nth, ticks[2 * i + 1].saturating_sub(ticks[2 * i]) as f64 * self.period_ns as f64 / 1e6);
                        }
                        p.log_run(format!("total{b}"), 0, total);
                        p.log_run(format!("frame{b}"), 0, frame);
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

/// The main world's update (viewer.rs main_start, main_end): when it started, and when it last ended.
static MAIN: Mutex<(Option<Instant>, Option<Instant>)> = Mutex::new((None, None));
/// The last frame interval and main world update (ms).
static LAST: Mutex<(f64, f64)> = Mutex::new((0.0, 0.0));

pub fn last_frame() -> (f64, f64) {
    *LAST.lock().unwrap()
}

/// The main world's update starts: its frame interval.
pub fn main_start(perf: &SharedPerf) {
    let now = Instant::now();
    if let Some(last) = MAIN.lock().unwrap().0.replace(now) {
        let ms = (now - last).as_secs_f64() * 1e3;
        LAST.lock().unwrap().0 = ms;
        perf.lock().unwrap().log_run("interval".into(), 0, ms);
    }
}

pub fn main_end(perf: &SharedPerf) {
    let now = Instant::now();
    let mut m = MAIN.lock().unwrap();
    m.1 = Some(now);
    if let Some(t) = m.0 {
        let ms = (now - t).as_secs_f64() * 1e3;
        LAST.lock().unwrap().1 = ms;
        perf.lock().unwrap().cpu("main", ms);
    }
}

/// ms since the main world's update ended (0 before the first)
pub fn since_main_end() -> f64 {
    MAIN.lock().unwrap().1.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3)
}

/// Time to the first frame with GI output: from the process's start natively (`mark_start`, main.rs), from the
/// page's navigation start on the web. Logged once.
static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();

pub fn mark_start() {
    START.get_or_init(Instant::now);
}

/// Web: time to the first frame of the start view (viewer.rs encode_start), logged once.
pub fn first_picture() {
    #[cfg(target_arch = "wasm32")]
    {
        static DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !DONE.swap(true, Ordering::Relaxed) {
            let ms = web_sys::window().and_then(|w| w.performance()).map_or(0.0, |p| p.now());
            web_sys::console::log_1(&format!("first picture: {ms:.0} ms after navigation start").into());
        }
    }
}

pub fn first_frame() {
    static DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if DONE.swap(true, Ordering::Relaxed) {
        return;
    }
    #[cfg(not(target_arch = "wasm32"))]
    println!("first frame: {:.0} ms after start", START.get().map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3));
    #[cfg(target_arch = "wasm32")]
    {
        let ms = web_sys::window().and_then(|w| w.performance()).map_or(0.0, |p| p.now());
        web_sys::console::log_1(&format!("first frame: {ms:.0} ms after navigation start").into());
    }
}
