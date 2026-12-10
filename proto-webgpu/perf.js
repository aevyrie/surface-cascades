// GPU/CPU timing for state.perf, the timing HUD, and benchmark statistics (WebGPU port of proto/perf.js).
//
// Modes:
//   'timer' — the 'timestamp-query' feature: every pass gets timestampWrites (begin/end), resolved once per frame
//             and read back asynchronously through a small ring of mappable buffers (results land 1-3 frames late).
//             These are true per-pass GPU durations (unlike ANGLE/Metal's WebGL timer queries).
//   'off'   — no per-pass timing; CPU frame time and fps still work.
// Usage per frame: perf.frameBegin(tag); passes use `timestampWrites: perf.pass(label)` in their pass descriptors;
// perf.frameEnd(encoder, cpuMs) before finishing the encoder; perf.afterSubmit() after queue.submit().
// (Interface change vs WebGL: begin(label)/end(label) became pass(label) -> GPUComputePassTimestampWrites | undefined.)
// perf.onSample(fn) receives every completed frame: { tag, passes: {label: ms}, total, span, cpu, interval }.

const EMA = 0.08;
const MAXQ = 64;          // timestamps per frame (32 passes)
const RING = 6;           // readback buffers in flight

export function createPerf(gpu, { mode: want } = {}) {
  const { device, hasTimestamps } = gpu;
  let mode = want && want !== 'auto' && want !== 'sync' ? want : (hasTimestamps ? 'timer' : 'off');
  if (mode === 'timer' && !hasTimestamps) mode = 'off';
  const listeners = [], order = [], ema = new Map();
  let emaTotal = 0, emaSpan = 0, emaCpu = 0, emaFrame = 0, lastNow = 0, fps = 0;
  let cur = null, hiddenFrames = 0, dropped = 0, quantized = null, pendingN = 0, coarse = 0, fine = 0;

  let qs = null, resolve = null, lastRaw = null;
  const free = [];
  if (hasTimestamps) {
    qs = device.createQuerySet({ type: 'timestamp', count: MAXQ, label: 'perf timestamps' });
    resolve = device.createBuffer({ size: MAXQ * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC, label: 'perf resolve' });
    for (let i = 0; i < RING; i++) free.push(device.createBuffer({ size: MAXQ * 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, label: 'perf readback ' + i }));
  }

  function complete(f, res, span) {
    let total = 0;
    for (const k in res) { total += res[k]; if (!ema.has(k)) { order.push(k); ema.set(k, res[k]); } else ema.set(k, ema.get(k) + (res[k] - ema.get(k)) * EMA); }
    emaTotal += (total - emaTotal) * (emaTotal ? EMA : 1);
    if (span != null) emaSpan += (span - emaSpan) * (emaSpan ? EMA : 1);
    const s = { tag: f.tag, passes: res, total, span, cpu: f.cpu, interval: f.interval };
    for (const fn of listeners) fn(s);
  }

  return {
    get mode() { return mode; },
    hasTimer: !!hasTimestamps,
    setMode(m) { if (m === 'timer' && !hasTimestamps) m = 'off'; ema.clear(); order.length = 0; emaTotal = 0; emaSpan = 0; mode = m; },
    // timestampWrites for a pass descriptor, or undefined when not timing this frame.
    pass(label) {
      if (!cur || !cur.buf || cur.labels.length * 2 + 2 > MAXQ) return undefined;
      const i = cur.labels.length * 2;
      cur.labels.push(label);
      return { querySet: qs, beginningOfPassWriteIndex: i, endOfPassWriteIndex: i + 1 };
    },
    frameBegin(tag, now = performance.now()) {
      const interval = lastNow ? now - lastNow : 0; lastNow = now;
      if (interval > 0 && interval < 1000) { emaFrame += (interval - emaFrame) * (emaFrame ? EMA : 1); fps = 1000 / emaFrame; }
      if (typeof document !== 'undefined' && document.hidden) hiddenFrames++;
      cur = { tag, labels: [], interval, buf: null };
      if (mode === 'timer') { cur.buf = free.pop() || null; if (!cur.buf) dropped++; }
    },
    frameEnd(enc, cpuMs) {
      if (!cur) return;
      cur.cpu = cpuMs;
      emaCpu += (cpuMs - emaCpu) * (emaCpu ? EMA : 1);
      if (cur.buf && cur.labels.length) {
        const n = cur.labels.length * 2;
        enc.resolveQuerySet(qs, 0, n, resolve, 0);
        enc.copyBufferToBuffer(resolve, 0, cur.buf, 0, n * 8);
      } else {
        if (cur.buf) free.push(cur.buf);
        cur.buf = null;
        if (mode !== 'timer') complete(cur, {}, null);
      }
    },
    afterSubmit() {
      const f = cur; cur = null;
      if (!f || !f.buf) return;
      pendingN++;
      f.buf.mapAsync(GPUMapMode.READ).then(() => {
        pendingN--;
        const t = new BigInt64Array(f.buf.getMappedRange(0, f.labels.length * 16));
        // Passes run in submission order, but on Apple (TBDR) GPUs a render pass's begin timestamp is taken when its
        // vertex stage starts, which can be long before the previous pass finishes. So each pass is charged from
        // max(its begin, the latest end of earlier passes) to its end: per-pass times then sum to the GPU span.
        const res = {}; let t0 = null, t1 = null, ok = true, prevEnd = null;
        f.labels.forEach((k, i) => {
          let a = t[2 * i]; const b = t[2 * i + 1];
          if (a === 0n && b === 0n) { ok = false; return; }
          // (a pass that finished before the earlier ones, e.g. the mesh G-buffer raster running alongside the cascade
          // compute passes, keeps its own begin..end)
          if (prevEnd !== null && prevEnd > a && prevEnd < b) a = prevEnd;
          if (prevEnd === null || b > prevEnd) prevEnd = b;
          const d = Number(b - a);
          if (d % 100000 === 0) coarse++; else fine++;
          res[k] = (res[k] || 0) + Math.max(0, d) / 1e6;
          if (t0 === null || t[2 * i] < t0) t0 = t[2 * i]; if (t1 === null || b > t1) t1 = b;
        });
        if (t0 !== null) lastRaw = f.labels.map((k, i) => [k, Number(t[2 * i] - t0) / 1e6, Number(t[2 * i + 1] - t0) / 1e6]);
        const span = t1 !== null ? Number(t1 - t[0]) / 1e6 : null;   // first pass begin -> last end (read before unmap)
        f.buf.unmap(); free.push(f.buf);
        if (ok && mode === 'timer') complete(f, res, span);
      }, () => { pendingN--; });
    },
    get pending() { return pendingN; },
    get lastRaw() { return lastRaw; },   // [label, begin ms, end ms] relative to the frame's first timestamp
    get disjoints() { return 0; },
    get hiddenFrames() { return hiddenFrames; },
    get dropped() { return dropped; },
    // Chrome quantizes timestamps to 100 µs unless chrome://flags "WebGPU Developer Features" is enabled.
    get quantized() { return coarse > 20 && fine === 0; },
    warnings() {
      const w = [];
      if (typeof document !== 'undefined' && document.hidden) w.push('tab is hidden: rAF throttled, timings meaningless');
      else if (emaFrame > 250) w.push('frame interval > 250 ms: tab likely throttled/backgrounded');
      if (!hasTimestamps) w.push("WebGPU 'timestamp-query' feature unavailable: no per-pass GPU timing");
      if (this.quantized) w.push('timestamps are quantized to 100 µs (Chrome default; enable chrome://flags/#enable-webgpu-developer-features for full resolution). Per-pass values are averages of quantized samples.');
      return w;
    },
    onSample(fn) { listeners.push(fn); return () => listeners.splice(listeners.indexOf(fn), 1); },
    smoothed() { return { passes: order.map(k => [k, ema.get(k)]), total: emaTotal, span: emaSpan, cpu: emaCpu, frame: emaFrame, fps }; },
    get suspect() { return false; },
  };
}

// ---- statistics -------------------------------------------------------------------------------------------------

export function stat(xs) {
  if (!xs.length) return { avg: 0, p50: 0, p95: 0, max: 0, n: 0 };
  const s = [...xs].sort((a, b) => a - b), q = p => s[Math.min(s.length - 1, Math.floor(p * s.length))];
  const r = v => Math.round(v * 1000) / 1000;
  return { avg: r(s.reduce((a, b) => a + b, 0) / s.length), p50: r(q(0.5)), p95: r(q(0.95)), max: r(s[s.length - 1]), n: s.length };
}

export function summarise(samples) {
  const labels = [];
  for (const s of samples) for (const k in s.passes) if (!labels.includes(k)) labels.push(k);
  const passes = {};
  for (const k of labels) passes[k] = stat(samples.map(s => s.passes[k] || 0));
  const frame = stat(samples.map(s => s.interval).filter(x => x > 0));
  return {
    passes,
    total: stat(samples.map(s => s.total)),
    span: stat(samples.map(s => s.span ?? 0)),
    cpu: stat(samples.map(s => s.cpu)),
    frame,
    fps: frame.avg ? Math.round(10000 / frame.avg) / 10 : 0,
    frames: samples.length,
  };
}

// ---- HUD --------------------------------------------------------------------------------------------------------

const f2 = v => (v == null || isNaN(v)) ? '-' : v.toFixed(2);

export function hudHtml(perf, extra = '') {
  const s = perf.smoothed();
  const modeNote = { timer: 'WebGPU timestamp queries (per pass)', off: perf.hasTimer ? 'per-pass timing off' : "timestamp-query unavailable: NO per-pass GPU timing" }[perf.mode];
  const max = Math.max(1e-6, ...s.passes.map(p => p[1]));
  let h = `<div class="hudtitle">${modeNote}</div>`;
  for (const w of perf.warnings()) h += `<div class="err" style="max-width:340px">⚠ ${w}</div>`;
  h += `<table class="perf"><tr><th>pass</th><th>GPU ms</th><th></th></tr>`;
  for (const [k, v] of s.passes) h += `<tr><td>${k}</td><td>${f2(v)}</td><td class="bar"><i style="width:${Math.round(60 * v / max)}px"></i></td></tr>`;
  if (perf.mode !== 'off') {
    h += `<tr class="tot"><td>Σ passes</td><td>${f2(s.total)}</td><td></td></tr>`;
    h += `<tr><td>GPU span</td><td>${f2(s.span)}</td><td class="dim">first→last</td></tr>`;
  }
  h += `<tr><td>CPU submit</td><td>${f2(s.cpu)}</td><td></td></tr>`;
  h += `<tr><td>frame</td><td>${f2(s.frame)}</td><td>${s.fps ? s.fps.toFixed(0) + ' fps' : ''}</td></tr></table>`;
  return h + extra;
}
