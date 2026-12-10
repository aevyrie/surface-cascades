// GPU/CPU timing for state.perf, the timing HUD, and benchmark statistics. See INTERFACES.md.
//
// Modes:
//   'timer' — EXT_disjoint_timer_query_webgl2 (accurate, async: results arrive a few frames late)
//   'sync'  — fallback: CPU wall time around each pass with a GPU sync (readPixels) before and after.
//             Serialises the pipeline, so absolute numbers are inflated; relative numbers are still useful.
//   'off'   — no per-pass timing (begin/end are no-ops); CPU frame time and fps still work.
//
// Usage per frame: perf.frameBegin(tag); ...passes call perf.begin(label)/perf.end(label)...; perf.frameEnd(cpuMs).
// perf.onSample(fn) receives every completed frame: { tag, passes: {label: ms}, total, cpu }.

const EMA = 0.08;      // smoothing factor for HUD numbers
const MAX_PENDING = 600;   // frames whose timer results haven't landed yet (latency can be long under GPU contention)

export function createPerf(gl, { mode: want } = {}) {
  const ext = gl.getExtension('EXT_disjoint_timer_query_webgl2');
  let mode = want && want !== 'auto' ? want : (ext ? 'timer' : 'off');
  if (mode === 'timer' && !ext) mode = 'off';

  const pool = [], pending = [], listeners = [];
  const order = [];                 // labels in first-seen order
  const ema = new Map();            // label -> smoothed ms
  let emaTotal = 0, emaCpu = 0, emaFrame = 0, lastNow = 0, fps = 0;
  let cur = null, active = null, nesting = 0;
  let flush = true;
  let disjoints = 0, lastDisjoint = -1e9, hiddenFrames = 0;
  const px = new Uint8Array(4);

  function sync() {
    const rf = gl.getParameter(gl.READ_FRAMEBUFFER_BINDING);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, rf);
  }

  function begin(label) {
    if (!cur || mode === 'off') return;
    if (active) { nesting++; return; }          // timer queries can't nest: only the outermost pass is timed
    if (mode === 'timer') {
      const q = pool.pop() || gl.createQuery();
      if (flush) gl.flush();        // ANGLE/Metal: start a fresh command buffer so the query spans only this pass
      gl.beginQuery(ext.TIME_ELAPSED_EXT, q);
      active = { label, q };
    } else {
      sync();
      active = { label, t: performance.now() };
    }
  }

  function end(label) {
    if (!active) return;
    if (nesting > 0 && label !== active.label) { nesting--; return; }
    if (mode === 'timer') {
      gl.endQuery(ext.TIME_ELAPSED_EXT);
      if (flush) gl.flush();
      cur.queries.push(active);
    } else {
      sync();
      cur.res[active.label] = (cur.res[active.label] || 0) + performance.now() - active.t;
    }
    active = null; nesting = 0;
  }

  function complete(f, res) {
    let total = 0;
    for (const k in res) { total += res[k]; if (!ema.has(k)) { order.push(k); ema.set(k, res[k]); } else ema.set(k, ema.get(k) + (res[k] - ema.get(k)) * EMA); }
    emaTotal += (total - emaTotal) * (emaTotal ? EMA : 1);
    const s = { tag: f.tag, passes: res, total, cpu: f.cpu, interval: f.interval };
    for (const fn of listeners) fn(s);
  }

  function poll() {
    if (mode !== 'timer' || !pending.length) return;
    if (gl.getParameter(ext.GPU_DISJOINT_EXT)) {   // timings invalid: drop everything in flight
      disjoints++; lastDisjoint = performance.now();
      for (const f of pending) for (const a of f.queries) pool.push(a.q);
      pending.length = 0;
      return;
    }
    while (pending.length) {
      const f = pending[0];
      const last = f.queries[f.queries.length - 1];
      if (last && !gl.getQueryParameter(last.q, gl.QUERY_RESULT_AVAILABLE)) break;
      pending.shift();
      const res = {};
      for (const a of f.queries) {
        res[a.label] = (res[a.label] || 0) + gl.getQueryParameter(a.q, gl.QUERY_RESULT) / 1e6;
        pool.push(a.q);
      }
      complete(f, res);
    }
  }

  return {
    get mode() { return mode; },
    hasTimer: !!ext,
    setMode(m) {
      if (m === 'timer' && !ext) m = 'off';
      for (const f of pending) for (const a of f.queries) pool.push(a.q);
      pending.length = 0; ema.clear(); order.length = 0; emaTotal = 0;
      mode = m;
    },
    begin, end,
    get flush() { return flush; }, set flush(v) { flush = !!v; },
    frameBegin(tag, now = performance.now()) {
      poll();
      const interval = lastNow ? now - lastNow : 0; lastNow = now;
      if (interval > 0 && interval < 1000) { emaFrame += (interval - emaFrame) * (emaFrame ? EMA : 1); fps = 1000 / emaFrame; }
      if (typeof document !== 'undefined' && document.hidden) hiddenFrames++;
      cur = { tag, queries: [], res: {}, interval };
    },
    frameEnd(cpuMs) {
      if (!cur) return;
      if (active) end(active.label);
      cur.cpu = cpuMs;
      emaCpu += (cpuMs - emaCpu) * (emaCpu ? EMA : 1);
      if (mode === 'timer') { pending.push(cur); if (pending.length > MAX_PENDING) { const f = pending.shift(); for (const a of f.queries) pool.push(a.q); } }
      else complete(cur, mode === 'sync' ? cur.res : {});
      cur = null;
    },
    get pending() { return pending.length; },
    get disjoints() { return disjoints; },
    get hiddenFrames() { return hiddenFrames; },
    // Reasons the current numbers can't be trusted (empty = fine).
    warnings() {
      const w = [];
      if (typeof document !== 'undefined' && document.hidden) w.push('tab is hidden: rAF throttled, timings meaningless');
      else if (emaFrame > 250) w.push('frame interval > 250 ms: tab likely throttled/backgrounded');
      if (performance.now() - lastDisjoint < 3000) w.push(`GPU disjoint (${disjoints}×): timer results dropped`);
      if (this.suspect) w.push("GPU total exceeds frame time: this driver's timer queries are not per-pass (ANGLE/Metal?) or other tabs share the GPU; treat per-pass numbers as relative only");
      return w;
    },
    onSample(fn) { listeners.push(fn); return () => listeners.splice(listeners.indexOf(fn), 1); },
    smoothed() { return { passes: order.map(k => [k, ema.get(k)]), total: emaTotal, cpu: emaCpu, frame: emaFrame, fps }; },
    // GPU time can't exceed the frame interval at steady state (without a GPU-bound backlog). When it does by a wide
    // margin, the driver's timer queries are not per-pass (seen on ANGLE/Metal: spans include queueing and other
    // contexts' work, values grow monotonically through the frame).
    get suspect() { return mode === 'timer' && emaFrame > 0 && emaTotal > 1.3 * emaFrame + 1; },
  };
}

// ---- statistics -------------------------------------------------------------------------------------------------

export function stat(xs) {
  if (!xs.length) return { avg: 0, p50: 0, p95: 0, max: 0, n: 0 };
  const s = [...xs].sort((a, b) => a - b), q = p => s[Math.min(s.length - 1, Math.floor(p * s.length))];
  const r = v => Math.round(v * 1000) / 1000;
  return { avg: r(s.reduce((a, b) => a + b, 0) / s.length), p50: r(q(0.5)), p95: r(q(0.95)), max: r(s[s.length - 1]), n: s.length };
}

// Summarise benchmark samples ({passes, total, cpu, interval}) into per-pass stats.
export function summarise(samples) {
  const labels = [];
  for (const s of samples) for (const k in s.passes) if (!labels.includes(k)) labels.push(k);
  const passes = {};
  for (const k of labels) passes[k] = stat(samples.map(s => s.passes[k] || 0));
  const frame = stat(samples.map(s => s.interval).filter(x => x > 0));
  return {
    passes,
    total: stat(samples.map(s => s.total)),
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
  const modeNote = { timer: 'GPU timer queries', sync: 'sync timing (approx., serialised)', off: perf.hasTimer ? 'per-pass timing off' : 'EXT_disjoint_timer_query_webgl2 unavailable' }[perf.mode];
  const max = Math.max(1e-6, ...s.passes.map(p => p[1]));
  let h = `<div class="hudtitle">${modeNote}</div>`;
  for (const w of perf.warnings()) h += `<div class="err" style="max-width:340px">⚠ ${w}</div>`;
  h += `<table class="perf"><tr><th>pass</th><th>GPU ms</th><th></th></tr>`;
  for (const [k, v] of s.passes) h += `<tr><td>${k}</td><td>${f2(v)}</td><td class="bar"><i style="width:${Math.round(60 * v / max)}px"></i></td></tr>`;
  if (perf.mode !== 'off') h += `<tr class="tot"><td>total GPU</td><td>${f2(s.total)}</td><td></td></tr>`;
  h += `<tr><td>CPU submit</td><td>${f2(s.cpu)}</td><td></td></tr>`;
  h += `<tr><td>frame</td><td>${f2(s.frame)}</td><td>${s.fps ? s.fps.toFixed(0) + ' fps' : ''}</td></tr></table>`;
  return h + extra;
}
