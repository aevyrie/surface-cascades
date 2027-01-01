// For devices without developer tools: `ui=hitch` records the frames of the running scene for 15 seconds and shows what the
// late ones have in common; `ui=cost` shows what a frame takes at Low and at High, and at Low with one thing changed at a time.
// app.js imports it before the renderer starts, so that its frames go through here.
const SECONDS = 15, SETTLE = 8;
const COST = new URLSearchParams(location.search).get('ui').split(',').includes('cost');   // (read now: app.js rewrites `ui`)
const med = a => a.length ? [...a].sort((x, y) => x - y)[a.length >> 1] : 0;
const frames = [];     // {t: the display's time, ms: the page's work, kb: written to the GPU, sub: submits, gpu: ms until the GPU was done}
let cur = null, timers = [], tasks = [];

const raf = window.requestAnimationFrame.bind(window);
let held = null;       // while an array: the frames asked for, which wait (commands)
window.requestAnimationFrame = f => raf(t => {
  if (held) { held.push(f); return; }
  if (!cur || cur.t !== t) { cur = { t, ms: 0, kb: 0, sub: 0, gpu: 0 }; frames.push(cur); if (frames.length > 20000) frames.splice(0, 10000); }
  const a = performance.now(); f(t); cur.ms += performance.now() - a;
});
const every = window.setInterval.bind(window);
window.setInterval = (f, ms, ...a) => every(() => { const t = performance.now(); f(...a); timers.push([t, performance.now() - t]); }, ms);
let device = null, untimed = false;   // the device that draws (early.js may make it before this file runs); untimed: its passes carry no timestamps but the frame's first and last (perf.rs)
if (window.GPUQueue) {
  const { createCommandEncoder } = GPUDevice.prototype, C = GPUCommandEncoder.prototype;
  GPUDevice.prototype.createCommandEncoder = function (d) { device = this; return createCommandEncoder.call(this, d); };
  for (const k of ['beginComputePass', 'beginRenderPass']) {
    const begin = C[k]; C[k] = function (d) { return begin.call(this, untimed && d?.timestampWrites && d.label !== 'frame timestamp' ? { ...d, timestampWrites: undefined } : d); };
  }
  const Q = GPUQueue.prototype, { submit, writeBuffer, writeTexture } = Q;
  Q.submit = function (b) {
    const r = submit.call(this, b), c = cur, a = performance.now();
    if (c && !c.sub++) this.onSubmittedWorkDone().then(() => { c.gpu = performance.now() - a; }, () => {});
    return r;
  };
  // (a view's size is in elements, a buffer's in bytes)
  Q.writeBuffer = function (b, o, d, from = 0, n) { if (cur) cur.kb += (n ?? (d.length ?? d.byteLength) - from) * (d.BYTES_PER_ELEMENT ?? 1) / 1024; return n === undefined ? writeBuffer.call(this, b, o, d, from) : writeBuffer.call(this, b, o, d, from, n); };
  Q.writeTexture = function (to, d, l, s) { if (cur) cur.kb += d.byteLength / 1024; return writeTexture.call(this, to, d, l, s); };
}
try { new PerformanceObserver(l => { for (const e of l.getEntries()) tasks.push([e.startTime, e.duration]); }).observe({ type: 'longtask' }); } catch {}

function report(F, tm, tk) {
  const st = JSON.parse(window.rc.state()), iv = F.slice(1).map((f, i) => f.t - F[i].t), m = med(iv);
  // a late frame is shown over 1.6 times the usual interval after the one before it, whose work is the one that was too long
  const late = [], fine = []; iv.forEach((d, i) => (d > 1.6 * m ? late : fine).push(i));
  const at = late.map(i => F[i + 1].t - F[0].t), gaps = at.slice(1).map((t, i) => Math.round(t - at[i]));
  const of = (I, k) => med(I.map(i => F[i][k])).toFixed(1);
  // the spacing at which late frames repeat best: the share of them with another that much later (20 ms either way)
  const near = p => at.filter(t => at.some(u => Math.abs(u - t - p) < 20)).length / Math.max(at.length, 1);
  let best = [0, 0]; for (let p = 100; p <= 3000; p += 10) { const s = near(p); if (s > best[1] + .05) best = [p, s]; }
  const cpu = [...st.cpu].sort((a, b) => b[1] - a[1]).slice(0, 8).map(([k, v]) => `${k} ${v.toFixed(1)}`).join(', ');
  const top = [...st.passes].sort((a, b) => b[1] - a[1]).slice(0, 6).map(([k, v]) => `${k} ${v.toFixed(1)}`).join(', ');
  return [`${st.scene}, ${st.res.join('x')}, screen ${innerWidth}x${innerHeight} at ${devicePixelRatio.toFixed(2)}, quality ${st.controls.shadowQuality}`,
    navigator.userAgent.replace(/^Mozilla\/5.0 /, ''),
    `${F.length} frames in ${SECONDS} s; usual interval ${m.toFixed(1)} ms, longest ${Math.max(...iv).toFixed(0)}`,
    `late frames: ${late.length}; best repeating spacing ${best[0]} ms (${(100 * best[1]).toFixed(0)} %)`,
    `ms between late frames: ${gaps.slice(0, 40).join(' ')}`,
    `how late (ms): ${late.slice(0, 40).map(i => iv[i].toFixed(0)).join(' ')}`,
    `                 before a late frame | otherwise`,
    `page's work ms   ${of(late, 'ms')} | ${of(fine, 'ms')}`,
    `until GPU done   ${of(late, 'gpu')} | ${of(fine, 'gpu')}`,
    `KB to the GPU    ${of(late, 'kb')} | ${of(fine, 'kb')}`,
    `submits          ${of(late, 'sub')} | ${of(fine, 'sub')}`,
    `timers: ${tm.length}, longest ${Math.max(0, ...tm.map(x => x[1])).toFixed(1)} ms; long tasks: ${tk.length}, longest ${Math.max(0, ...tk.map(x => x[1])).toFixed(0)} ms`,
    `GPU frame ${st.gpuFrame.toFixed(1)} ms: ${top}`, `CPU ms: ${cpu}`].join('\n');
}

// `ui=cost`: what a frame takes at the Low and the High preset, pass by pass, then with one thing changed at a time from Low
// (TRIES, a line of the table each): settings, none that needs other pipelines (app.js SAME), as no frame is drawn while those
// compile; or a function that is told whether the change is on. Last, what commands cost that do no work (commands).
const TRIES = [['no direct light', { direct: 0 }],
  // its parts (viewer.rs SKIP); what `no direct light` saves beyond them is the updates of the probes' shadow factors
  [' no direct passes', { skip: 'passes' }], [' none at probe hits', { skip: 'probehits' }],
  ['nothing moves', { freeze: 1 }], ['no motion blur', { motionBlur: 0 }], ['2 near rays', { nearRays: 2 }],
  ['1/4 of the pixels', {}, on => { document.getElementById('wrap').style.cssText = on ? 'width:50%;height:50%' : ''; }],
  ['no pass timers', {}, on => { untimed = on; }], ['six things off', { freezeCascades: 1, freeze: 1, direct: 0, near: 0, flare: 0, taa: 0 }]];
// seconds: COMMANDS for commands; for the scene to settle; Low at the start and the end, and what goes before the end one; each of the four blocks of
// Low and High, and of a line (without the change, with it twice, and without it again, so a phone that slows down counts in
// both alike); and how much of a block passes before its frames count
const FIRST = 6, PLAIN = 4, LAST = 2, PRESET = 4, BLOCK = 2, DROP = .5, COMMANDS = 3;
const mean = a => a.reduce((s, x) => s + x, 0) / a.length, fast = a => mean(a.sort((x, y) => x - y).slice(0, Math.ceil(.9 * a.length)));   // fast: without the slowest tenth
// what `sec` seconds of frames take: on the GPU's clock from a frame's first mark to its last (perf.rs MARKS; without the
// slowest tenth, as single long frames would decide so short a mean), and shown
async function frameMs(sec) {
  window.rc.marks(); frames.length = 0;
  await sleep(sec * 1000);
  const g = []; let m; do { m = window.rc.marks(); for (let i = 0; i < m.length; i += 4) g.push(m[i + 2] - m[i + 1]); } while (g.length < 3 && !await sleep(250));
  return { gpu: fast(g), shown: (frames.at(-1).t - frames[0].t) / (frames.length - 1) };
}
// the passes' times by label (perf.rs: running means, over the last second or two)
const passes = () => { const o = {}; for (const [k, v] of JSON.parse(window.rc.state()).passes) o[k] = (o[k] ?? 0) + v; return o; };
// What commands cost the GPU that do no work, and a plain read of a large buffer: the frames wait, and rounds of these go to the GPU
// for COMMANDS seconds, one in turn, the next backwards. MANY is about the passes a frame has. Between two of them a pass writes the
// time; its own cost is taken off (the first line).
const MANY = 50, MB = 1048576;
async function commands() {
  const d = device; if (!d?.features.has('timestamp-query')) return ['commands: no GPU timer'];
  const big = Math.min(128 * MB, d.limits.maxStorageBufferBindingSize, d.limits.maxBufferSize), made = [], U = GPUBufferUsage;
  const buffer = (size, usage) => { const b = d.createBuffer({ size, usage }); made.push(b); return b; };
  const queries = count => { const q = d.createQuerySet({ type: 'timestamp', count }); made.push(q); return q; };
  held = []; d.pushErrorScope('out-of-memory'); d.pushErrorScope('validation');
  try {
    await d.queue.onSubmittedWorkDone();
    const module = d.createShaderModule({ code: `@group(0) @binding(0) var<storage, read_write> o: array<vec4u>;
      @group(1) @binding(0) var<storage, read> a: array<vec4u>;
      @compute @workgroup_size(1) fn none() {}
      @compute @workgroup_size(1) fn word() { o[0].x += 1u; }
      // (the buffer holds zeros: it never writes, which the compiler can't know)
      @compute @workgroup_size(64) fn sum(@builtin(workgroup_id) w: vec3u, @builtin(local_invocation_index) l: u32) {
        var s = vec4u(0u); let t = 64u * w.x + l; for (var i = 0u; i < 256u; i++) { s |= a[256u * t + i]; }
        if (any(s != vec4u(0u))) { o[1] = s; }
      }` });
    const [Lo, La] = ['storage', 'read-only-storage'].map(type => d.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type } }] }));
    const pipe = (entryPoint, bindGroupLayouts) => d.createComputePipelineAsync({ layout: d.createPipelineLayout({ bindGroupLayouts }), compute: { module, entryPoint } });
    const [none, word, sum] = await Promise.all([pipe('none', []), pipe('word', [Lo]), pipe('sum', [Lo, La])]);
    const group = (layout, buffer) => d.createBindGroup({ layout, entries: [{ binding: 0, resource: { buffer } }] });
    const go = group(Lo, buffer(256, U.STORAGE)), ga = group(La, buffer(big, U.STORAGE));
    const zero = buffer(16, U.COPY_SRC), args = buffer(16, U.COPY_DST | U.INDIRECT), own = queries(2 * MANY);
    const times = f => { for (let i = 0; i < MANY; i++) f(i); };
    const empty = p => { p.setPipeline(none); p.dispatchWorkgroups(1); }, after = p => { p.setPipeline(word); p.setBindGroup(0, go); p.dispatchWorkgroups(1); };
    const copy = e => e.copyBufferToBuffer(zero, 0, args, 0, 12);
    const pass = (e, f, desc) => { const p = e.beginComputePass(desc); f(p); p.end(); };
    const reads = size => e => pass(e, p => { p.setPipeline(sum); p.setBindGroup(0, go); p.setBindGroup(1, ga); p.dispatchWorkgroups(Math.floor(size / (64 * 256 * 16))); });
    const RUNS = [['', () => {}],
      ['in one pass', e => pass(e, p => times(() => empty(p)))], [`in ${MANY} passes`, e => times(() => pass(e, empty))],
      [' and each timed', e => times(i => pass(e, empty, { timestampWrites: { querySet: own, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 } }))],
      // (each writes the word that the one before it wrote)
      ['one, with barriers', e => pass(e, p => times(() => after(p)))], [`${MANY}, with barriers`, e => times(() => pass(e, after))],
      // (as the frame's lists of work: a copy before each pass, and of a number that says the pass has nothing to do)
      [`${MANY}, a copy before`, e => times(() => { copy(e); pass(e, empty); })],
      [' as its count, 0', e => times(() => { copy(e); pass(e, p => { p.setPipeline(none); p.dispatchWorkgroupsIndirect(args, 0); }); })],
      ['read 16 MB', reads(16 * MB), 16 * MB], [`read ${big / MB | 0} MB`, reads(big), big]];
    const n = RUNS.length + 1, qs = queries(n), out = buffer(8 * n, U.QUERY_RESOLVE | U.COPY_SRC), back = buffer(8 * n, U.COPY_DST | U.MAP_READ), T = RUNS.map(() => []);
    const t0 = performance.now();
    for (let k = 0; k < 4 || performance.now() - t0 < COMMANDS * 1000; k++) {
      const order = RUNS.map((_, i) => k % 2 ? RUNS.length - 1 - i : i), e = d.createCommandEncoder();
      const stamp = i => pass(e, after, { timestampWrites: { querySet: qs, endOfPassWriteIndex: i } });
      stamp(0); order.forEach((r, i) => { RUNS[r][1](e); stamp(i + 1); });
      e.resolveQuerySet(qs, 0, n, out, 0); e.copyBufferToBuffer(out, 0, back, 0, 8 * n); d.queue.submit([e.finish()]);
      await back.mapAsync(GPUMapMode.READ); const t = new BigUint64Array(back.getMappedRange().slice(0)); back.unmap();
      if (k > 1) order.forEach((r, i) => T[r].push(Number(t[i + 1] - t[i]) / 1e6));   // (the first two rounds set the buffers up)
    }
    const [own0, ...ms] = T.map(fast);
    return [`GPU ms, ${MANY} dispatches`.padEnd(20) + '  all  us each', ...ms.map((x, i) => {
      const [name, , size] = RUNS[i + 1], y = Math.max(x - own0, 0);
      return ` ${name}`.padEnd(20) + y.toFixed(2).padStart(6) + (size ? `   ${(size / 1e6 / y).toFixed(0)} GB/s` : (1000 * y / MANY).toFixed(0).padStart(7));
    })];
  } finally {
    for (const b of made) b.destroy();
    const wait = held; held = null; wait.forEach(f => window.requestAnimationFrame(f));
    const bad = await d.popErrorScope() ?? await d.popErrorScope(); if (bad) throw new Error(bad.message);
  }
}
async function costs() {
  const start = JSON.parse(window.rc.state()).controls, { low, high } = window.rc.quality();
  const set = o => { for (const [k, v] of Object.entries(o)) window.rc.set(k, v === true ? 1 : v === false ? 0 : v); };
  const col = (x, w = 7) => x.toFixed(1).padStart(w), pct = (x, w) => ((x > 0 ? '+' : '') + x.toFixed(0) + '%').padStart(w);
  const build = await fetch('./pkg/build-id.txt').then(r => r.ok ? r.text() : '?', () => '?');
  // the pairs' mean saving in percent, and how far apart the two are
  const saves = t => { const [a, b] = [[0, 1], [3, 2]].map(([i, j]) => 100 * (1 - t[j] / t[i])); return pct((a + b) / 2, 7) + Math.abs(a - b).toFixed(0).padStart(8); };
  set(low); await sleep(200);
  const st = JSON.parse(window.rc.state()), base = st.controls;
  const rows = [`${st.scene}, ${st.res.join('x')}, screen ${innerWidth}x${innerHeight} at ${devicePixelRatio.toFixed(2)}, build ${build.trim()}`, navigator.userAgent.replace(/^Mozilla\/5.0 /, '')];
  const info = rows.length;
  let left = FIRST + 4 * PRESET + 2 * PLAIN + LAST + TRIES.length * 4 * BLOCK + COMMANDS;
  const tell = what => say(`${what}. Please don't touch the screen (${left} s left)\n\n${rows.join('\n')}`, rows.length > info && rows.join('\n'));
  tell('settling at Low'); await sleep(FIRST * 1000); left -= FIRST;
  // High, Low, Low, High: their frames, and their passes at the end of each block
  const T = [], P = { high: [], low: [] };
  for (const q of ['high', 'low', 'low', 'high']) {
    tell(`the ${q === 'low' ? 'Low' : 'High'} preset`); set(q === 'low' ? low : high);
    await sleep(DROP * 1000); T.push(await frameMs(PRESET - DROP)); P[q].push(passes()); left -= PRESET;
  }
  set(low);
  const two = (i, j, k) => (T[i][k] + T[j][k]) / 2, of = (q, k) => mean(P[q].map(p => p[k] ?? 0));
  rows.push('ms per frame'.padEnd(20) + '   High    Low  saves  pairs differ', 'GPU'.padEnd(20) + col(two(0, 3, 'gpu')) + col(two(1, 2, 'gpu')) + saves(T.map(t => t.gpu)),
    'shown'.padEnd(20) + col(two(0, 3, 'shown')) + col(two(1, 2, 'shown')) + saves(T.map(t => t.shown)));
  // (passes may overlap: their times don't add up to the frame's)
  for (const k of Object.keys({ ...P.low[0], ...P.high[0] }).sort((a, b) => of('low', b) - of('low', a)).slice(0, 14)) rows.push(` ${k}`.padEnd(20) + col(of('high', k)) + col(of('low', k)));
  tell('Low'); const before = await frameMs(PLAIN); left -= PLAIN;
  rows.push('GPU ms, one change'.padEnd(20) + '    Low  so set  saves  pairs differ');
  for (const [n, [name, to, turn]] of TRIES.entries()) {
    tell(`Low, ${n + 1} of ${TRIES.length}: ${name.trim()}`);
    const back = Object.fromEntries(Object.keys(to).map(k => [k, base[k]])), t = [];
    for (let i = 0; i < 4; i++) {
      const on = i === 1 || i === 2; set(on ? to : back); turn?.(on);
      await sleep(DROP * 1000); t.push((await frameMs(BLOCK - DROP)).gpu);
    }
    set(back); turn?.(false); left -= 4 * BLOCK;
    rows.push(name.padEnd(20) + col((t[0] + t[3]) / 2) + col((t[1] + t[2]) / 2, 8) + saves(t));
  }
  tell('commands that do no work');
  rows.push(...await commands().catch(e => [`commands: ${e.message}`])); left -= COMMANDS;
  tell('Low again'); await sleep(LAST * 1000);
  const after = await frameMs(PLAIN);
  rows.push(`Low, start and end:   GPU ${col(before.gpu, 0)} and ${col(after.gpu, 0)} (${pct(100 * (after.gpu / before.gpu - 1), 0)}), shown ${col(before.shown, 0)} and ${col(after.shown, 0)}`);
  set(Object.fromEntries(Object.keys(low).map(k => [k, start[k]])));
  return rows.join('\n');
}
async function hitches() {
  say(`settling ${SETTLE} s, then recording ${SECONDS} s: please don't touch the screen`);
  await sleep(SETTLE * 1000); frames.length = 0; timers = []; tasks = [];
  await sleep(SECONDS * 1000);
  return report(frames.slice(1), timers, tasks);
}

const box = document.createElement('div');
box.style.cssText = `position:fixed;left:8px;right:8px;bottom:8px;z-index:99;max-height:70vh;overflow:auto;background:#111e;color:#eee;font:${COST ? 10 : 11}px/1.45 ui-monospace,monospace;padding:10px;border-radius:8px;white-space:pre-wrap;user-select:text`;
// (`copy`: what the button copies, if there is one)
const say = (s, copy) => {
  box.textContent = s; if (!copy) return;
  const b = document.createElement('button'); b.textContent = 'Copy'; b.style.cssText = 'display:block;margin-top:8px;padding:8px 16px;font:14px sans-serif';
  b.onclick = () => navigator.clipboard.writeText(copy).then(() => { b.textContent = 'Copied'; }, () => { b.textContent = 'Copying failed: take a screenshot'; });
  box.append(b);
};
document.body.append(box); say('waiting for the scene...');
// the screen stays on while this runs; the browser lets go of the lock when the page is hidden, and may refuse it (battery saver)
let running = true;
const awake = () => running && document.visibilityState === 'visible' && navigator.wakeLock?.request('screen').then(l => { if (running) lock = l; else l.release(); }, () => {});
let lock; document.addEventListener('visibilitychange', awake); awake();
const sleep = ms => new Promise(r => setTimeout(r, ms));
(async () => {
  while (!window.rc?.lit()) await sleep(300);
  const text = await (COST ? costs : hitches)(); say(text, text); running = false; lock?.release();
})();
