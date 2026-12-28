// For devices without developer tools: `ui=hitch` records the frames of the running scene for 15 seconds and shows what the
// late ones have in common; `ui=cost` changes one setting at a time and shows what a frame takes with each. app.js imports
// it before the renderer starts, so that its frames go through here.
const SECONDS = 15, SETTLE = 8;
const COST = new URLSearchParams(location.search).get('ui').split(',').includes('cost');   // (read now: app.js rewrites `ui`)
const med = a => a.length ? [...a].sort((x, y) => x - y)[a.length >> 1] : 0;
const frames = [];     // {t: the display's time, ms: the page's work, kb: written to the GPU, sub: submits, gpu: ms until the GPU was done}
let cur = null, timers = [], tasks = [];

const raf = window.requestAnimationFrame.bind(window);
window.requestAnimationFrame = f => raf(t => {
  if (!cur || cur.t !== t) { cur = { t, ms: 0, kb: 0, sub: 0, gpu: 0 }; frames.push(cur); if (frames.length > 20000) frames.splice(0, 10000); }
  const a = performance.now(); f(t); cur.ms += performance.now() - a;
});
const every = window.setInterval.bind(window);
window.setInterval = (f, ms, ...a) => every(() => { const t = performance.now(); f(...a); timers.push([t, performance.now() - t]); }, ms);
if (window.GPUQueue) {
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

// `ui=cost`: what is tried, one line of the table each: settings changed from the ones the page started with, none that needs
// other pipelines (app.js SAME), as no frame is drawn while those compile, and `how`: `aside` draws to a texture instead of the
// canvas, which keeps its last picture; `area` shows the same canvas at half its width and height; `res` halves the canvas's own
// size; `ahead` is pipelines.js's rcAhead.
const OFF = { freezeCascades: 1, freeze: 1, direct: 0, near: 0, flare: 0, taa: 0 }, PLAIN = ['as it is', {}];
const TRIES = [PLAIN, ['drawn but not shown', {}, { aside: 1 }], ['shown at 1/4 size', {}, { area: 1 }], ['no direct light', { direct: 0 }],
  // its parts (viewer.rs SKIP); what `no direct light` saves beyond them is the updates of the probes' shadow factors
  [' no direct passes', { skip: 'passes' }], [' none at probe hits', { skip: 'probehits' }], [' none at pixel hits', { skip: 'pixelhits' }], PLAIN,
  ['nothing updates', { freeze: 1, freezeCascades: 1 }], ['cascades frozen', { freezeCascades: 1 }], ['nothing moves', { freeze: 1 }],
  [' none of those 3', { skip: 'passes.probehits.pixelhits' }], [' no edge refining', { skip: 'edges' }], PLAIN,
  ['no near trace', { near: 0 }], ['1/4 of the pixels', {}, { res: 1 }], ['1/2 the probe work', { giQuality: 'low' }], ['low shadow quality', { shadowQuality: 'low' }],
  ['3 frames at once', {}, { ahead: 3 }], ['six things off', OFF], PLAIN];
const FIRST = 6, WAIT = 2, EACH = 4;   // seconds: for the scene to settle, until a change has taken effect, and measured
let aside = false;
if (COST && window.GPUCanvasContext) {
  const C = GPUCanvasContext.prototype, { configure, getCurrentTexture } = C, conf = new WeakMap(), own = new WeakMap();
  C.configure = function (c) { conf.set(this, c); return configure.call(this, c); };
  C.getCurrentTexture = function () {
    const c = conf.get(this); if (!aside || !c) return getCurrentTexture.call(this);
    const { width, height } = this.canvas; let t = own.get(this);
    if (t?.width !== width || t.height !== height) {
      t?.destroy(); own.set(this, t = c.device.createTexture({ size: [width, height], format: c.format, usage: c.usage ?? GPUTextureUsage.RENDER_ATTACHMENT, viewFormats: c.viewFormats ?? [] }));
    }
    return t;
  };
}
// means of the GPU's times over the frames whose next one was timed too (perf.rs MARKS): from one start to the next, which is the
// time between the frame's own marks plus the gap to the next frame's; and how much later than the end mark its last pass ended
function gpuTimes(m) {
  const F = []; for (let i = 0; i < m.length; i += 4) F.push(m.slice(i, i + 4));
  F.sort((a, b) => a[0] - b[0]);
  const P = F.slice(1).map((g, i) => [F[i], g]).filter(([f, g]) => g[0] === f[0] + 1);
  const mean = f => P.length ? P.reduce((s, p) => s + f(...p), 0) / P.length : NaN;
  return [mean((f, g) => g[1] - f[1]), mean(f => f[2] - f[1]), mean((f, g) => g[1] - f[2]), mean(f => f[3] - f[2])];
}
// (columns: from one frame to the next on the display's clock, and on the GPU's; its parts, a frame's own and the gap; the last
// pass's end after the end mark; the page's part; KB written to the GPU)
async function costs() {
  const wrap = document.getElementById('wrap'), first = JSON.parse(window.rc.state()), start = first.controls;
  const rows = [`${first.scene}, ${first.res.join('x')}, screen ${innerWidth}x${innerHeight} at ${devicePixelRatio.toFixed(2)}`, navigator.userAgent.replace(/^Mozilla\/5.0 /, ''),
    'ms per frame'.padEnd(19) + ' shown start   GPU   gap  late  page  KB'];
  const total = FIRST + TRIES.length * (WAIT + EACH), col = (x, w = 6, d = 1) => x.toFixed(d).padStart(w);
  for (const [n, [name, set, how = {}]] of TRIES.entries()) {
    const keys = Object.keys(set);
    for (const k of keys) window.rc.set(k, set[k]);
    if (how.res) wrap.style.cssText = 'width:50%;height:50%';
    if (how.area) wrap.style.cssText = 'transform:scale(.5);transform-origin:0 0';
    aside = !!how.aside; window.rcAhead = how.ahead;
    say(`${n + 1} of ${TRIES.length}: ${name.trim()}${aside ? ' (the picture stands still)' : ''}. Please don't touch the screen (${total - (n && FIRST) - n * (WAIT + EACH)} s left)\n\n${rows.join('\n')}`, n && rows.join('\n'));
    await sleep((n ? WAIT : FIRST + WAIT) * 1000); frames.length = 0; window.rc.marks();
    await sleep(EACH * 1000);
    while (frames.length < 5) await sleep(250);
    const F = frames.slice(), [step, gpu, gap, late] = gpuTimes(Array.from(window.rc.marks()));
    rows.push(name.padEnd(19) + col((F.at(-1).t - F[0].t) / (F.length - 1)) + col(step) + col(gpu) + col(gap) + col(late) + col(med(F.map(f => f.ms))) + col(med(F.map(f => f.kb)), 4, 0));
    for (const k of keys) window.rc.set(k, start[k] === true ? 1 : start[k] === false ? 0 : start[k]);
    wrap.style.cssText = ''; aside = false; window.rcAhead = undefined;
  }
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
const sleep = ms => new Promise(r => setTimeout(r, ms));
(async () => {
  while (!window.rc?.lit()) await sleep(300);
  const text = await (COST ? costs : hitches)(); say(text, text);
})();
