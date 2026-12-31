// For devices without developer tools: `ui=hitch` records the frames of the running scene for 15 seconds and shows what the
// late ones have in common; `ui=cost` shows what a frame takes at Low and at High, and at Low with one thing changed at a time.
// app.js imports it before the renderer starts, so that its frames go through here.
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

// `ui=cost`: what a frame takes at the Low and the High preset, pass by pass, then with one thing changed at a time from Low
// (TRIES, a line of the table each): settings, none that needs other pipelines (app.js SAME), as no frame is drawn while those
// compile; or, with `res`, the canvas at half its width and height.
const TRIES = [['no direct light', { direct: 0 }],
  // its parts (viewer.rs SKIP); what `no direct light` saves beyond them is the updates of the probes' shadow factors
  [' no direct passes', { skip: 'passes' }], [' none at probe hits', { skip: 'probehits' }], [' none at pixel hits', { skip: 'pixelhits' }],
  [' none of those 3', { skip: 'passes.probehits.pixelhits' }],
  ['nothing moves', { freeze: 1 }], ['no motion blur', { motionBlur: 0 }], ['2 near rays', { nearRays: 2 }],
  ['1/4 of the pixels', {}, true], ['six things off', { freezeCascades: 1, freeze: 1, direct: 0, near: 0, flare: 0, taa: 0 }]];
// seconds: for the scene to settle; Low at the start and the end, and what goes before the end one; each of the four blocks of
// Low and High, and of a line (without the change, with it twice, and without it again, so a phone that slows down counts in
// both alike); and how much of a block passes before its frames count
const FIRST = 6, PLAIN = 4, LAST = 2, PRESET = 4, BLOCK = 2, DROP = .5;
const mean = a => a.reduce((s, x) => s + x, 0) / a.length;
// what `sec` seconds of frames take: on the GPU's clock from a frame's first mark to its last (perf.rs MARKS; without the
// slowest tenth, as single long frames would decide so short a mean), and shown
async function frameMs(sec) {
  window.rc.marks(); frames.length = 0;
  await sleep(sec * 1000);
  const g = []; let m; do { m = window.rc.marks(); for (let i = 0; i < m.length; i += 4) g.push(m[i + 2] - m[i + 1]); } while (g.length < 3 && !await sleep(250));
  g.sort((a, b) => a - b);
  return { gpu: mean(g.slice(0, Math.ceil(.9 * g.length))), shown: (frames.at(-1).t - frames[0].t) / (frames.length - 1) };
}
// the passes' times by label (perf.rs: running means, over the last second or two)
const passes = () => { const o = {}; for (const [k, v] of JSON.parse(window.rc.state()).passes) o[k] = (o[k] ?? 0) + v; return o; };
async function costs() {
  const wrap = document.getElementById('wrap'), start = JSON.parse(window.rc.state()).controls, { low, high } = window.rc.quality();
  const set = o => { for (const [k, v] of Object.entries(o)) window.rc.set(k, v === true ? 1 : v === false ? 0 : v); };
  const col = (x, w = 7) => x.toFixed(1).padStart(w), pct = (x, w) => ((x > 0 ? '+' : '') + x.toFixed(0) + '%').padStart(w);
  const build = await fetch('./pkg/build-id.txt').then(r => r.ok ? r.text() : '?', () => '?');
  // the pairs' mean saving in percent, and how far apart the two are
  const saves = t => { const [a, b] = [[0, 1], [3, 2]].map(([i, j]) => 100 * (1 - t[j] / t[i])); return pct((a + b) / 2, 7) + Math.abs(a - b).toFixed(0).padStart(8); };
  set(low); await sleep(200);
  const st = JSON.parse(window.rc.state()), base = st.controls;
  const rows = [`${st.scene}, ${st.res.join('x')}, screen ${innerWidth}x${innerHeight} at ${devicePixelRatio.toFixed(2)}, build ${build.trim()}`, navigator.userAgent.replace(/^Mozilla\/5.0 /, '')];
  const info = rows.length;
  let left = FIRST + 4 * PRESET + 2 * PLAIN + LAST + TRIES.length * 4 * BLOCK;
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
  for (const [n, [name, to, res]] of TRIES.entries()) {
    tell(`Low, ${n + 1} of ${TRIES.length}: ${name.trim()}`);
    const back = Object.fromEntries(Object.keys(to).map(k => [k, base[k]])), t = [];
    for (let i = 0; i < 4; i++) {
      const on = i === 1 || i === 2; set(on ? to : back); if (res) wrap.style.cssText = on ? 'width:50%;height:50%' : '';
      await sleep(DROP * 1000); t.push((await frameMs(BLOCK - DROP)).gpu);
    }
    set(back); wrap.style.cssText = ''; left -= 4 * BLOCK;
    rows.push(name.padEnd(20) + col((t[0] + t[3]) / 2) + col((t[1] + t[2]) / 2, 8) + saves(t));
  }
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
