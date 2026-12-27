// `ui=hitch`: records the frames of the running scene for 15 seconds and shows what the late ones have in common, for
// devices without developer tools. app.js imports it before the renderer starts, so that its frames go through here.
const SECONDS = 15, SETTLE = 8;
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

const box = document.createElement('div');
box.style.cssText = 'position:fixed;left:8px;right:8px;bottom:8px;z-index:99;max-height:70vh;overflow:auto;background:#111e;color:#eee;font:11px/1.45 ui-monospace,monospace;padding:10px;border-radius:8px;white-space:pre-wrap;user-select:text';
const say = s => { box.textContent = s; };
document.body.append(box); say('waiting for the scene...');
const sleep = ms => new Promise(r => setTimeout(r, ms));
(async () => {
  while (!window.rc?.lit()) await sleep(300);
  say(`settling ${SETTLE} s, then recording ${SECONDS} s: please don't touch the screen`);
  await sleep(SETTLE * 1000); frames.length = 0; timers = []; tasks = [];
  await sleep(SECONDS * 1000);
  const text = report(frames.slice(1), timers, tasks); say(text);
  const b = document.createElement('button'); b.textContent = 'Copy'; b.style.cssText = 'display:block;margin-top:8px;padding:8px 16px;font:14px sans-serif';
  b.onclick = () => navigator.clipboard.writeText(text).then(() => { b.textContent = 'Copied'; }, () => { b.textContent = 'Copying failed: take a screenshot'; });
  box.append(b);
})();
