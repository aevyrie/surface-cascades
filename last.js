// What the page was at when a browser or a whole phone went down with it. On touch devices it writes once a second, to
// localStorage, what the message of a lost GPU says, which GPU work is under way and which took longest; `ui=last` shows the last visit's
// line if that visit didn't end by leaving the page. (The browser may keep the last few seconds to itself.)
// app.js imports it before the renderer starts, so that its GPU work goes through here.
const KEY = 'rc.last', touch = matchMedia('(pointer:coarse)').matches;
const read = () => { try { return JSON.parse(localStorage.getItem(KEY)); } catch { return null; } };
const write = v => { try { localStorage.setItem(KEY, JSON.stringify(v)); } catch {} };
const before = read();

const open = [];   // submissions the GPU hasn't finished: {names: their passes, t: when they went}
let last = 0;      // when the GPU finished one last
let longest = { ms: 0, names: '' };
if (touch && window.GPUQueue) {
  const passes = new WeakMap(), E = GPUCommandEncoder.prototype, { finish } = E, { submit } = GPUQueue.prototype;
  for (const m of ['beginComputePass', 'beginRenderPass']) {
    const begin = E[m];
    E[m] = function (d) { const l = passes.get(this) ?? []; l.push(d?.label || 'pass'); passes.set(this, l); return begin.call(this, d); };
  }
  E.finish = function (d) { const c = finish.call(this, d); passes.set(c, passes.get(this) ?? []); return c; };
  GPUQueue.prototype.submit = function (b) {
    const all = [...b], l = all.flatMap(c => passes.get(c) ?? []), r = submit.call(this, all);
    if (!l.length) return r;
    const s = { names: l.length > 3 ? `${l[0]} .. ${l.at(-1)} (${l.length} passes)` : l.join(', '), t: performance.now() };
    open.push(s);
    const done = () => {
      // (it began once the one before it was done)
      const now = performance.now(), ms = now - Math.max(s.t, last); last = now;
      open.splice(open.indexOf(s), 1);
      if (ms > longest.ms) longest = { ms, names: s.names };
    };
    this.onSubmittedWorkDone().then(done, done);
    return r;
  };
}

/// The GPU work under way, and the longest so far.
export const gpuWork = () => [open.length && `GPU at ${open[0].names} for ${((performance.now() - Math.max(open[0].t, last)) / 1e3).toFixed(1)} s, ${open.length - 1} waiting`,
  longest.ms && `longest ${longest.ms.toFixed(0)} ms: ${longest.names}`].filter(Boolean).join('; ');
/// Write `line()` down once a second, until the page is left.
export function keep(line) {
  if (!touch) return;
  const note = ended => write({ at: new Date().toISOString(), ended, line: line() });
  setInterval(() => { if (!document.hidden) note(false); }, 1000);
  // (a page in the background may be ended by the system at any time)
  document.addEventListener('visibilitychange', () => note(document.hidden));
  addEventListener('pagehide', () => note(true));
  note(false);
}
/// The last visit's line.
export const lastVisit = () => !before ? 'No earlier visit is recorded here.' : before.ended ? `The last visit (${before.at}) ended normally.` : `The last visit stopped at ${before.at}: ${before.line}`;
