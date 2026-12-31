// Workers that compute, off the page's thread and side by side, what the renderer hands them: each has an instance of the
// wasm with its own copy of what the jobs read (RcHelper, src/web.rs). This file is the page's side (`rcCrew`, called by
// src/crew.rs) and the workers'.

if (typeof window === 'undefined') {
  let helper = null;
  onmessage = async ({ data: { js, module, kind, data, ticket, job } }) => {
    if (js) {
      try {
        const g = await import(js);
        await g.default({ module_or_path: module });
        helper = new g.RcHelper(kind, data);
      } catch (e) { console.warn('a worker could not start:', e); }
      postMessage({ ready: !!helper });
      return;
    }
    let out = null;
    try { out = helper.run(job) ?? null; } catch (e) { console.warn('a worker failed:', e); }
    postMessage({ ticket, out }, out ? [out.buffer] : []);
  };
}

// workers of a crew: all cores but two, for the page and the browser's GPU process; on a touch device, whose memory they
// share with the page, half the cores and four at most. A third of the cores while pipelines have yet to start compiling
// (early.js): the first frame waits for those.
const CORES = globalThis.navigator?.hardwareConcurrency || 1;
const MOST = Math.max(1, globalThis.matchMedia?.('(pointer:coarse)').matches ? Math.min(4, CORES >> 1) : Math.min(8, CORES - 2));
const FIRST = Math.max(1, Math.floor(CORES / 3));
let source = null;           // {js, module}: the wasm's bindings (their URL) and its compiled module
export function crewWasm(js, module) { source = { js, module }; }

// per crew: its kind (src/crew.rs `Kind`) and most workers, its workers [{w, ready, has: tickets}], the data they start with (until all have it), the jobs without a
// worker [{ticket, job}], the answers not yet taken (null: none will come)
const crews = new Map();
let last = 0;
let alone = false;           // no crews any more: a worker was lost with what only it had
export function crewOff() { alone = true; }

// Every job goes to a worker at once, the one with the fewest: it has the next when it ends one, however busy the page is.
function give(c) {
  const ready = c.workers.filter(h => h.ready);
  while (ready.length && c.waiting.length) {
    const j = c.waiting.shift(), h = ready.reduce((a, b) => b.has.size < a.has.size ? b : a);
    h.has.add(j.ticket);
    h.w.postMessage(j, [j.job.buffer]);
  }
  if (!c.workers.length) for (const j of c.waiting.splice(0)) c.answers.set(j.ticket, null);
}
function lose(c, h) {
  h.w.terminate();
  c.workers = c.workers.filter(x => x !== h);
  c.data = null;   // no more of them
  for (const t of h.has) c.answers.set(t, null);
  give(c);
}
// One starts after another: each reads its copy of the data while the scene still starts.
function hire(c) {
  if (c.workers.length >= c.most || !c.data) { c.data = null; return; }
  if (c.workers.length >= FIRST && globalThis.rcCompilesWaiting?.()) { setTimeout(hire, 200, c); return; }
  let w;
  try { w = new Worker(new URL('./crew.js', import.meta.url), { type: 'module' }); } catch { c.data = null; return; }
  const h = { w, ready: false, has: new Set() };
  c.workers.push(h);
  w.onmessage = ({ data: { ready, ticket, out } }) => {
    if (ready === true) { h.ready = true; hire(c); give(c); return; }
    if (ready === false || !out) { lose(c, h); return; }
    h.has.delete(ticket);
    c.answers.set(ticket, out);
    give(c);
  };
  w.onerror = () => lose(c, h);
  w.postMessage({ ...source, kind: c.kind, data: c.data });
}
if (typeof window !== 'undefined') window.rcCrew = {
  /// A crew whose jobs read `data`, of `most` workers (0: as many as there is room for); 0 where there can be none.
  start(kind, data, most) {
    if (!source || alone) return 0;
    const c = { kind, most: most || MOST, workers: [], data: data.slice(), waiting: [], answers: new Map() };
    crews.set(++last, c);
    hire(c);
    return last;
  },
  /// How many of its workers can take jobs.
  ready: id => crews.get(id)?.workers.filter(h => h.ready).length ?? 0,
  ask(id, ticket, job) {
    const c = crews.get(id);
    c.waiting.push({ ticket, job: job.slice() });
    give(c);
  },
  /// The answer, once; null: none will come, undefined: not yet.
  take(id, ticket) {
    const c = crews.get(id), a = c.answers.get(ticket);
    c.answers.delete(ticket);
    return a;
  },
  stop(id) {
    const c = crews.get(id);
    if (!c) return;
    c.data = null;
    for (const h of c.workers) h.w.terminate();
    crews.delete(id);
  },
};
