// A scene's texture images decoded in workers, side by side and off the page's thread, by the renderer's own code: each
// worker has an instance of the wasm (rc_texture, src/texture.rs). This file is the page's side and the workers'.

if (typeof window === 'undefined') {
  let wasm;
  onmessage = async ({ data: { js, module, bytes, mips } }) => {
    if (js) { wasm = import(js).then(async g => { await g.default({ module_or_path: module }); return g; }); wasm.catch(() => {}); return; }
    try {
      const t = (await wasm).rc_texture(bytes, mips) ?? null;
      postMessage(t, t ? t.slice(3).map(l => l.buffer) : []);
    } catch { postMessage(null); }
  };
}

// A scene's first frame waits for the images, so the pipelines leave them these cores (early.js `take`).
const MOST = 3;
let source = null;           // {js, module}: the wasm's bindings (their URL) and its compiled module
let workers = [], waiting = [];   // [worker, the job it has: {bytes, mips, done}]; the jobs without a worker
let cores = () => {};   // told how many cores the workers use (early.js `take`)
export function textureWasm(js, module, take) { source = { js, module }; cores = take; }

/// End the decoding of a scene that another has taken the place of.
export function dropTextures() {
  for (const [w, j] of workers) { w.terminate(); j?.done(null); }
  for (const j of waiting) j.done(null);
  workers = []; waiting = [];
  cores(0);
}
function next(entry) {
  entry[1] = waiting.shift();
  if (entry[1]) { const { bytes, mips } = entry[1]; entry[0].postMessage({ bytes, mips }, [bytes.buffer]); return; }
  retire(entry);   // no more to do
}
/// The worker goes, and its memory with it.
function retire(entry) {
  entry[0].terminate();
  workers = workers.filter(e => e !== entry);
  cores(workers.length);
}
/// The image `bytes` decoded, as rc_texture gives it; null if it can't be here.
if (typeof window !== 'undefined') window.rcTexture = (bytes, mips) => new Promise(done => {
  if (!source) { done(null); return; }
  waiting.push({ bytes, mips, done });
  if (workers.length >= MOST) return;
  let w;
  try { w = new Worker(new URL('./textures.js', import.meta.url), { type: 'module' }); } catch { waiting.pop(); done(null); return; }
  const entry = [w];
  workers.push(entry);
  cores(workers.length);
  w.onmessage = ({ data }) => { entry[1].done(data); next(entry); };
  // its script didn't load (an image that fails answers null): it goes, and with the last one the images that wait
  w.onerror = () => {
    entry[1]?.done(null);
    retire(entry);
    if (!workers.length) for (const j of waiting.splice(0)) j.done(null);
  };
  w.postMessage(source);
  next(entry);
});
