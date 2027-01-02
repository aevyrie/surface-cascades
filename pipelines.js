// Compute pipelines compiled in the background. The renderer creates them with createComputePipeline (all wgpu has on
// the web), which browsers compile one after another in the GPU process, stopping every page's GPU work meanwhile: on
// Direct3D that takes minutes. Here the call returns a stand-in at once and the browser compiles them side by side
// (createComputePipelineAsync). Until all have compiled, `rcCompiling` is set, which keeps the renderer from preparing
// or encoding its work (render.rs); a pass that still uses a stand-in skips its dispatches. While a scene starts
// (`rcStarting`, render.rs) frames run as soon as its start view has compiled, and show that; otherwise (a changed
// setting needs new pipelines) animation frames are held and the last picture stays.
// A scene that goes before its pipelines have compiled (another was picked) takes the ones not started with it
// (`rcForget`, which the renderer calls once the scene is gone); until then its frames aren't held, so that it can go.
// Pipelines the page asked for ahead of the renderer (early.js) are taken from there.
// Frames also wait here for the GPU (LAG).
import { compile, drop, key, remember, spec } from './early.js';

let pending = 0, done = 0, total = 0, startReady = false, leaving = false, scene = 0;
let onProgress = () => {}, onError = () => {};
export function pipelineProgress(progress, error) { onProgress = progress; onError = error; }

// The GPU gets at most LAG ms of frames at once, but always two, one it works on and one waiting: the next waits until
// one is done. Browsers take many more, so what is shown lags behind, and once they stop the page until most are done,
// frames come in bursts. Less won't do for a fast GPU: browsers report finished frames some 20 ms apart, several at once.
const LAG = 60;
let ahead = 0, each = 16, last = 0;   // frames not finished; ms from one finished to the next, on average; when the last was
let queue = null, lastId = 0;
const asked = new Map();   // callbacks to come: id -> {f, the browser's id, or 0 while it waits here}
if (window.GPUQueue) {
  const { submit } = GPUQueue.prototype;
  GPUQueue.prototype.submit = function (b) { queue = this; return submit.call(this, b); };
}
const raf0 = window.requestAnimationFrame.bind(window), caf0 = window.cancelAnimationFrame.bind(window);
const hold = () => pending && !leaving && !(window.rcStarting && startReady);
// (the GPU's frames are counted as the callback comes, not as it is asked for: that is in the frame before)
function request(id, a) {
  a.raw = hold() ? 0 : raf0(t => {
    a.raw = 0;
    if (ahead >= Math.max(LAG / each, 2)) return;
    asked.delete(id);
    queue = null;
    try { a.f(t); } finally {
      if (queue) { if (!ahead++) last = performance.now(); queue.onSubmittedWorkDone().then(frameDone, frameDone); }
    }
  });
}
let frames = 0;   // finished
/// The frames finished, those not, and for how long the GPU has been at the first of these.
export const gpuFrames = () => `frames ${frames} done, ${ahead} under way${ahead ? ` for ${((performance.now() - last) / 1e3).toFixed(1)} s` : ''}`;
function frameDone() {
  const now = performance.now();
  each = Math.max(each + .1 * (Math.min(now - last, 200) - each), .5); last = now;   // (several can be reported at once)
  ahead--; frames++; release();
}
window.requestAnimationFrame = f => { const a = { f, raw: 0 }; asked.set(++lastId, a); request(lastId, a); return lastId; };
window.cancelAnimationFrame = id => { const a = asked.get(id); if (a?.raw) caf0(a.raw); asked.delete(id); };
function release() { for (const [id, a] of asked) if (!a.raw) request(id, a); }
/// Another scene was picked.
export function leaveScene() { leaving = pending > 0; release(); }
window.rcForget = () => { drop(true); scene++; pending = 0; leaving = false; window.rcCompiling = false; };

if (window.GPUDevice) {
  remember(GPUDevice.prototype);
  const real = new WeakMap();   // stand-in -> pipeline
  const skip = new WeakSet();   // compute passes whose current pipeline hasn't compiled
  const ask = (device, desc, p, mine) => compile(device, key(spec(desc)), desc.label, () => desc, true).then(c => {
    real.set(p, c);
    if (mine !== scene) return;
    done++; pending--; onProgress(done, total);
    if (desc.label === 'start view') { startReady = true; if (window.rcStarting) release(); }
    if (!pending) { window.rcCompiling = false; release(); }
  }, e => { if (mine === scene) onError(`shader '${desc.label}': ${e.message}`); });
  GPUDevice.prototype.createComputePipeline = function (desc) {
    const p = { label: desc.label };
    if (!pending) { done = 0; total = 0; leaving = false; }
    if (desc.label === 'start view') startReady = false;
    pending++; total++; window.rcCompiling = true; onProgress(done, total);
    ask(this, desc, p, scene);
    return p;
  };
  const pass = GPUComputePassEncoder.prototype, { setPipeline, dispatchWorkgroups, dispatchWorkgroupsIndirect } = pass;
  pass.setPipeline = function (p) {
    const c = p instanceof GPUComputePipeline ? p : real.get(p);
    if (c) { skip.delete(this); setPipeline.call(this, c); } else skip.add(this);
  };
  pass.dispatchWorkgroups = function (...a) { if (!skip.has(this)) dispatchWorkgroups.apply(this, a); };
  pass.dispatchWorkgroupsIndirect = function (...a) { if (!skip.has(this)) dispatchWorkgroupsIndirect.apply(this, a); };
}
