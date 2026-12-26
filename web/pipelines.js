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
import { compile, drop, key, remember, spec } from './early.js';

let pending = 0, done = 0, total = 0, held = [], startReady = false, leaving = false, scene = 0;
let onProgress = () => {}, onError = () => {};
export function pipelineProgress(progress, error) { onProgress = progress; onError = error; }

const raf = window.requestAnimationFrame.bind(window);
const caf = window.cancelAnimationFrame.bind(window);
let heldId = -1;   // ids of held callbacks are negative
window.requestAnimationFrame = f => { if (!pending || leaving || (window.rcStarting && startReady)) return raf(f); held.push([--heldId, f]); return heldId; };
window.cancelAnimationFrame = id => { if (id < 0) held = held.filter(h => h[0] !== id); else caf(id); };
function release() { const h = held; held = []; for (const [, f] of h) raf(f); }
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
