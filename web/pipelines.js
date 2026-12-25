// Compute pipelines compiled in the background. The renderer creates them with createComputePipeline (all wgpu has on
// the web), which browsers compile one after another in the GPU process, stopping every page's GPU work meanwhile: on
// Direct3D that takes minutes. Here the call returns a stand-in at once and the browser compiles them side by side
// (createComputePipelineAsync). Until all have compiled, `rcCompiling` is set, which keeps the renderer from preparing
// or encoding its work (render.rs); a pass that still uses a stand-in skips its dispatches. While a scene starts
// (`rcStarting`, render.rs) frames run as soon as its start view has compiled, and show that; otherwise (a changed
// setting needs new pipelines) animation frames are held and the last picture stays.
// Pipelines the page asked for as it opened (early.js) are taken from there.
import { allCores, compile, remember, warmed } from './early.js';

let pending = 0, done = 0, total = 0, held = [], startReady = false;
let onProgress = () => {}, onError = () => {};
export function pipelineProgress(progress, error) { onProgress = progress; onError = error; }

const raf = window.requestAnimationFrame.bind(window);
const caf = window.cancelAnimationFrame.bind(window);
let heldId = -1;   // ids of held callbacks are negative
window.requestAnimationFrame = f => { if (!pending || (window.rcStarting && startReady)) return raf(f); if (!window.rcStarting) allCores(); held.push([--heldId, f]); return heldId; };
window.cancelAnimationFrame = id => { if (id < 0) held = held.filter(h => h[0] !== id); else caf(id); };
function release() { const h = held; held = []; for (const [, f] of h) raf(f); }

if (window.GPUDevice) {
  remember(GPUDevice.prototype);
  const real = new WeakMap();   // stand-in -> pipeline
  const skip = new WeakSet();   // compute passes whose current pipeline hasn't compiled
  const ask = (device, desc, p) => (warmed(desc) ?? compile(device, desc.label, () => desc)).then(c => {
    real.set(p, c); done++; pending--; onProgress(done, total);
    if (desc.label === 'start view') { startReady = true; if (window.rcStarting) release(); }
    if (!pending) { window.rcCompiling = false; release(); }
  }, e => onError(`shader '${desc.label}': ${e.message}`));
  GPUDevice.prototype.createComputePipeline = function (desc) {
    const p = { label: desc.label };
    if (!pending) { done = 0; total = 0; }
    if (desc.label === 'start view') startReady = false;
    pending++; total++; window.rcCompiling = true; onProgress(done, total);
    ask(this, desc, p);
    return p;
  };
  const pass = GPUComputePassEncoder.prototype, { setPipeline, dispatchWorkgroups, dispatchWorkgroupsIndirect } = pass;
  pass.setPipeline = function (p) {
    const c = p instanceof GPUComputePipeline ? p : real.get(p);
    if (c) { skip.delete(this); setPipeline.call(this, c); } else skip.add(this);
    if (c && p.label === 'start view') allCores();
  };
  pass.dispatchWorkgroups = function (...a) { if (!skip.has(this)) dispatchWorkgroups.apply(this, a); };
  pass.dispatchWorkgroupsIndirect = function (...a) { if (!skip.has(this)) dispatchWorkgroupsIndirect.apply(this, a); };
}
