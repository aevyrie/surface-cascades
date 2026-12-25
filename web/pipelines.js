// Compute pipelines compiled in the background. The renderer creates them with createComputePipeline (all wgpu has on
// the web), which browsers compile one after another in the GPU process, stopping every page's GPU work meanwhile: on
// Direct3D that takes minutes. Here the call returns a stand-in at once and the browser compiles them side by side
// (createComputePipelineAsync). Until all have compiled, animation frames are held and `rcCompiling` is set, which
// keeps the frame that created them from preparing or encoding any of the renderer's work (render.rs); a pass that
// still uses a stand-in skips its dispatches.
let pending = 0, done = 0, total = 0, held = [], tick = 0;
let onProgress = () => {}, onError = () => {}, failed = false;
export function pipelineProgress(progress, error) { onProgress = progress; onError = error; }

const raf = window.requestAnimationFrame.bind(window);
const caf = window.cancelAnimationFrame.bind(window);
let heldId = -1;   // ids of held callbacks are negative
window.requestAnimationFrame = f => { if (!pending) return raf(f); held.push([--heldId, f]); return heldId; };
window.cancelAnimationFrame = id => { if (id < 0) held = held.filter(h => h[0] !== id); else caf(id); };
function release() { const h = held; held = []; for (const [, f] of h) raf(f); }

if (window.GPUDevice) {
  const real = new WeakMap();   // stand-in -> pipeline
  const skip = new WeakSet();   // compute passes whose current pipeline hasn't compiled
  GPUDevice.prototype.createComputePipeline = function (desc) {
    const p = { label: desc.label };
    if (!pending) { done = 0; total = 0; }
    if (!pending) tick = setInterval(() => { if (!failed) onProgress(done, total); }, 250);   // (web.rs clears the line too)
    pending++; total++; window.rcCompiling = true; onProgress(done, total);
    this.createComputePipelineAsync(desc).then(c => {
      real.set(p, c); done++; pending--; onProgress(done, total);
      if (!pending) { window.rcCompiling = false; clearInterval(tick); release(); }
    }, e => { failed = true; onError(`shader '${desc.label}': ${e.message}`); });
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
