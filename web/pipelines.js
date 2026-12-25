// Compute pipelines compiled in the background. The renderer creates them with createComputePipeline (all wgpu has on
// the web), which browsers compile one after another in the GPU process, stopping every page's GPU work meanwhile: on
// Direct3D that takes minutes. Here the call returns a stand-in at once and the browser compiles them side by side
// (createComputePipelineAsync). Until all have compiled, `rcCompiling` is set, which keeps the renderer from preparing
// or encoding its work (render.rs); a pass that still uses a stand-in skips its dispatches. While a scene starts
// (`rcStarting`, render.rs) frames run as soon as its start view has compiled, and show that; otherwise (a changed
// setting needs new pipelines) animation frames are held and the last picture stays.
let pending = 0, done = 0, total = 0, held = [], startReady = false;
// Browsers compile a few at a time, in the order asked: the start view first, then the slowest first (seconds on
// Direct3D 12), so that none of them is left to compile alone at the end.
const ORDER = ['start view', 'view', 'near trace', 'reflections', 'mover cascade', 'cascade shade', 'near field', 'light vis', 'direct light'];
const rank = d => { const i = ORDER.indexOf(d.label); return i < 0 ? ORDER.length : i; };
let onProgress = () => {}, onError = () => {};
export function pipelineProgress(progress, error) { onProgress = progress; onError = error; }

const raf = window.requestAnimationFrame.bind(window);
const caf = window.cancelAnimationFrame.bind(window);
let heldId = -1;   // ids of held callbacks are negative
window.requestAnimationFrame = f => { if (!pending || (window.rcStarting && startReady)) return raf(f); held.push([--heldId, f]); return heldId; };
window.cancelAnimationFrame = id => { if (id < 0) held = held.filter(h => h[0] !== id); else caf(id); };
function release() { const h = held; held = []; for (const [, f] of h) raf(f); }

if (window.GPUDevice) {
  const real = new WeakMap();   // stand-in -> pipeline
  const skip = new WeakSet();   // compute passes whose current pipeline hasn't compiled
  let asked = [];   // what the running task has created so far: [device, descriptor, stand-in]
  const compile = () => {
    const a = asked.sort((x, y) => rank(x[1]) - rank(y[1])); asked = [];
    for (const [device, desc, p] of a) device.createComputePipelineAsync(desc).then(c => {
      real.set(p, c); done++; pending--; onProgress(done, total);
      if (desc.label === 'start view') { startReady = true; if (window.rcStarting) release(); }
      if (!pending) { window.rcCompiling = false; release(); }
    }, e => onError(`shader '${desc.label}': ${e.message}`));
  };
  GPUDevice.prototype.createComputePipeline = function (desc) {
    const p = { label: desc.label };
    if (!pending) { done = 0; total = 0; }
    if (desc.label === 'start view') startReady = false;
    pending++; total++; window.rcCompiling = true; onProgress(done, total);
    if (!asked.length) queueMicrotask(compile);
    asked.push([this, desc, p]);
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
