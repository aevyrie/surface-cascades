
const scopes = new Map();
let open = null, next = 1, patched = false;
function patch() {
  if (patched || !globalThis.GPUDevice) return;
  patched = true;
  for (const m of ['createBuffer', 'createTexture', 'createQuerySet']) {
    const make = GPUDevice.prototype[m];
    GPUDevice.prototype[m] = function (...a) {
      const r = make.apply(this, a);
      if (open) {
        open.push(new WeakRef(r));
        // forget the collected ones now and then (resources remade on resize)
        if (open.length % 1024 === 0) { const live = open.filter(w => w.deref()); open.length = 0; open.push(...live); }
      }
      return r;
    };
  }
}
export function gpu_scope_new() { patch(); const id = next++; scopes.set(id, []); return id; }
export function gpu_scope_enter(id) { open = scopes.get(id) ?? null; }
export function gpu_scope_exit() { open = null; }
export function gpu_scope_free(id) { for (const w of scopes.get(id) ?? []) w.deref()?.destroy(); scopes.delete(id); }
