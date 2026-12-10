// Snapper: places probes on surfaces for each cascade level. See INTERFACES.md.

function grad(sdf, x, y, z) {
  const e = 1e-3;
  const gx = sdf(x + e, y, z) - sdf(x - e, y, z);
  const gy = sdf(x, y + e, z) - sdf(x, y - e, z);
  const gz = sdf(x, y, z + e) - sdf(x, y, z - e);
  const l = Math.hypot(gx, gy, gz) || 1;
  return [gx / l, gy / l, gz / l];
}

export function placeProbes(sdf, bounds, { s0 = 0.0625, levels = 5, offset = 0.02 } = {}) {
  const out = [];
  for (let i = 0; i < levels; i++) {
    const s = s0 * Math.pow(2, i);
    const dims = bounds.size.map(g => Math.round(g / s));
    const index = new Int32Array(dims[0] * dims[1] * dims[2]).fill(-1);
    const pos = [], nrm = [];
    const halfDiag = s * 0.87;
    for (let z = 0; z < dims[2]; z++) for (let y = 0; y < dims[1]; y++) for (let x = 0; x < dims[0]; x++) {
      let px = bounds.min[0] + (x + .5) * s, py = bounds.min[1] + (y + .5) * s, pz = bounds.min[2] + (z + .5) * s;
      if (Math.abs(sdf(px, py, pz)) >= halfDiag) continue;
      for (let it = 0; it < 4; it++) {
        const d = sdf(px, py, pz), g = grad(sdf, px, py, pz);
        px -= d * g[0]; py -= d * g[1]; pz -= d * g[2];
      }
      const n = grad(sdf, px, py, pz);
      px += n[0] * offset; py += n[1] * offset; pz += n[2] * offset;
      index[x + dims[0] * (y + dims[1] * z)] = pos.length;
      pos.push([px, py, pz]);
      nrm.push(n);
    }
    out.push({ s, dims, index, pos, nrm, N: pos.length });
  }
  return out;
}
