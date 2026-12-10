// Linker: for each probe in level i, pick up to 8 parent probes in level i+1. See INTERFACES.md.

export const PW = 256; // probes per texture row, shared with the solver

function visible(sdf, a, b) {
  const dx = b[0] - a[0], dy = b[1] - a[1], dz = b[2] - a[2], L = Math.hypot(dx, dy, dz);
  if (L < 1e-3) return true;
  const ux = dx / L, uy = dy / L, uz = dz / L;
  let t = 0;
  for (let i = 0; i < 256; i++) {
    const d = sdf(a[0] + ux * t, a[1] + uy * t, a[2] + uz * t);
    if (d < 0.003) return false;
    t += d;
    if (t >= L - 0.01) return true;
  }
  return true;
}

// Returns links[i] for i in [0, levels-2]: { rows, plain: Float32Array, vis: Float32Array }.
// Layout per probe k: 4 RGBA texels at x=(k%PW)*4 .. +3, y=floor(k/PW):
//   texel 0,1 = 8 parent indices (-1 = none), texel 2,3 = 8 weights (sum to 1, or all 0).
// `plain` uses trilinear weights; `vis` zeroes parents that the probe can't see (falls back to plain if all hidden).
export function linkParents(levels, sdf, bounds) {
  const links = [];
  for (let i = 0; i < levels.length - 1; i++) {
    const c = levels[i], p = levels[i + 1];
    const rows = Math.ceil(c.N / PW);
    const plain = new Float32Array(PW * 4 * rows * 4), vis = new Float32Array(PW * 4 * rows * 4);
    for (let k = 0; k < c.N; k++) {
      const q = c.pos[k];
      const gx = (q[0] - bounds.min[0]) / p.s - .5, gy = (q[1] - bounds.min[1]) / p.s - .5, gz = (q[2] - bounds.min[2]) / p.s - .5;
      const bx = Math.floor(gx), by = Math.floor(gy), bz = Math.floor(gz), fx = gx - bx, fy = gy - by, fz = gz - bz;
      const idx = [], w = [], wv = [];
      for (let j = 0; j < 8; j++) {
        const ox = j & 1, oy = (j >> 1) & 1, oz = j >> 2;
        const cx = bx + ox, cy = by + oy, cz = bz + oz;
        let pi = -1;
        if (cx >= 0 && cy >= 0 && cz >= 0 && cx < p.dims[0] && cy < p.dims[1] && cz < p.dims[2]) pi = p.index[cx + p.dims[0] * (cy + p.dims[1] * cz)];
        const tw = (ox ? fx : 1 - fx) * (oy ? fy : 1 - fy) * (oz ? fz : 1 - fz);
        idx.push(pi);
        w.push(pi >= 0 ? tw : 0);
        wv.push(pi >= 0 && visible(sdf, q, p.pos[pi]) ? tw : 0);
      }
      const sw = w.reduce((a, b) => a + b, 0), sv = wv.reduce((a, b) => a + b, 0);
      const wF = sw > 0 ? w.map(x => x / sw) : w;
      const wvF = sv > 0 ? wv.map(x => x / sv) : wF;
      const base = ((k / PW | 0) * PW * 4 + (k % PW) * 4) * 4;
      for (let j = 0; j < 8; j++) {
        plain[base + j] = idx[j]; vis[base + j] = idx[j];
        plain[base + 8 + j] = wF[j]; vis[base + 8 + j] = wvF[j];
      }
    }
    links.push({ rows, plain, vis });
  }
  return links;
}
