window.runT = async (refMs = 25000) => {
  const { ctx, ui } = rc; const gl = ctx.gl, v = ctx.viewer;
  const wait = n => new Promise(r => { let k = 0; const f = () => ++k >= n ? r() : requestAnimationFrame(f); requestAnimationFrame(f); });
  if (!v._orig) v._orig = v.render;
  let grab = null;
  v.render = function (s) { const r = v._orig.call(this, s); if (grab) { const W = gl.canvas.width, H = gl.canvas.height, b = new Uint8Array(W * H * 4); gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.readPixels(0, 0, W, H, gl.RGBA, gl.UNSIGNED_BYTE, b); grab({ b, W, H }); grab = null; } return r; };
  const snap = () => new Promise(r => grab = r);
  const sync = () => { const p = new Uint8Array(4); gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, p); };
  const st = rc.state; sync();
  const T = f => { const ts = []; for (let i = 0; i < 15; i++) { const t = performance.now(); f(); sync(); ts.push(performance.now() - t); } ts.sort((a, b) => a - b); return ts[7]; };
  const base = T(() => {}), withM = T(() => ctx.solver.movers.update({ ...st, moverProbes: true, perf: null }));
  ui.view = 'rc'; ui.movers = true; await wait(40); const A = await snap();
  ui.movers = false; await wait(40); const B = await snap();
  ui.view = 'reference'; const t0 = performance.now();
  while (performance.now() - t0 < refMs && v.samples < 1024) await wait(10);
  const C = await snap(); const spp = v.samples;
  ui.view = 'rc'; ui.movers = true;
  const ex = ui.expo, lin = c => -Math.log(Math.max(1e-4, 1 - Math.pow(c / 255, 2.2))) / ex;
  const L = (img, i) => .2126 * lin(img.b[i]) + .7152 * lin(img.b[i + 1]) + .0722 * lin(img.b[i + 2]);
  const W = A.W, H = A.H, bw = W >> 2, bh = H >> 2;
  const box = img => { const o = new Float32Array(bw * bh); for (let y = 0; y < bh * 4; y++) for (let x = 0; x < bw * 4; x++) o[(y >> 2) * bw + (x >> 2)] += L(img, (y * W + x) * 4) / 16; return o; };
  const a = box(A), b = box(B), c = box(C);
  const m = { n: 0, a: 0, b: 0, ar: 0, br: 0, c: 0 }, g = { n: 0, a: 0, b: 0 };
  for (let p = 0; p < a.length; p++) {
    g.n++; g.a += Math.abs(a[p] - c[p]); g.b += Math.abs(b[p] - c[p]);
    if (Math.abs(a[p] - b[p]) > 0.005 + 0.03 * b[p]) { m.n++; m.c += c[p]; m.a += Math.abs(a[p] - c[p]); m.b += Math.abs(b[p] - c[p]); m.ar += Math.abs(a[p] - c[p]) / (c[p] + .02); m.br += Math.abs(b[p] - c[p]) / (c[p] + .02); }
  }
  window.MVimgs = { A, B, C };
  const f = x => +x.toFixed(4), n = Math.max(1, m.n);
  return window.MV = { spp, moverMs: f(withM - base), probes: ctx.solver.movers.info.probes, changedBlocks4x4: m.n, refMean: f(m.c / n),
    changed_absErr_on: f(m.a / n), changed_absErr_off: f(m.b / n), changed_rel_on: f(m.ar / n), changed_rel_off: f(m.br / n),
    global_abs_on: f(g.a / g.n), global_abs_off: f(g.b / g.n) };
};
window.showCrops = (box, sc = 3) => {
  const { A, B, C } = MVimgs, W = A.W, H = A.H; const [x0, y0, x1, y1] = box;
  const cw = x1 - x0 + 1, ch = y1 - y0 + 1;
  let cv = document.getElementById('mvcv'); if (!cv) { cv = document.createElement('canvas'); cv.id = 'mvcv'; cv.style.cssText = 'position:fixed;left:0;top:0;z-index:99;background:#222'; document.body.append(cv); }
  const s = Math.min(sc, (innerWidth - 20) / (3 * cw), (innerHeight - 20) / ch);
  cv.width = Math.round(3 * cw * s) + 20; cv.height = Math.round(ch * s) + 20; const c2 = cv.getContext('2d'); c2.imageSmoothingEnabled = false;
  [A, B, C].forEach((im, k) => {
    const id = new ImageData(cw, ch);
    for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) { const si = ((H - 1 - (y0 + y)) * W + x0 + x) * 4, di = (y * cw + x) * 4; id.data[di] = im.b[si]; id.data[di + 1] = im.b[si + 1]; id.data[di + 2] = im.b[si + 2]; id.data[di + 3] = 255; }
    const tmp = document.createElement('canvas'); tmp.width = cw; tmp.height = ch; tmp.getContext('2d').putImageData(id, 0, 0);
    c2.drawImage(tmp, 10 + k * cw * s, 10, cw * s, ch * s);
  });
  c2.fillStyle = '#fff'; c2.font = '14px sans-serif'; ['movers ON', 'movers OFF', 'reference'].forEach((t, k) => c2.fillText(t, 14 + k * cw * s, 24));
};
// Mask of pixels whose primary hit is a mover (index mi or any), plus a "contact" ring: static pixels whose hit is
// within `ring` m of a mover. Bottom-up like readPixels. Returns {mov, ring}.
window.moverMask = (ring = 0.15) => {
  const cam = rc.ctx.viewer.camera, sc = rc.ctx.scene, st = rc.state, W = cam.W, H = cam.H;
  const ms = sc.movers.filter(m => m.probes !== false).map(m => ({ m, p: m.pose(st) })).filter(o => o.p.on !== false);
  const R = o => o.p.rot || [1, 0, 0, 0, 1, 0, 0, 0, 1];
  const dm = (o, x, y, z) => { const r = R(o), q = [x - o.p.pos[0], y - o.p.pos[1], z - o.p.pos[2]];
    return o.m.sdf(r[0] * q[0] + r[3] * q[1] + r[6] * q[2], r[1] * q[0] + r[4] * q[1] + r[7] * q[2], r[2] * q[0] + r[5] * q[1] + r[8] * q[2]); };
  const dyn = (x, y, z) => Math.min(...ms.map(o => dm(o, x, y, z)));
  const sdf = sc.sdf ? sc.sdf.bind(sc) : null;
  const mov = new Uint8Array(W * H), rg = new Uint8Array(W * H);
  for (let py = 0; py < H; py++) for (let px = 0; px < W; px++) {
    const x = (px + .5) / W * 2 - 1, y = (py + .5) / H * 2 - 1;
    let d = [0, 1, 2].map(k => cam.r[k] * x * cam.th * cam.aspect + cam.u[k] * y * cam.th + cam.f[k]); const l = Math.hypot(...d); d = d.map(v => v / l);
    let t = 0, hit = 0;
    for (let i = 0; i < 160; i++) {
      const p = [cam.eye[0] + d[0] * t, cam.eye[1] + d[1] * t, cam.eye[2] + d[2] * t];
      const a = dyn(...p), b = sdf ? sdf(...p) : 1e9, e = Math.min(a, b);
      if (e < 1e-3 * Math.max(1, t)) { hit = a <= b ? 1 : 2; if (hit === 2 && a < ring) hit = 3; break; }
      t += e; if (t > 60) break;
    }
    if (hit === 1) mov[py * W + px] = 1; else if (hit === 3) rg[py * W + px] = 1;
  }
  return window.MASK = { mov, ring: rg, n: mov.reduce((a, b) => a + b, 0), nr: rg.reduce((a, b) => a + b, 0) };
};
window.maskMeans = () => { const { A, B, C } = MVimgs, ex = rc.ui.expo; const lin = c => -Math.log(Math.max(1e-4, 1 - Math.pow(c / 255, 2.2))) / ex;
  const res = {}; for (const key of ['mov', 'ring']) { const M = MASK[key]; let n = 0; const s = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (let p = 0; p < M.length; p++) if (M[p]) { n++; [A, B, C].forEach((im, j) => { for (let k = 0; k < 3; k++) s[j][k] += lin(im.b[p * 4 + k]); }); }
    const f = v => v.map(x => +(x / Math.max(1, n)).toFixed(4)); const lum = v => .2126 * v[0] + .7152 * v[1] + .0722 * v[2];
    const [on, off, ref] = s.map(f); res[key] = { px: n, on, off, ref, lumErr_on: +((lum(on) - lum(ref)) / Math.max(1e-6, lum(ref))).toFixed(3), lumErr_off: +((lum(off) - lum(ref)) / Math.max(1e-6, lum(ref))).toFixed(3) }; }
  res.spp = rc.ctx.viewer.samples; return res; };
