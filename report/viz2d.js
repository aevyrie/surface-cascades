// The idea in 2D: a slice through a room (floor, left wall, a box, a lamp). Probes sit on the surfaces, one per
// cell of a grid that doubles at each level; each level traces twice the directions of the one below over a distance
// band that starts where the lower band ends and reaches twice as far again. Canvas 2D, no library.
{
const cv = document.getElementById("viz2d"), ctx = cv.getContext("2d");
const S0 = 0.4, L0 = 1.92 * S0, LEVELS = 4, W = 10, H = 5.2;
const COL = ["#0b8a92", "#e0872a", "#7b5cd6", "#d23c2c"];
const interval = i => [L0 * (2 ** i - 1), L0 * (2 ** (i + 1) - 1)];
const nDirs = i => 8 * 2 ** i;
// surfaces: segments [x0, y0, x1, y1, nx, ny]; the box is solid
const BOX = [5.2, 6.8, 1.6];
const SEGS = [
  [0, 0, BOX[0], 0, 0, 1], [BOX[1], 0, W, 0, 0, 1],
  [0, 0, 0, H, 1, 0],
  [BOX[0], 0, BOX[0], BOX[2], -1, 0], [BOX[0], BOX[2], BOX[1], BOX[2], 0, 1], [BOX[1], 0, BOX[1], BOX[2], 1, 0],
];
const LAMP = [0, 3.6, 0, 4.6];
// probes per level: along each surface, one per cell of spacing S0·2^i
const probes = [];
for (let i = 0; i < LEVELS; i++){
  const s = S0 * 2 ** i, list = [];
  for (const [x0, y0, x1, y1, nx, ny] of SEGS){
    const len = Math.hypot(x1 - x0, y1 - y0), n = Math.max(1, Math.round(len / s));
    for (let k = 0; k < n; k++){ const t = (k + 0.5) / n; list.push({x: x0 + (x1 - x0) * t, y: y0 + (y1 - y0) * t, nx, ny}); }
  }
  probes.push(list);
}
// first hit of a ray from (ox, oy) along (dx, dy) within [t0, t1] against the surfaces; returns t or null
function hit(ox, oy, dx, dy, t0, t1){
  let best = null;
  for (const [x0, y0, x1, y1] of SEGS){
    const ex = x1 - x0, ey = y1 - y0, den = dx * ey - dy * ex;
    if (Math.abs(den) < 1e-9) continue;
    const t = ((x0 - ox) * ey - (y0 - oy) * ex) / den, u = ((x0 - ox) * dy - (y0 - oy) * dx) / den;
    if (t > t0 + 1e-4 && t < t1 && u >= 0 && u <= 1 && (best === null || t < best)) best = t;
  }
  return best;
}
const onLamp = (x, y) => Math.abs(x) < 1e-3 && y >= LAMP[1] && y <= LAMP[3];
// directions over the half circle about the normal, evenly spaced
function dirs(p, count){
  const a = Math.atan2(p.ny, p.nx), out = [];
  for (let k = 0; k < count; k++){ const t = a - Math.PI / 2 + Math.PI * (k + 0.5) / count; out.push([Math.cos(t), Math.sin(t)]); }
  return out;
}
const nearest = (i, p, k) => probes[i].filter(q => q.nx * p.nx + q.ny * p.ny > -0.5)
  .map(q => [q, (q.x - p.x) ** 2 + (q.y - p.y) ** 2]).sort((a, b) => a[1] - b[1]).slice(0, k).map(x => x[0]);

let N = 0, every = false, sel = probes[0].find(q => q.ny > 0.5 && Math.abs(q.x - 3.0) < 0.21) || probes[0][0];
let scale = 1, ox = 0, oy = 0;
const X = x => ox + x * scale, Y = y => oy - y * scale;

function rays(p, i, alpha, width){
  const [t0, t1] = interval(i);
  ctx.globalAlpha = alpha; ctx.lineWidth = width;
  for (const [dx, dy] of dirs(p, nDirs(i))){
    const t = hit(p.x, p.y, dx, dy, 0, t1);
    if (t !== null && t < t0) continue; // blocked before the band: the lower levels see that surface
    const e = t === null ? t1 : t;
    ctx.strokeStyle = COL[i];
    ctx.beginPath(); ctx.moveTo(X(p.x + dx * t0), Y(p.y + dy * t0)); ctx.lineTo(X(p.x + dx * e), Y(p.y + dy * e)); ctx.stroke();
    if (t !== null){
      const hx = p.x + dx * t, hy = p.y + dy * t;
      ctx.fillStyle = onLamp(hx, hy) ? "#f2b100" : COL[i];
      ctx.beginPath(); ctx.arc(X(hx), Y(hy), Math.max(2, width + 1), 0, 7); ctx.fill();
    }
  }
  ctx.globalAlpha = 1;
}
function dot(p, r, c){ ctx.fillStyle = c; ctx.beginPath(); ctx.arc(X(p.x), Y(p.y), r, 0, 7); ctx.fill(); }

function draw(){
  const w = cv.clientWidth, h = Math.round(Math.min(520, Math.max(300, w * 0.52))), dpr = Math.min(devicePixelRatio, 2);
  cv.style.height = h + "px"; cv.width = w * dpr; cv.height = h * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  scale = Math.min((w - 24) / W, (h - 24) / H); ox = (w - W * scale) / 2; oy = h - 12;
  const css = getComputedStyle(cv), ink = css.color;
  ctx.clearRect(0, 0, w, h);
  // room
  ctx.fillStyle = "rgba(128,120,108,.28)"; ctx.fillRect(X(BOX[0]), Y(BOX[2]), (BOX[1] - BOX[0]) * scale, BOX[2] * scale);
  ctx.strokeStyle = ink; ctx.lineWidth = 2.5; ctx.lineCap = "round";
  for (const [x0, y0, x1, y1] of SEGS){ ctx.beginPath(); ctx.moveTo(X(x0), Y(y0)); ctx.lineTo(X(x1), Y(y1)); ctx.stroke(); }
  ctx.strokeStyle = "#f2b100"; ctx.lineWidth = 7; ctx.beginPath(); ctx.moveTo(X(LAMP[0]), Y(LAMP[1])); ctx.lineTo(X(LAMP[2]), Y(LAMP[3])); ctx.stroke();
  ctx.lineCap = "butt";
  if (every){
    // every probe of level N over its band: together they cover that band of distances everywhere
    for (const p of probes[N]) rays(p, N, 0.35, 1);
    for (const p of probes[N]) dot(p, 3 + N, COL[N]);
    return;
  }
  // the chain from the picked level-0 probe: at each level up to N, its nearest probe's rays (level N strongest),
  // dashed links to the two probes of that level it takes light from, and their band drawn as an arc pair
  for (let i = 0; i <= N; i++){
    const here = i === 0 ? [sel] : nearest(i, sel, 2);
    const [t0, t1] = interval(i), a = Math.atan2(sel.ny, sel.nx);
    ctx.strokeStyle = COL[i]; ctx.globalAlpha = 0.25; ctx.lineWidth = 1; ctx.setLineDash([3, 4]);
    for (const t of [t0, t1]) if (t > 0){ ctx.beginPath(); ctx.arc(X(here[0].x), Y(here[0].y), t * scale, -a - Math.PI / 2, -a + Math.PI / 2); ctx.stroke(); }
    ctx.setLineDash([]); ctx.globalAlpha = 1;
    rays(here[0], i, i === N ? 0.9 : 0.4, i === N ? 1.6 : 1);
    if (i > 0){
      ctx.strokeStyle = COL[i]; ctx.lineWidth = 1.5; ctx.setLineDash([5, 4]);
      for (const q of here){ ctx.beginPath(); ctx.moveTo(X(sel.x), Y(sel.y)); ctx.lineTo(X(q.x), Y(q.y)); ctx.stroke(); }
      ctx.setLineDash([]);
    }
  }
  for (let i = 0; i <= N; i++) for (const p of probes[i]) dot(p, i === N ? 3 + i : 1.6, i === N ? COL[i] : "rgba(128,128,128,.5)");
  for (let i = 1; i <= N; i++) for (const q of nearest(i, sel, 2)){ dot(q, 5 + i, COL[i]); dot(q, 2, "#fff"); }
  dot(sel, 6, ink);
}

const ctl = document.getElementById("viz2dCtl");
const LABEL = i => { const [a, b] = interval(i); return `<b>Level ${i}</b> every ${(S0 * 2 ** i).toFixed(1)} m · ${nDirs(i)} rays · ${a.toFixed(2)}–${b.toFixed(2)} m`; };
function controls(){
  ctl.innerHTML = [0, 1, 2, 3].map(i => `<button role="tab" aria-selected="${i === N}" data-l="${i}"><i style="background:${COL[i]}"></i>${LABEL(i)}</button>`).join("")
    + `<button aria-pressed="${every}" data-e="1">${every ? "Rays from every probe" : "Rays from one probe"}</button>`;
}
ctl.addEventListener("click", e => {
  const b = e.target.closest("button"); if (!b) return;
  if (b.dataset.e) every = !every; else N = +b.dataset.l;
  controls(); draw();
});
cv.addEventListener("click", e => {
  const r = cv.getBoundingClientRect(), x = (e.clientX - r.left - ox) / scale, y = (oy - (e.clientY - r.top)) / scale;
  sel = probes[0].map(q => [q, (q.x - x) ** 2 + (q.y - y) ** 2]).sort((a, b) => a[1] - b[1])[0][0];
  every = false; controls(); draw();
});
controls();
new ResizeObserver(draw).observe(cv);
}
