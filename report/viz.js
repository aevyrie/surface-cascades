// The idea, in 3D: probes on a room's surfaces at four cascade levels, one probe's rays per level over that level's
// distance interval, and the merge: the level-0 probe's eight level-1 parents (seam lines), their parents, and so on.
// three.js r128 (global THREE).
{
const box = document.getElementById("viz3d");
const S0 = 0.25, L0 = 1.92 * S0, LEVELS = 4;
const COL = [0x0b8a92, 0xe0872a, 0x7b5cd6, 0xd23c2c];
const interval = i => [L0 * (2 ** i - 1), L0 * (2 ** (i + 1) - 1)];

const renderer = new THREE.WebGLRenderer({antialias: true, alpha: true});
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
box.appendChild(renderer.domElement);
const scene = new THREE.Scene();
const cam = new THREE.PerspectiveCamera(45, 1, 0.05, 100);
scene.add(new THREE.HemisphereLight(0xffffff, 0x9a9488, 0.75));
const sun = new THREE.DirectionalLight(0xffffff, 0.45); sun.position.set(3, 6, 5); scene.add(sun);

// room: floor 4×4, back wall (z = 0), left wall (x = 0), a box on the floor, a light panel on the back wall
const solid = [];
const mat = new THREE.MeshLambertMaterial({color: 0xe8e4dc, side: THREE.DoubleSide});
function quad(w, h, pos, rot){
  const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), mat);
  m.position.set(...pos); m.rotation.set(...rot); scene.add(m); solid.push(m); return m;
}
quad(4, 4, [2, 0, 2], [-Math.PI / 2, 0, 0]);
quad(4, 2.6, [2, 1.3, 0], [0, 0, 0]);
quad(4, 2.6, [0, 1.3, 2], [0, Math.PI / 2, 0]);
const BX = [2.2, 3.2], BZ = [1.5, 2.5], BH = 1.1;
const boxMesh = new THREE.Mesh(new THREE.BoxGeometry(BX[1] - BX[0], BH, BZ[1] - BZ[0]), new THREE.MeshLambertMaterial({color: 0xd9d2c6}));
boxMesh.position.set((BX[0] + BX[1]) / 2, BH / 2, (BZ[0] + BZ[1]) / 2); scene.add(boxMesh); solid.push(boxMesh);
const lamp = new THREE.Mesh(new THREE.PlaneGeometry(1.4, 0.25), new THREE.MeshBasicMaterial({color: 0xffd36b}));
lamp.position.set(1.4, 2.3, 0.01); scene.add(lamp);
const edges = new THREE.LineSegments(new THREE.EdgesGeometry(boxMesh.geometry), new THREE.LineBasicMaterial({color: 0x8a8378}));
edges.position.copy(boxMesh.position); scene.add(edges);

// surfaces probes snap to: origin, two edge vectors, normal
const V = (x, y, z) => new THREE.Vector3(x, y, z);
const RECTS = [
  [V(0, 0, 0), V(4, 0, 0), V(0, 0, 4), V(0, 1, 0)],            // floor
  [V(0, 0, 0), V(4, 0, 0), V(0, 2.6, 0), V(0, 0, 1)],          // back wall
  [V(0, 0, 0), V(0, 0, 4), V(0, 2.6, 0), V(1, 0, 0)],          // left wall
  [V(BX[0], BH, BZ[0]), V(1, 0, 0), V(0, 0, 1), V(0, 1, 0)],   // box top
  [V(BX[0], 0, BZ[1]), V(1, 0, 0), V(0, BH, 0), V(0, 0, 1)],   // box front
  [V(BX[1], 0, BZ[0]), V(0, 0, 1), V(0, BH, 0), V(1, 0, 0)],   // box right
  [V(BX[0], 0, BZ[0]), V(0, 0, 1), V(0, BH, 0), V(-1, 0, 0)],  // box left
];
const underBox = p => p.y < 0.01 && p.x > BX[0] && p.x < BX[1] && p.z > BZ[0] && p.z < BZ[1];
// level i: one probe per cell of a grid of spacing S0·2^i on every surface
const probes = [];
for (let i = 0; i < LEVELS; i++){
  const s = S0 * 2 ** i, list = [];
  for (const [o, u, v, n] of RECTS){
    const nu = Math.max(1, Math.round(u.length() / s)), nv = Math.max(1, Math.round(v.length() / s));
    if (u.length() < s * 0.75 && v.length() < s * 0.75 && i > 1) continue;
    for (let a = 0; a < nu; a++) for (let b = 0; b < nv; b++){
      const p = o.clone().addScaledVector(u, (a + 0.5) / nu).addScaledVector(v, (b + 0.5) / nv);
      if (!underBox(p)) list.push({p: p.addScaledVector(n, 0.01), n});
    }
  }
  probes.push(list);
}
// probe dots, one instanced mesh per level
const dots = probes.map((list, i) => {
  const r = 0.025 + 0.012 * i;
  const m = new THREE.InstancedMesh(new THREE.SphereGeometry(r, 12, 8), new THREE.MeshBasicMaterial({color: COL[i]}), list.length);
  const t = new THREE.Matrix4();
  list.forEach((q, k) => { t.makeTranslation(q.p.x, q.p.y, q.p.z); m.setMatrixAt(k, t); });
  scene.add(m); return m;
});

// hemisphere directions about n: a Fibonacci spiral of count points
function dirs(n, count){
  const out = [], t = Math.abs(n.y) < 0.9 ? V(0, 1, 0) : V(1, 0, 0);
  const a = V().crossVectors(t, n).normalize(), b = V().crossVectors(n, a);
  for (let k = 0; k < count; k++){
    const z = 1 - (k + 0.5) / count, r = Math.sqrt(1 - z * z), ph = k * 2.399963;
    out.push(V().addScaledVector(a, r * Math.cos(ph)).addScaledVector(b, r * Math.sin(ph)).addScaledVector(n, z));
  }
  return out;
}
const ray = new THREE.Raycaster();
const overlay = new THREE.Group(); scene.add(overlay);
function segs(pts, color, opacity, dashed){
  const g = new THREE.BufferGeometry().setFromPoints(pts);
  const m = dashed ? new THREE.LineDashedMaterial({color, dashSize: 0.05, gapSize: 0.04, transparent: true, opacity})
                   : new THREE.LineBasicMaterial({color, transparent: true, opacity});
  const l = new THREE.LineSegments(g, m); if (dashed) l.computeLineDistances(); overlay.add(l);
}
function hitsMesh(pts, color){
  if (!pts.length) return;
  const m = new THREE.InstancedMesh(new THREE.SphereGeometry(0.018, 8, 6), new THREE.MeshBasicMaterial({color}), pts.length);
  const t = new THREE.Matrix4(); pts.forEach((p, k) => { t.makeTranslation(p.x, p.y, p.z); m.setMatrixAt(k, t); });
  overlay.add(m);
}
// one probe's rays over its level's interval: from t0 to t1, cut at the first surface
function traceProbe(q, i, opacity){
  const [t0, t1] = interval(i), line = [], hits = [];
  for (const d of dirs(q.n, 16 * 4 ** i)){
    const a = q.p.clone().addScaledVector(d, t0);
    ray.set(a, d); ray.far = t1 - t0;
    const h = ray.intersectObjects(solid)[0];
    line.push(a, h ? h.point : q.p.clone().addScaledVector(d, t1));
    if (h) hits.push(h.point);
  }
  segs(line, COL[i], opacity); hitsMesh(hits, COL[i]);
}
const nearest = (i, p, n, k) => probes[i].filter(q => q.n.dot(n) > -0.5).map(q => [q, q.p.distanceToSquared(p)]).sort((a, b) => a[1] - b[1]).slice(0, k).map(x => x[0]);

// one level at a time: level N's probes over every surface; the chain from the picked level-0 probe up to N,
// each level's nearest probe tracing its rays, the other seven parents as dots on dashed seam lines; one direction
// drawn thick through every interval up to N (the merge: where a level's interval ends, the next level's begins)
let N = 0, sel = null, fan = false;
const ink = 0x14161a;
function tube(a, b, color, r){
  const d = V().subVectors(b, a), m = new THREE.Mesh(new THREE.CylinderGeometry(r, r, d.length(), 8), new THREE.MeshBasicMaterial({color}));
  m.position.copy(a).addScaledVector(d, 0.5); m.quaternion.setFromUnitVectors(V(0, 1, 0), d.normalize()); overlay.add(m);
}
function rebuild(){
  overlay.clear();
  dots.forEach((m, i) => m.visible = i === N);
  if (!sel) return;
  const toLamp = V(1.4, 2.3, 0).sub(sel.p).normalize();
  const D = toLamp.dot(sel.n) > 0.1 ? toLamp : sel.n.clone().add(V(0.3, 0.6, 0.2)).normalize();
  let prev = sel;
  for (let i = 0; i <= N; i++){
    const here = i === 0 ? [sel] : nearest(i, sel.p, sel.n, 8);
    if (fan) traceProbe(here[0], i, i === N ? 0.75 : 0.3);
    if (i > 0){
      if (fan) segs(here.flatMap(q => [prev.p, q.p]), COL[i], 0.95, true);
      if (fan) hitsMesh(here.slice(1).map(q => q.p), COL[i]);
    }
    // the followed direction over this level's interval, from this level's nearest probe, cut at the first hit
    const [t0, t1] = interval(i), q = here[0], a = q.p.clone().addScaledVector(D, t0);
    ray.set(a, D); ray.far = t1 - t0;
    const h = ray.intersectObjects(solid)[0];
    tube(a, h ? h.point : q.p.clone().addScaledVector(D, t1), COL[i], 0.022);
    // where this level's rays come from: its probe on the surface (ringed), dotted out to where its band begins
    if (i > 0){
      // dotted: short beads from the probe to where its band begins
      const len = q.p.distanceTo(a), nb = Math.max(2, Math.round(len / 0.09));
      for (let k = 0; k < nb; k += 2) tube(q.p.clone().lerp(a, k / nb), q.p.clone().lerp(a, Math.min(1, (k + 1) / nb)), COL[i], 0.012);
      const ring = new THREE.Mesh(new THREE.TorusGeometry(0.075, 0.012, 8, 24), new THREE.MeshBasicMaterial({color: COL[i]}));
      ring.position.copy(q.p); ring.lookAt(q.p.clone().add(q.n)); overlay.add(ring);
    }
    if (i > 0) tube(prev.p.clone().addScaledVector(D, interval(i - 1)[1]), a, ink, 0.008);
    prev = here[0];
  }
  const m = new THREE.Mesh(new THREE.SphereGeometry(0.06, 16, 12), new THREE.MeshBasicMaterial({color: ink}));
  m.position.copy(sel.p); overlay.add(m);
}
sel = probes[0].find(q => q.n.y > 0.5 && Math.abs(q.p.x - 1.375) < 0.01 && Math.abs(q.p.z - 2.875) < 0.01) || probes[0][0];

// orbit camera: drag to turn, buttons zoom; a click (no drag) picks the nearest level-0 probe to the surface point
const tgt = V(2, 0.7, 2); let yaw = 0.72, pitch = 0.5, dist = 6.6;
function place(){ cam.position.set(tgt.x + dist * Math.cos(pitch) * Math.sin(yaw), tgt.y + dist * Math.sin(pitch), tgt.z + dist * Math.cos(pitch) * Math.cos(yaw)); cam.lookAt(tgt); }
let drag = null;
const cv = renderer.domElement;
cv.style.touchAction = "none";
cv.addEventListener("pointerdown", e => { drag = {x: e.clientX, y: e.clientY, moved: 0}; cv.setPointerCapture(e.pointerId); });
cv.addEventListener("pointermove", e => {
  if (!drag) return;
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.moved += Math.abs(dx) + Math.abs(dy);
  yaw -= dx * 0.008; pitch = Math.max(0.05, Math.min(1.45, pitch + dy * 0.006)); drag.x = e.clientX; drag.y = e.clientY;
  place(); frame();
});
cv.addEventListener("pointerup", e => {
  if (drag && drag.moved < 6){
    const r = cv.getBoundingClientRect();
    ray.setFromCamera({x: 2 * (e.clientX - r.left) / r.width - 1, y: 1 - 2 * (e.clientY - r.top) / r.height}, cam); ray.far = 100;
    const h = ray.intersectObjects(solid)[0];
    if (h){
      const n = h.face.normal.clone().transformDirection(h.object.matrixWorld);
      const q = probes[0].filter(q => q.n.dot(n) > 0.9).sort((a, b) => a.p.distanceToSquared(h.point) - b.p.distanceToSquared(h.point))[0];
      if (q){ sel = q; rebuild(); frame(); }
    }
  }
  drag = null;
});

function size(){
  const w = box.clientWidth, h = Math.min(560, Math.max(340, w * 0.62));
  renderer.setSize(w, h); cam.aspect = w / h; cam.updateProjectionMatrix(); frame();
}
let queued = false;
function frame(){ if (queued) return; queued = true; requestAnimationFrame(() => { queued = false; renderer.render(scene, cam); }); }

// controls: one level at a time
const ctl = document.getElementById("vizCtl");
const LABEL = i => { const [a, b] = interval(i); return `<b>Level ${i}</b> every ${(S0 * 2 ** i * 100).toFixed(0)} cm · ${16 * 4 ** i} rays · ${a.toFixed(2)}–${b.toFixed(2)} m`; };
function controls(){
  ctl.innerHTML = [0, 1, 2, 3].map(i => `<button role="tab" aria-selected="${i === N}" data-l="${i}"><i style="background:#${COL[i].toString(16).padStart(6, "0")}"></i>${LABEL(i)}</button>`).join("")
    + `<button aria-pressed="${fan}" data-f="1">All rays</button>`;
}
ctl.addEventListener("click", e => { const b = e.target.closest("button"); if (!b) return; if (b.dataset.f) fan = !fan; else N = +b.dataset.l; controls(); rebuild(); frame(); });
controls();
new ResizeObserver(size).observe(box);
place(); rebuild(); size();
}
