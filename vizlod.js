// Which probes update: a third-person view of a larger scene with the player camera moving through it. Level i is
// kept up to date within R·2^i of the camera (rings on the floor), plus every probe a live probe one level down reads
// from (its parents); the rest keep their last values. Levels are drawn as stacked layers above the surfaces.
// three.js r128 (global THREE). Illustrative scale: s0 = 0.5 m, R = 3 m.
{
const box = document.getElementById("vizlod");
const S0 = 0.5, R = 2.5, LEVELS = 4, SIZE = 48, LIFT = 0.5;
const COL = [0x0b8a92, 0xe0872a, 0x7b5cd6, 0xd23c2c];
const renderer = new THREE.WebGLRenderer({antialias: true, alpha: true});
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
box.appendChild(renderer.domElement);
const scene = new THREE.Scene();
const view = new THREE.PerspectiveCamera(40, 1, 0.1, 200);
scene.add(new THREE.HemisphereLight(0xffffff, 0x9a9488, 0.8));
const sun = new THREE.DirectionalLight(0xffffff, 0.4); sun.position.set(5, 12, 8); scene.add(sun);
const V = (x, y, z) => new THREE.Vector3(x, y, z);

// scene: a floor and a few blocks (probes on the floor and on block tops)
const floor = new THREE.Mesh(new THREE.PlaneGeometry(SIZE, SIZE), new THREE.MeshLambertMaterial({color: 0xe8e4dc}));
floor.rotation.x = -Math.PI / 2; scene.add(floor);
const BLOCKS = [[-12, -10, 5, 5, 2], [10, -14, 6, 3, 3], [-14, 12, 3, 8, 1.5], [12, 10, 5, 5, 4], [0, 0, 3, 3, 1.5], [-3, -18, 10, 2, 2.5], [20, -2, 2, 10, 2], [-20, -2, 3, 3, 3]];
const bm = new THREE.MeshLambertMaterial({color: 0xd2cabd});
for (const [x, z, w, d, h] of BLOCKS){ const m = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), bm); m.position.set(x, h / 2, z); scene.add(m); }
const inBlock = (x, z) => BLOCKS.some(([bx, bz, w, d]) => Math.abs(x - bx) < w / 2 && Math.abs(z - bz) < d / 2);
const heightAt = (x, z) => { for (const [bx, bz, w, d, h] of BLOCKS) if (Math.abs(x - bx) < w / 2 && Math.abs(z - bz) < d / 2) return h; return 0; };

// probes: level i on a grid of spacing S0·2^i over the floor and the block tops
const probes = [];
for (let i = 0; i < LEVELS; i++){
  const s = S0 * 2 ** i, n = Math.round(SIZE / s), list = [];
  for (let a = 0; a < n; a++) for (let b = 0; b < n; b++){
    const x = -SIZE / 2 + (a + 0.5) * s, z = -SIZE / 2 + (b + 0.5) * s;
    list.push(V(x, heightAt(x, z), z));
  }
  probes.push(list);
}
// parents: the 2×2 probes one level up around each probe (on a plane, a level-i probe sits among 4 coarser ones)
const parents = probes.slice(0, LEVELS - 1).map((list, i) => {
  const s = S0 * 2 ** (i + 1), n = Math.round(SIZE / s);
  return list.map(p => {
    const fa = (p.x + SIZE / 2) / s - 0.5, fb = (p.z + SIZE / 2) / s - 0.5, a0 = Math.floor(fa), b0 = Math.floor(fb), out = [];
    for (const a of [a0, a0 + 1]) for (const b of [b0, b0 + 1]) if (a >= 0 && b >= 0 && a < n && b < n) out.push(a * n + b);
    return out;
  });
});

const geo = new THREE.SphereGeometry(1, 10, 8);
const layers = probes.map((list, i) => {
  const m = new THREE.InstancedMesh(geo, new THREE.MeshBasicMaterial(), list.length);
  m.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(list.length * 3), 3);
  scene.add(m); return m;
});
const rings = [0, 1, 2, 3].map(i => {
  const pts = []; for (let k = 0; k <= 96; k++){ const a = k / 96 * Math.PI * 2; pts.push(V(Math.cos(a), 0, Math.sin(a))); }
  const l = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({color: COL[i]}));
  scene.add(l); return l;
});
// the player camera: a small frustum
const camGroup = new THREE.Group(); scene.add(camGroup);
const fr = new THREE.Mesh(new THREE.ConeGeometry(0.55, 1.1, 4, 1, true), new THREE.MeshBasicMaterial({color: 0x14161a, wireframe: true}));
fr.rotation.x = Math.PI / 2; fr.rotation.y = Math.PI / 4; fr.position.z = 0.55; camGroup.add(fr);
const body = new THREE.Mesh(new THREE.BoxGeometry(0.5, 0.4, 0.6), new THREE.MeshBasicMaterial({color: 0x14161a})); body.position.z = -0.2; camGroup.add(body);

let show = -1, t = 0, playing = !matchMedia("(prefers-reduced-motion: reduce)").matches;
const grey = new THREE.Color(0xb9b4ab), tmp = new THREE.Matrix4(), c = new THREE.Color();
const counts = [0, 0, 0, 0];
function update(){
  // camera path: a loop between the blocks
  const px = 16 * Math.sin(t), pz = 13 * Math.sin(2 * t), y = 1.7;
  const dx = 16 * Math.cos(t), dz = 26 * Math.cos(2 * t);
  camGroup.position.set(px, y, pz); camGroup.rotation.y = Math.atan2(dx, dz);
  const cam = V(px, y, pz);
  // live set: level i within R·2^i + 3·s_i of the camera, plus parents of live level-(i-1) probes
  let live = [];
  for (let i = 0; i < LEVELS; i++){
    const s = S0 * 2 ** i, r = R * 2 ** i + 3 * s, set = new Uint8Array(probes[i].length);
    probes[i].forEach((p, k) => { if (p.distanceTo(cam) < r) set[k] = 1; });
    if (i > 0) live[i - 1].forEach((on, k) => { if (on) for (const q of parents[i - 1][k]) set[q] = 1; });
    live.push(set);
    rings[i].position.set(px, 0.02, pz); rings[i].scale.setScalar(R * 2 ** i); rings[i].visible = show < 0 || show === i;
  }
  for (let i = 0; i < LEVELS; i++){
    const m = layers[i], lift = show < 0 ? 0.08 + LIFT * i : 0.08, vis = show < 0 || show === i;
    m.visible = vis; counts[i] = 0;
    if (!vis) continue;
    const r = 0.08 + 0.06 * i;
    probes[i].forEach((p, k) => {
      const on = live[i][k]; counts[i] += on;
      tmp.makeScale(on ? r : r * 0.55, on ? r : r * 0.55, on ? r : r * 0.55).setPosition(p.x, p.y + lift, p.z);
      m.setMatrixAt(k, tmp); m.setColorAt(k, on ? c.setHex(COL[i]) : grey);
    });
    m.instanceMatrix.needsUpdate = true; m.instanceColor.needsUpdate = true;
  }
  stats.textContent = counts.map((n, i) => `level ${i}: ${n} of ${probes[i].length} live`).join(" · ");
}

// viewer camera: drag to orbit
let yaw = 0.6, pitch = 0.8, dist = 62, drag = null;
const tgt = V(0, 0, 0);
function place(){ view.position.set(dist * Math.cos(pitch) * Math.sin(yaw), dist * Math.sin(pitch), dist * Math.cos(pitch) * Math.cos(yaw)); view.lookAt(tgt); }
const cv = renderer.domElement; cv.style.touchAction = "none";
cv.addEventListener("pointerdown", e => { drag = {x: e.clientX, y: e.clientY}; cv.setPointerCapture(e.pointerId); });
cv.addEventListener("pointermove", e => { if (!drag) return; yaw -= (e.clientX - drag.x) * 0.008; pitch = Math.max(0.15, Math.min(1.45, pitch + (e.clientY - drag.y) * 0.006)); drag = {x: e.clientX, y: e.clientY}; place(); if (!playing) render(); });
cv.addEventListener("pointerup", () => drag = null);

function size(){ const w = box.clientWidth, h = Math.min(560, Math.max(340, w * 0.6)); renderer.setSize(w, h); view.aspect = w / h; view.updateProjectionMatrix(); render(); }
function render(){ renderer.render(scene, view); }
let last = 0, visible = true;
function loop(ts){
  if (playing && visible){ t += Math.min(0.05, (ts - last) / 1000) * 0.12; update(); render(); }
  last = ts; requestAnimationFrame(loop);
}
new IntersectionObserver(es => visible = es[0].isIntersecting).observe(box);

const ctl = document.getElementById("vizlodCtl"), stats = document.getElementById("vizlodStats");
function controls(){
  ctl.innerHTML = `<button aria-pressed="${playing}" data-p="1">${playing ? "Pause" : "Play"}</button>`
    + `<button role="tab" aria-selected="${show < 0}" data-l="-1">All levels</button>`
    + [0, 1, 2, 3].map(i => `<button role="tab" aria-selected="${show === i}" data-l="${i}"><i style="background:#${COL[i].toString(16).padStart(6, "0")}"></i>Level ${i}</button>`).join("");
}
ctl.addEventListener("click", e => {
  const b = e.target.closest("button"); if (!b) return;
  if (b.dataset.p) playing = !playing; else show = +b.dataset.l;
  controls(); update(); render();
});
controls(); place(); update(); new ResizeObserver(size).observe(box); requestAnimationFrame(loop);
}
