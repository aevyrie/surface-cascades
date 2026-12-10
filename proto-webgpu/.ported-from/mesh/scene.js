// Helpers for mesh scenes (scene.mesh, format documented in sdf.js).
//
// MESH_SCENE_GLSL: put it in scene.glsl (after SDF_LIB/LIGHTS_GLSL). It declares the functions sdf.js defines
// later and implements sceneStatic() with the baked field. In material(), call
//   sdfMeshMaterial(id, alb, em, rough, metal)
// for static ids (0 .. materials.length-1) and handle your own dynamic ids (use >= 1000) yourself.
// Mesh movers (scene.movers entries with a `mesh`): add sdfMeshMovers(p) to sceneDynamic (returns (d, mover.mat)).
export const MESH_SCENE_GLSL = `
vec2 sdfBaked(vec3 p);
vec2 sdfMeshMovers(vec3 p);
void sdfMeshMaterial(float id, out vec3 alb, out vec3 em, out float rough, out float metal);
vec2 sceneStatic(vec3 p){ return sdfBaked(p); }
`;

// Procedural triangle-mesh builder (for tests). All faces wind counter-clockwise seen from the side the
// normal points to; "inward" boxes (rooms) face inside.
export class MeshBuilder {
  constructor() { this.pos = []; this.idx = []; this.mat = []; this.materials = []; }
  material(m) { this.materials.push(m); return this.materials.length - 1; }
  vert(p) { this.pos.push(p[0], p[1], p[2]); return this.pos.length / 3 - 1; }
  tri(a, b, c, m) { this.idx.push(a, b, c); this.mat.push(m); }
  // Quad o + u*s + v*t (s,t in [0,1]), normal = u × v, tessellated nu × nv. matFn(s,t) -> material per cell.
  quad(o, u, v, matFn, nu = 1, nv = 1) {
    const base = this.pos.length / 3;
    for (let j = 0; j <= nv; j++) for (let i = 0; i <= nu; i++) {
      const s = i / nu, t = j / nv;
      this.vert([o[0] + u[0] * s + v[0] * t, o[1] + u[1] * s + v[1] * t, o[2] + u[2] * s + v[2] * t]);
    }
    for (let j = 0; j < nv; j++) for (let i = 0; i < nu; i++) {
      const a = base + i + j * (nu + 1), b = a + 1, c = a + nu + 2, d = a + nu + 1;
      const m = typeof matFn === 'function' ? matFn((i + .5) / nu, (j + .5) / nv) : matFn;
      this.tri(a, b, c, m); this.tri(a, c, d, m);
    }
  }
  // Axis-aligned box: centre c, half extents e. cell = tessellation size (m). opts: { inward, skip: ['+y',...] }
  box(c, e, mat, cell = 1e9, opts = {}) {
    const faces = [ // [name, origin corner, u, v] with u×v pointing outward
      ['+x', [1, -1, -1], [0, 2, 0], [0, 0, 2]], ['-x', [-1, -1, -1], [0, 0, 2], [0, 2, 0]],
      ['+y', [-1, 1, -1], [0, 0, 2], [2, 0, 0]], ['-y', [-1, -1, -1], [2, 0, 0], [0, 0, 2]],
      ['+z', [-1, -1, 1], [2, 0, 0], [0, 2, 0]], ['-z', [-1, -1, -1], [0, 2, 0], [2, 0, 0]],
    ];
    for (const [name, o, u, v] of faces) {
      if (opts.skip && opts.skip.includes(name)) continue;
      const O = o.map((x, a) => c[a] + x * e[a]), U = u.map((x, a) => x * e[a]), V = v.map((x, a) => x * e[a]);
      const nu = Math.max(1, Math.ceil(Math.hypot(...U) / cell)), nv = Math.max(1, Math.ceil(Math.hypot(...V) / cell));
      const m = typeof mat === 'function' ? (s, t) => mat(name, O.map((x, a) => x + U[a] * s + V[a] * t)) : mat;
      if (opts.inward) this.quad(O.map((x, a) => x + V[a]), U, V.map(x => -x), typeof m === 'function' ? (s, t) => m(s, 1 - t) : m, nu, nv);
      else this.quad(O, U, V, m, nu, nv);
    }
  }
  sphere(c, r, mat, seg = 32) {
    const base = this.pos.length / 3, rings = seg / 2;
    for (let j = 0; j <= rings; j++) for (let i = 0; i <= seg; i++) {
      const th = Math.PI * j / rings, ph = 2 * Math.PI * i / seg;
      this.vert([c[0] + r * Math.sin(th) * Math.cos(ph), c[1] + r * Math.cos(th), c[2] + r * Math.sin(th) * Math.sin(ph)]);
    }
    for (let j = 0; j < rings; j++) for (let i = 0; i < seg; i++) {
      const a = base + i + j * (seg + 1), b = a + 1, d = a + seg + 1, e = d + 1;
      if (j > 0) this.tri(a, b, d, mat);
      if (j < rings - 1) this.tri(b, e, d, mat);
    }
  }
  build(extra = {}) {
    return { positions: new Float32Array(this.pos), indices: new Uint32Array(this.idx), triMat: new Uint16Array(this.mat), materials: this.materials, ...extra };
  }
}
