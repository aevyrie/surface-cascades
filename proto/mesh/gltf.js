// Minimal glTF 2.0 loader (.gltf + .bin/external or data URIs, and .glb) -> scene.mesh (format in sdf.js).
//
//   import { loadGltf } from '../mesh/gltf.js';
//   const mesh = await loadGltf(new URL('../assets/sponza/Sponza.gltf', import.meta.url), { textures: true });
//
// Flattens the default scene's node hierarchy (matrix or TRS) into world-space triangles (mode 4 only;
// non-indexed primitives supported). Per glTF material -> one entry in mesh.materials:
//   albedo   = baseColorFactor.rgb × average colour of baseColorTexture (sRGB-decoded, alpha-weighted)
//   emission = emissiveFactor × average emissiveTexture × KHR_materials_emissive_strength (× opts.emissiveScale)
//   rough    = roughnessFactor × average G of metallicRoughnessTexture; metal = metallicFactor × average B
// Options:
//   textures (true)       average textures (decodes each image once, downscaled to 32×32); false = factors only
//   skipTransparent (true) drop triangles of BLEND materials with alpha < 0.5 or transmission > 0.5 (glass, water)
//   transform             optional 4×4 column-major matrix applied after the scene graph (e.g. scale/offset)
//   onProgress(msg)       status callback
// Structure (for per-mesh SDFs, sdf.js clipmap mode): mesh.parts = [{ name, mesh, node, tri0, nTri, matrix }], one per
// glTF node with a mesh, in flattening order: triangles [tri0, tri0+nTri) of the flattened arrays belong to that node,
// matrix = its world matrix (column-major 4x4, incl. opts.transform). Nodes that share a glTF mesh share `mesh`.
// Raster data (for the viewer; unused by the SDF bake): mesh.normals (world, per vertex, zero if absent),
// mesh.uvs (TEXCOORD of the base-colour texture), and per material baseColorFactor (linear RGBA),
// baseColorTex (URL string of the base-colour image, object URL for embedded images; null if none), baseColorImage
// ({url} or {blob}), alphaMode, alphaCutoff, doubleSided. Images are not decoded here (the viewer loads them).
// Not supported: Draco/meshopt compression, KHR_mesh_quantization (non-float positions), sparse accessors,
// skinning/morph targets (bind pose is used), per-vertex colours, texture transforms.
const COMP = { 5120: Int8Array, 5121: Uint8Array, 5122: Int16Array, 5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array };
const NCOMP = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 };

function mul4(a, b) {
  const o = new Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k]; o[c * 4 + r] = s;
  }
  return o;
}
function trs(n) {
  if (n.matrix) return n.matrix.slice();
  const [x, y, z, w] = n.rotation || [0, 0, 0, 1], [sx, sy, sz] = n.scale || [1, 1, 1], [tx, ty, tz] = n.translation || [0, 0, 0];
  return [
    (1 - 2 * (y * y + z * z)) * sx, (2 * (x * y + z * w)) * sx, (2 * (x * z - y * w)) * sx, 0,
    (2 * (x * y - z * w)) * sy, (1 - 2 * (x * x + z * z)) * sy, (2 * (y * z + x * w)) * sy, 0,
    (2 * (x * z + y * w)) * sz, (2 * (y * z - x * w)) * sz, (1 - 2 * (x * x + y * y)) * sz, 0,
    tx, ty, tz, 1,
  ];
}
const srgb = c => c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);

export async function loadGltf(url, opts = {}) {
  const T0 = performance.now();
  const { textures = true, skipTransparent = true, onProgress = () => {} } = opts;
  url = new URL(url, location.href);
  onProgress('fetching ' + url.pathname);
  const raw = await (await fetch(url)).arrayBuffer();
  let json, glbBin = null;
  const dv = new DataView(raw);
  if (raw.byteLength >= 12 && dv.getUint32(0, true) === 0x46546C67) { // 'glTF'
    let off = 12;
    while (off < raw.byteLength) {
      const len = dv.getUint32(off, true), type = dv.getUint32(off + 4, true);
      if (type === 0x4E4F534A) json = JSON.parse(new TextDecoder().decode(new Uint8Array(raw, off + 8, len)));
      else if (type === 0x004E4942) glbBin = raw.slice(off + 8, off + 8 + len);
      off += 8 + len;
    }
  } else json = JSON.parse(new TextDecoder().decode(raw));
  const g = json;
  for (const ext of g.extensionsRequired || [])
    if (!['KHR_materials_emissive_strength', 'KHR_texture_transform', 'KHR_materials_specular'].includes(ext))
      throw new Error('glTF: unsupported required extension ' + ext);

  onProgress('loading buffers');
  const buffers = await Promise.all((g.buffers || []).map(async (b, i) => {
    if (b.uri === undefined) return glbBin;
    return (await fetch(new URL(b.uri, url))).arrayBuffer();
  }));
  const viewBytes = (vi) => { const v = g.bufferViews[vi]; return new Uint8Array(buffers[v.buffer], v.byteOffset || 0, v.byteLength); };

  // Accessor -> flat typed array (de-interleaved, as its own component type).
  function accessor(ai) {
    const a = g.accessors[ai], T = COMP[a.componentType], nc = NCOMP[a.type];
    if (a.sparse) throw new Error('glTF: sparse accessors not supported');
    if (a.bufferView === undefined) return new T(a.count * nc);
    const v = g.bufferViews[a.bufferView], buf = buffers[v.buffer];
    const base = (v.byteOffset || 0) + (a.byteOffset || 0), es = T.BYTES_PER_ELEMENT, stride = v.byteStride || nc * es;
    if (stride === nc * es && base % es === 0) return new T(buf, base, a.count * nc);
    const out = new T(a.count * nc), d = new DataView(buf);
    const get = { 5120: 'getInt8', 5121: 'getUint8', 5122: 'getInt16', 5123: 'getUint16', 5125: 'getUint32', 5126: 'getFloat32' }[a.componentType];
    for (let i = 0; i < a.count; i++) for (let c = 0; c < nc; c++) out[i * nc + c] = d[get](base + i * stride + c * es, true);
    return out;
  }

  // Average texture colour (linear RGB if srgbDecode, else raw 0..1), alpha-weighted; cached per image.
  const imgCache = new Map();
  // Persistent cache of texture averages (localStorage, keyed by glTF URL + image + byte size): decoding hundreds of
  // 2K images just to average them dominates load time for big scenes (Bistro exterior ~4-10 s). opts.avgCache /
  // URL avgCache=0 disables it. See LARGE_SCENES.md.
  let avgStore = null, avgDirty = false;
  const useAvgCache = (opts.avgCache ?? true) && (() => { try { return new URLSearchParams(location.search).get('avgCache') !== '0' && typeof localStorage !== 'undefined'; } catch { return false; } })();
  const AVG_KEY = 'gltf-avg:' + url.pathname;
  if (useAvgCache) { try { avgStore = JSON.parse(localStorage.getItem(AVG_KEY) || '{}'); } catch { avgStore = {}; } }
  async function avgImage(texIndex, srgbDecode) {
    const tex = g.textures?.[texIndex]; if (!tex) return null;
    const src = tex.source ?? tex.extensions?.EXT_texture_webp?.source ?? tex.extensions?.KHR_texture_basisu?.source;
    const key = src + (srgbDecode ? 's' : 'l');
    if (imgCache.has(key)) return imgCache.get(key);
    const im0 = g.images[src], skey = key + '|' + (im0.uri || 'bv' + im0.bufferView) + '|' + (im0.bufferView !== undefined ? g.bufferViews[im0.bufferView].byteLength : '');
    if (avgStore && skey in avgStore) { const v = Promise.resolve(avgStore[skey]); imgCache.set(key, v); return v; }
    const p = (async () => {
      const im = g.images[src];
      let blob;
      if (im.bufferView !== undefined) blob = new Blob([viewBytes(im.bufferView)], { type: im.mimeType });
      else blob = await (await fetch(new URL(im.uri, url))).blob();
      try {
        const S = 32, bmp = await createImageBitmap(blob, { resizeWidth: S, resizeHeight: S, resizeQuality: 'medium', colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
        const cv = new OffscreenCanvas(S, S), cx = cv.getContext('2d');
        cx.drawImage(bmp, 0, 0); bmp.close();
        const d = cx.getImageData(0, 0, S, S).data;
        let r = 0, gg = 0, b = 0, w = 0;
        for (let i = 0; i < d.length; i += 4) {
          const a = d[i + 3] / 255; if (a < 0.5) continue;
          const f = srgbDecode ? srgb : (x => x);
          r += f(d[i] / 255); gg += f(d[i + 1] / 255); b += f(d[i + 2] / 255); w++;
        }
        const out = w ? [r / w, gg / w, b / w] : [0, 0, 0];
        if (avgStore) { avgStore[skey] = out; avgDirty = true; }
        return out;
      } catch (e) { console.warn('glTF: could not decode image', im.uri || src, e); return null; }
    })();
    imgCache.set(key, p);
    return p;
  }

  // Materials
  onProgress('materials');
  const gm = g.materials || [];
  const skip = gm.map(m => skipTransparent && (
    (m.alphaMode === 'BLEND' && (m.pbrMetallicRoughness?.baseColorFactor?.[3] ?? 1) < 0.5) ||
    (m.extensions?.KHR_materials_transmission?.transmissionFactor ?? 0) > 0.5));
  const materials = [];
  const jobs = gm.map(async (m, i) => {
    const pbr = m.pbrMetallicRoughness || {};
    const f = pbr.baseColorFactor || [1, 1, 1, 1];
    let albedo = f.slice(0, 3), rough = pbr.roughnessFactor ?? 1, metal = pbr.metallicFactor ?? 0;
    let emission = (m.emissiveFactor || [0, 0, 0]).map(x => x * (m.extensions?.KHR_materials_emissive_strength?.emissiveStrength ?? 1) * (opts.emissiveScale ?? 1));
    if (textures) {
      const [bc, mr, em] = await Promise.all([
        pbr.baseColorTexture ? avgImage(pbr.baseColorTexture.index, true) : null,
        pbr.metallicRoughnessTexture ? avgImage(pbr.metallicRoughnessTexture.index, false) : null,
        m.emissiveTexture && emission.some(x => x > 0) ? avgImage(m.emissiveTexture.index, true) : null,
      ]);
      if (bc) albedo = albedo.map((x, a) => x * bc[a]);
      if (mr) { rough *= mr[1]; metal *= mr[2]; }
      if (em) emission = emission.map((x, a) => x * em[a]);
    }
    // raster data for the viewer: factors + base-colour image reference (not decoded here)
    const bcTex = pbr.baseColorTexture ? g.textures?.[pbr.baseColorTexture.index] : null;
    const im = bcTex ? g.images?.[bcTex.source] : null;
    const image = !im ? null : im.bufferView !== undefined
      ? { blob: new Blob([viewBytes(im.bufferView)], { type: im.mimeType }) }
      : { url: new URL(im.uri, url).href };
    materials[i] = {
      name: m.name || 'mat' + i, albedo, emission, rough: Math.min(1, Math.max(0.02, rough)), metal,
      baseColorFactor: f.slice(), baseColorImage: image,
      baseColorTex: image ? (image.url || URL.createObjectURL(image.blob)) : null,   // URL string (createImageBitmap(await fetch(...))) texCoord: pbr.baseColorTexture?.texCoord ?? 0,
      alphaMode: m.alphaMode || 'OPAQUE', alphaCutoff: m.alphaCutoff ?? 0.5, doubleSided: !!m.doubleSided,
    };
  });
  // decode in modest batches so hundreds of textures don't all decode at once
  for (let i = 0; i < jobs.length; i += 16) await Promise.all(jobs.slice(i, i + 16));
  if (avgDirty) { try { localStorage.setItem(AVG_KEY, JSON.stringify(avgStore)); } catch (e) { console.warn('glTF: average cache not saved', e); } }
  const matMs = Math.round(performance.now() - T0);
  const defMat = materials.length;
  materials.push({ name: 'default', albedo: [.8, .8, .8], emission: [0, 0, 0], rough: 1, metal: 0 });

  // Geometry
  onProgress('geometry');
  const prims = [], parts = [];
  let nV = 0, nI = 0, skipped = 0;
  const visit = (ni, parent) => {
    const n = g.nodes[ni], M = parent ? mul4(parent, trs(n)) : trs(n);
    if (n.mesh !== undefined) parts.push({ name: n.name || g.meshes[n.mesh].name || 'mesh' + n.mesh, mesh: n.mesh, node: ni, tri0: nI / 3, nTri: 0, matrix: M });
    if (n.mesh !== undefined) for (const p of g.meshes[n.mesh].primitives) {
      if ((p.mode ?? 4) !== 4 || p.attributes.POSITION === undefined) continue;
      if (p.extensions?.KHR_draco_mesh_compression) throw new Error('glTF: Draco compression not supported');
      const mi = p.material ?? -1;
      const cnt = p.indices !== undefined ? g.accessors[p.indices].count : g.accessors[p.attributes.POSITION].count;
      if (mi >= 0 && skip[mi]) { skipped += cnt / 3; continue; }
      if (g.accessors[p.attributes.POSITION].componentType !== 5126) throw new Error('glTF: quantized positions not supported');
      prims.push({ p, M, mi }); nV += g.accessors[p.attributes.POSITION].count; nI += cnt;
      parts[parts.length - 1].nTri += cnt / 3;
    }
    for (const c of n.children || []) visit(c, M);
  };
  const sc = g.scenes ? g.scenes[g.scene ?? 0] : { nodes: g.nodes.map((_, i) => i) };
  for (const r of sc.nodes) visit(r, opts.transform || null);

  const positions = new Float32Array(nV * 3), indices = new Uint32Array(nI), triMat = new Uint16Array(nI / 3);
  const normals = new Float32Array(nV * 3), uvs = new Float32Array(nV * 2);
  let vo = 0, io = 0;
  for (const { p, M, mi } of prims) {
    const pos = accessor(p.attributes.POSITION), nv = pos.length / 3;
    for (let i = 0; i < nv; i++) {
      const x = pos[3 * i], y = pos[3 * i + 1], z = pos[3 * i + 2], o = (vo + i) * 3;
      positions[o] = M[0] * x + M[4] * y + M[8] * z + M[12];
      positions[o + 1] = M[1] * x + M[5] * y + M[9] * z + M[13];
      positions[o + 2] = M[2] * x + M[6] * y + M[10] * z + M[14];
    }
    const det = M[0] * (M[5] * M[10] - M[9] * M[6]) - M[4] * (M[1] * M[10] - M[9] * M[2]) + M[8] * (M[1] * M[6] - M[5] * M[2]);
    if (p.attributes.NORMAL !== undefined) {
      // cofactor matrix = det · inverse-transpose of the upper 3×3
      const C = [M[5] * M[10] - M[6] * M[9], M[6] * M[8] - M[4] * M[10], M[4] * M[9] - M[5] * M[8],
                 M[2] * M[9] - M[1] * M[10], M[0] * M[10] - M[2] * M[8], M[1] * M[8] - M[0] * M[9],
                 M[1] * M[6] - M[2] * M[5], M[2] * M[4] - M[0] * M[6], M[0] * M[5] - M[1] * M[4]];
      const nrm = accessor(p.attributes.NORMAL), sg = det < 0 ? -1 : 1;
      for (let i = 0; i < nv; i++) {
        const x = nrm[3 * i], y = nrm[3 * i + 1], z = nrm[3 * i + 2];
        const a = C[0] * x + C[3] * y + C[6] * z, b = C[1] * x + C[4] * y + C[7] * z, c = C[2] * x + C[5] * y + C[8] * z;
        const l = sg / (Math.hypot(a, b, c) || 1), o = (vo + i) * 3;
        normals[o] = a * l; normals[o + 1] = b * l; normals[o + 2] = c * l;
      }
    }
    const tc = p.attributes['TEXCOORD_' + (materials[mi]?.texCoord ?? 0)];
    if (tc !== undefined) {
      const a = g.accessors[tc], uv = accessor(tc);
      const sc = a.normalized ? (a.componentType === 5121 ? 1 / 255 : a.componentType === 5123 ? 1 / 65535 : 1) : 1;
      for (let i = 0; i < 2 * nv; i++) uvs[vo * 2 + i] = uv[i] * sc;
    }
    const idx = p.indices !== undefined ? accessor(p.indices) : null;
    const cnt = idx ? idx.length : nv, m = mi >= 0 ? mi : defMat;
    for (let k = 0; k < cnt; k += 3) {
      const a = idx ? idx[k] : k, b = idx ? idx[k + 1] : k + 1, c = idx ? idx[k + 2] : k + 2;
      indices[io + k] = vo + a;
      indices[io + k + 1] = vo + (det < 0 ? c : b);
      indices[io + k + 2] = vo + (det < 0 ? b : c);
      triMat[(io + k) / 3] = m;
    }
    vo += nv; io += cnt;
  }
  const ms = Math.round(performance.now() - T0);
  const used = parts.filter(p => p.nTri > 0);
  const stats = { tris: nI / 3, verts: nV, materials: materials.length, parts: used.length, skippedTransparentTris: skipped, loadMs: ms, materialsMs: matMs, avgCache: useAvgCache ? (avgDirty ? 'miss' : 'hit') : 'off' };
  console.log('glTF loaded', url.pathname, JSON.stringify(stats));
  return { positions, indices, triMat, materials, normals, uvs, parts: used, stats };
}
