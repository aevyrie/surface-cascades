// Composite for the reference views: reference / split RC | reference / diff, written
// over the view pass output (the RC image is already tonemapped there; `hdr` holds its linear radiance).
// Plus the error statistics (FS_ERR), at the reference's footprint (rc_lin): per 8×8 block (Σ|Δlum|, Σref lum, Σ|Δ|/(ref+.01), ΣΔ²).
struct CompU {
  res: vec2u, ref_res: vec2u,
  view: u32, diff_mode: u32, has_ref: u32, _p: u32,
  split: f32, diff_scale: f32, expo: f32, _q: f32,
}
@group(0) @binding(0) var out_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(1) var<storage, read> hdr: array<vec4f>;
@group(0) @binding(2) var<storage, read> acc: array<vec4f>;
@group(0) @binding(3) var<uniform> cu: CompU;
@group(0) @binding(4) var<storage, read_write> err: array<vec4f>;

fn tonemap(c: vec3f) -> vec3f { return 1. - exp(-max(c, vec3f(0.)) * cu.expo); }
// non-finite test on the bits (Metal fast math folds x != x to false)
fn fin(x: f32) -> bool { return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u; }
fn lum(c: vec3f) -> f32 { return dot(c, vec3f(.2126, .7152, .0722)); }
// The reference renders at a lower resolution (one texel per block of canvas pixels) with a box pixel filter
// (reference.rs RefOpts::jitter): the canvas pixel's reference texel, and the RC image box-filtered over the same
// texel's canvas pixels, so the two are compared over the same footprint.
fn ref_texel(p: vec2u) -> vec2u { return min(p * cu.ref_res / cu.res, cu.ref_res - 1u); }
fn ref_lin(p: vec2u) -> vec3f { let q = ref_texel(p); return acc[q.y * cu.ref_res.x + q.x].rgb; }
fn rc_lin(p: vec2u) -> vec3f {
  let q = ref_texel(p);
  let lo = (q * cu.res + cu.ref_res - 1u) / cu.ref_res;
  let hi = min(((q + 1u) * cu.res + cu.ref_res - 1u) / cu.ref_res, cu.res);
  var s = vec3f(0.); var n = 0.;
  for (var y = lo.y; y < hi.y; y++) {
    for (var x = lo.x; x < hi.x; x++) { s += hdr[y * cu.res.x + x].rgb; n += 1.; }
  }
  return s / max(n, 1.);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= cu.res.x || gid.y >= cu.res.y || cu.has_ref == 0u) { return; }
  let p = gid.xy; let pix = vec2i(p);
  let h = hdr[p.y * cu.res.x + p.x].rgb;
  var c = tonemap(h); var write = false;
  if (cu.view == 1u) { c = tonemap(ref_lin(p)); write = true; }
  else if (cu.view == 2u) {
    let x = f32(p.x) + .5;
    if (x > cu.split) { c = tonemap(ref_lin(p)); write = true; }
    if (abs(x - cu.split) < 1.) { c = vec3f(1.); write = true; }
  } else if (cu.view == 3u) {
    // error of the pixel's 8×8 block of reference texels (block means: the reference's per-texel sample noise
    // averages out, as in the error statistics), on a fixed scale: uncoloured below 8 % of diff_scale, full colour at diff_scale (relative
    // in rel mode, else absolute luminance), the same in every image. Grey context from the reference; red = RC
    // too bright, blue = RC too dark.
    let b0 = (ref_texel(p) / 8u) * 8u; let b1 = min(b0 + 8u, cu.ref_res);
    var sr = 0.; var sc = 0.;
    for (var y = b0.y; y < b1.y; y++) {
      for (var x = b0.x; x < b1.x; x++) {
        sr += lum(acc[y * cu.ref_res.x + x].rgb);
        let lo = (vec2u(x, y) * cu.res + cu.ref_res - 1u) / cu.ref_res;
        let hi = min((vec2u(x + 1u, y + 1u) * cu.res + cu.ref_res - 1u) / cu.ref_res, cu.res);
        var s = 0.; var n = 0.;
        for (var v = lo.y; v < hi.y; v++) { for (var u = lo.x; u < hi.x; u++) { s += lum(hdr[v * cu.res.x + u].rgb); n += 1.; } }
        sc += s / max(n, 1.);
      }
    }
    let nb = f32((b1.x - b0.x) * (b1.y - b0.y));
    let r = sr / nb; let d = sc / nb - r;
    // colour ramps from 8 % of diff_scale (2 % error at the default 0.25) to full at diff_scale
    let e = select(abs(d), abs(d) / (r + .01), cu.diff_mode == 0u) / cu.diff_scale;
    c = mix(vec3f(lum(tonemap(ref_lin(p)))), select(vec3f(.15, .5, 1.), vec3f(1., .3, .1), d > 0.), clamp((e - .08) / .92, 0., 1.));
    write = true;
  }
  if (write) { textureStore(out_tex, pix, vec4f(c, 1.)); }
}

@compute @workgroup_size(8, 8)
fn err_main(@builtin(global_invocation_id) gid: vec3u) {
  let nb = (cu.res + 7u) / 8u;
  if (gid.x >= nb.x || gid.y >= nb.y) { return; }
  // second vec4: block sums of rc and reference luminance and the pixel count (gradient error between block means,
  // reference.rs: at the block scale the reference's sample noise mostly averages out)
  var s = vec4f(0.); var g = vec4f(0.);
  for (var y = 0u; y < 8u; y++) {
    for (var x = 0u; x < 8u; x++) {
      let p = gid.xy * 8u + vec2u(x, y);
      if (p.x >= cu.res.x || p.y >= cu.res.y) { continue; }
      let a = lum(rc_lin(p)); let r = lum(ref_lin(p)); let d = abs(a - r);
      if (!fin(d) || !fin(r)) { continue; }   // a non-finite pixel would poison the whole sum
      s += vec4f(d, r, d / (r + .01), d * d);
      g += vec4f(a, r, 1., 0.);
    }
  }
  let o = 2u * (gid.y * nb.x + gid.x);
  err[o] = s; err[o + 1u] = g;
}
