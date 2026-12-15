// Lens glare by FFT convolution of the view's linear radiance (flare.rs), as in bevy_lens_flare.
//
// Every frame:
// 1. `rows_forward`: each row of the image region is averaged down from the hdr buffer and transformed. The grid is
//    N x N with the image in its top left corner; the rest is zero, which keeps the circular convolution from
//    wrapping light around the screen's edges, and rows below the region are never written or read. Red and green
//    are packed into one complex number (R + iG), blue into another (B + 0i), so one complex FFT transforms all
//    three channels.
// 2. `columns_forward`: the grid becomes its spectrum.
// 3. `columns_inverse` multiplies each column of the spectrum by the glare kernel's spectrum as it loads it and
//    keeps only the image region's rows; `rows_inverse` transforms those rows back and writes the image region into
//    the glare texture.
// 4. `composite`: each pixel keeps `1 - intensity` of its light and gets the glare (bilinear from the region) added,
//    then is tonemapped into the displayed image. `intensity` is the glare's share of the light, set from the lens's
//    diffraction (flare.rs glare_fraction).
//
// Each FFT is one workgroup per line, held in workgroup memory, transformed with radix-2 Cooley-Tukey butterflies
// after a bit-reversed load. The multiply, the downsample and the copy into the texture are done in the FFT passes'
// loads and stores, so the grid makes as few trips through memory as possible.

const N: u32 = 512u;      // flare.rs sets N
const LOG2_N: u32 = 9u;   // flare.rs sets LOG2_N
const THREADS: u32 = 256u;
const PI: f32 = 3.141592653589793;

struct FU { region: vec2u, res: vec2u, intensity: f32, expo: f32, _p0: f32, _p1: f32 }
@group(0) @binding(0) var<uniform> fu: FU;
@group(0) @binding(1) var<storage, read> hdr: array<vec4f>;
// the grid the FFT passes transform in place
@group(0) @binding(2) var<storage, read_write> data: array<vec4f>;
// the forward spectrum, read by the multiply
@group(0) @binding(3) var<storage, read> spectrum: array<vec4f>;
// the glare kernel's spectrum: real, one value per channel
@group(0) @binding(4) var<storage, read> glare_kernel: array<vec4f>;
@group(0) @binding(5) var glare_tex: texture_2d<f32>;
@group(0) @binding(6) var samp: sampler;
// rows_inverse: the glare texture; composite: the displayed image
@group(0) @binding(7) var dst: texture_storage_2d<rgba16float, write>;

var<workgroup> line: array<vec4f, N>;

fn complex_mul(a: vec2f, b: vec2f) -> vec2f {
  return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// The bit-reversed position in `line` of element `i`.
fn slot(i: u32) -> u32 { return reverseBits(i) >> (32u - LOG2_N); }

// Transforms `line`, loaded in bit-reversed order. `sign` is -1 for the forward transform and 1 for the inverse; the
// inverse's 1 / N scale is left to the caller's store.
fn butterflies(sign: f32, thread: u32) {
  workgroupBarrier();
  for (var half = 1u; half < N; half <<= 1u) {
    for (var b = thread; b < N / 2u; b += THREADS) {
      let k = b & (half - 1u);
      let i0 = ((b - k) << 1u) + k;
      let i1 = i0 + half;
      let angle = sign * PI * f32(k) / f32(half);
      let w = vec2f(cos(angle), sin(angle));
      let a = line[i0];
      let c = line[i1];
      let wc = vec4f(complex_mul(w, c.xy), complex_mul(w, c.zw));
      line[i0] = a + wc;
      line[i1] = a - wc;
    }
    workgroupBarrier();
  }
}

// The image averaged over grid texel `t` of the image region: the mean of the pixels whose block it is (the blocks
// partition the image, so every pixel's light enters the grid once). Clamped like the tonemap's input, so one
// non-finite pixel can't spread over the whole spectrum.
fn downsample(t: vec2u) -> vec4f {
  let lo = t * fu.res / fu.region;
  let hi = max((t + 1u) * fu.res / fu.region, lo + 1u);
  var c = vec3f(0.);
  for (var y = lo.y; y < hi.y; y++) {
    for (var x = lo.x; x < hi.x; x++) {
      c += clamp(hdr[y * fu.res.x + x].rgb, vec3f(0.), vec3f(6e4));
    }
  }
  let n = hi - lo;
  return vec4f(c / f32(n.x * n.y), 0.);
}

@compute @workgroup_size(256, 1, 1)
fn rows_forward(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) thread: u32) {
  let y = group.x;
  for (var x = thread; x < N; x += THREADS) {
    var value = vec4f(0.);
    if (x < fu.region.x) { value = downsample(vec2u(x, y)); }
    line[slot(x)] = value;
  }
  butterflies(-1., thread);
  for (var x = thread; x < N; x += THREADS) { data[y * N + x] = line[x]; }
}

@compute @workgroup_size(256, 1, 1)
fn columns_forward(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) thread: u32) {
  let x = group.x;
  for (var y = thread; y < N; y += THREADS) {
    var value = vec4f(0.);
    if (y < fu.region.y) { value = data[y * N + x]; }
    line[slot(y)] = value;
  }
  butterflies(-1., thread);
  for (var y = thread; y < N; y += THREADS) { data[y * N + x] = line[y]; }
}

// The spectrum at (x, y) times the glare kernel's spectrum. The red and green channels share one complex FFT but
// have different kernels. Both kernels are real and symmetric, so with X the packed spectrum and X' = conj(X(-k)):
//   R(k) = (X + X') / 2,   G(k) = (X - X') / 2i
//   R K_r + i G K_g = X (K_r + K_g) / 2 + X' (K_r - K_g) / 2
fn times_glare(x: u32, y: u32) -> vec4f {
  let i = y * N + x;
  let s = spectrum[i];
  let sm = spectrum[((N - y) % N) * N + (N - x) % N];
  let conj_sm = vec2f(sm.x, -sm.y);
  let k = glare_kernel[i];
  let rg = s.xy * (k.r + k.g) * .5 + conj_sm * (k.r - k.g) * .5;
  return vec4f(rg, s.zw * k.b);
}

@compute @workgroup_size(256, 1, 1)
fn columns_inverse(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) thread: u32) {
  let x = group.x;
  for (var y = thread; y < N; y += THREADS) { line[slot(y)] = times_glare(x, y); }
  butterflies(1., thread);
  // only the image region's rows are transformed back
  for (var y = thread; y < fu.region.y; y += THREADS) { data[y * N + x] = line[y] * (1. / f32(N)); }
}

@compute @workgroup_size(256, 1, 1)
fn rows_inverse(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) thread: u32) {
  let y = group.x;
  for (var x = thread; x < N; x += THREADS) { line[slot(x)] = data[y * N + x]; }
  butterflies(1., thread);
  for (var x = thread; x < fu.region.x; x += THREADS) {
    // real parts: red and blue; imaginary part of the first: green
    let value = line[x] * (1. / f32(N));
    textureStore(dst, vec2u(x, y), vec4f(max(value.xyz, vec3f(0.)), 1.));
  }
}

fn tonemap(c: vec3f) -> vec3f { return 1. - exp(-max(c, vec3f(0.)) * fu.expo); }

@compute @workgroup_size(8, 8)
fn composite(@builtin(global_invocation_id) gid: vec3u) {
  if (any(gid.xy >= fu.res)) { return; }
  let uv = (vec2f(gid.xy) + .5) / vec2f(fu.res);
  let c = hdr[gid.y * fu.res.x + gid.x].rgb;
  let glare = textureSampleLevel(glare_tex, samp, uv, 0.).rgb;
  textureStore(dst, gid.xy, vec4f(tonemap(c * (1. - fu.intensity) + glare * fu.intensity), 1.));
}
