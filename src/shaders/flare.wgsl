// Lens glare by FFT convolution of the view's linear radiance (flare.rs), as in bevy_lens_flare.
//
// The grid is N x N with the image region (averaged down from the hdr buffer) in its top left corner; the rest is
// zero, which keeps the circular convolution from wrapping light around the screen's edges. Red and green are packed
// into one complex number (R + iG), blue into another (B + 0i), so one complex FFT transforms all three channels.
// Every frame:
// 1. `rows_forward`: each row of the image region is averaged down and transformed along x. Rows below the region
//    are zero and never stored: the result is N columns of H = N / 2 values, stored column by column.
// 2. `columns_glare`: each workgroup takes a column of frequencies kx and its mirror column -kx, transforms both
//    along y, multiplies them by the glare kernel's spectrum (separating red from green needs the spectrum at -k,
//    which is in the mirror column), transforms both back and stores the image region's rows.
// 3. `rows_inverse`: each row of the image region is transformed back along x and written to the glare texture.
// 4. `composite`: each pixel keeps `1 - intensity` of its light and gets the glare (bilinear from the region) added,
//    then is tonemapped into the displayed image. `intensity` is the glare's share of the light, set from the lens's
//    diffraction (flare.rs glare_fraction).
//
// Each FFT is held in workgroup memory, transformed with radix-2 Cooley-Tukey butterflies after a bit-reversed load,
// one thread per butterfly. The downsample, the multiply and the copy into the texture are done in the FFT passes'
// loads and stores, the spectrum never leaves workgroup memory, and every pass reads its input contiguously (the
// transposes are in the stores).

const N: u32 = 256u;      // flare.rs sets N
const LOG2_N: u32 = 8u;   // flare.rs sets LOG2_N
// threads per workgroup: one per butterfly
const H: u32 = N / 2u;
const PI: f32 = 3.141592653589793;

struct FU { region: vec2u, res: vec2u, intensity: f32, expo: f32, _p0: f32, _p1: f32 }
@group(0) @binding(0) var<uniform> fu: FU;
@group(0) @binding(1) var<storage, read> hdr: array<vec4f>;
// rows_forward: the row transforms, column-major (kx * H + y); columns_glare: the column results, row-major
// (y * N + kx)
@group(0) @binding(2) var<storage, read_write> data: array<vec4f>;
// the previous pass's `data`
@group(0) @binding(3) var<storage, read> src: array<vec4f>;
// the glare kernel's spectrum, columns 0 ..= N / 2 (kx * N + ky; the rest follow from K(-k) = K(k)): real, one
// half float per channel, (r, g) and (b, 0)
@group(0) @binding(4) var<storage, read> glare_kernel: array<vec2u>;
@group(0) @binding(5) var glare_tex: texture_2d<f32>;
@group(0) @binding(6) var samp: sampler;
// rows_inverse: the glare texture; composite: the displayed image
@group(0) @binding(7) var dst: texture_storage_2d<rgba16float, write>;

var<workgroup> line: array<vec4f, N>;
// columns_glare's mirror column
var<workgroup> mirror: array<vec4f, N>;

fn complex_mul(a: vec2f, b: vec2f) -> vec2f {
  return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// The bit-reversed position of element `i`.
fn slot(i: u32) -> u32 { return reverseBits(i) >> (32u - LOG2_N); }

// Butterfly `b` of the stage that combines halves of length `half`: its two positions and its twiddle factor. `sign`
// is -1 for the forward transform and 1 for the inverse; the inverse's 1 / N scale is left to the caller's store.
fn butterfly(b: u32, half: u32, sign: f32) -> vec4f {
  let k = b & (half - 1u);
  let i0 = ((b - k) << 1u) + k;
  let angle = sign * PI * f32(k) / f32(half);
  return vec4f(f32(i0), f32(i0 + half), cos(angle), sin(angle));
}

fn twiddled(w: vec2f, c: vec4f) -> vec4f { return vec4f(complex_mul(w, c.xy), complex_mul(w, c.zw)); }

// Transforms `line`, loaded in bit-reversed order.
fn butterflies(sign: f32, b: u32) {
  workgroupBarrier();
  for (var half = 1u; half < N; half <<= 1u) {
    let f = butterfly(b, half, sign);
    let i0 = u32(f.x); let i1 = u32(f.y);
    let a = line[i0];
    let c = twiddled(f.zw, line[i1]);
    line[i0] = a + c;
    line[i1] = a - c;
    workgroupBarrier();
  }
}

// Transforms `line` and `mirror` together.
fn butterflies2(sign: f32, b: u32) {
  workgroupBarrier();
  for (var half = 1u; half < N; half <<= 1u) {
    let f = butterfly(b, half, sign);
    let i0 = u32(f.x); let i1 = u32(f.y);
    let a = line[i0];
    let c = twiddled(f.zw, line[i1]);
    line[i0] = a + c;
    line[i1] = a - c;
    let am = mirror[i0];
    let cm = twiddled(f.zw, mirror[i1]);
    mirror[i0] = am + cm;
    mirror[i1] = am - cm;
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

@compute @workgroup_size(H, 1, 1)
fn rows_forward(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) t: u32) {
  let y = group.x;
  for (var x = t; x < N; x += H) {
    var value = vec4f(0.);
    if (x < fu.region.x) { value = downsample(vec2u(x, y)); }
    line[slot(x)] = value;
  }
  butterflies(-1., t);
  for (var k = t; k < N; k += H) { data[k * H + y] = line[k]; }
}

// Spectrum `s` at k times the glare kernel's spectrum `k`, with `sm` the spectrum at -k. The red and green channels
// share one complex FFT but have different kernels. Both kernels are real and symmetric, so with X the packed
// spectrum and X' = conj(X(-k)):
//   R(k) = (X + X') / 2,   G(k) = (X - X') / 2i
//   R K_r + i G K_g = X (K_r + K_g) / 2 + X' (K_r - K_g) / 2
fn kernel_at(i: u32) -> vec4f {
  let p = glare_kernel[i];
  return vec4f(unpack2x16float(p.x), unpack2x16float(p.y));
}

fn times_glare(s: vec4f, sm: vec4f, k: vec4f) -> vec4f {
  let conj_sm = vec2f(sm.x, -sm.y);
  let rg = s.xy * (k.r + k.g) * .5 + conj_sm * (k.r - k.g) * .5;
  return vec4f(rg, s.zw * k.b);
}

// Workgroups 0 ..= N / 2: column a and its mirror column b = -a (columns 0 and N / 2 are their own mirrors).
@compute @workgroup_size(H, 1, 1)
fn columns_glare(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) t: u32) {
  let a = group.x;
  let b = (N - a) % N;
  for (var y = t; y < N; y += H) {
    var va = vec4f(0.);
    var vb = vec4f(0.);
    if (y < fu.region.y) { va = src[a * H + y]; vb = src[b * H + y]; }
    line[slot(y)] = va;
    mirror[slot(y)] = vb;
  }
  butterflies2(-1., t);
  // each thread multiplies frequencies t and t + H of both columns: (a, k) mirrors (b, -k), so column b's kernel is
  // column a's read at -k
  let k0 = t;
  let k1 = t + H;
  let m0 = (N - k0) % N;
  let m1 = N - k1;
  let pa0 = times_glare(line[k0], mirror[m0], kernel_at(a * N + k0));
  let pa1 = times_glare(line[k1], mirror[m1], kernel_at(a * N + k1));
  let pb0 = times_glare(mirror[k0], line[m0], kernel_at(a * N + m0));
  let pb1 = times_glare(mirror[k1], line[m1], kernel_at(a * N + m1));
  workgroupBarrier();
  line[slot(k0)] = pa0;
  line[slot(k1)] = pa1;
  mirror[slot(k0)] = pb0;
  mirror[slot(k1)] = pb1;
  butterflies2(1., t);
  // only the image region's rows are transformed back
  for (var y = t; y < fu.region.y; y += H) {
    data[y * N + a] = line[y] * (1. / f32(N));
    if (b != a) { data[y * N + b] = mirror[y] * (1. / f32(N)); }
  }
}

@compute @workgroup_size(H, 1, 1)
fn rows_inverse(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) t: u32) {
  let y = group.x;
  for (var k = t; k < N; k += H) { line[slot(k)] = src[y * N + k]; }
  butterflies(1., t);
  for (var x = t; x < fu.region.x; x += H) {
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
