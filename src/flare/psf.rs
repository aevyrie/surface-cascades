//! The lens's point spread function (PSF) and the glare kernel built from it, as in bevy_lens_flare's `psf.rs`.
//!
//! Everything here runs on the CPU when the settings change, never per frame. The result is the frequency-domain
//! kernel the GPU multiplies the image's spectrum by.
//!
//! The PSF is Fraunhofer diffraction at the aperture: the far field of the pupil is its Fourier transform, and the
//! intensity is its squared magnitude (Goodman, *Introduction to Fourier Optics*, ch. 4). One monochrome pattern is
//! computed at a reference wavelength; the pattern at another wavelength is the same pattern scaled by `λ / λ₀`, so
//! the spectral PSF is a weighted sum of rescaled copies (Ritschel et al. 2009, *Temporal Glare*). The weights are the
//! CIE 1931 colour matching functions converted to linear sRGB, so white light keeps its colour.

use std::f32::consts::{PI, TAU};

/// The wavelength the monochrome pattern is computed at, in nanometres.
const REFERENCE_WAVELENGTH: f32 = 550.0;

/// The shape of the lens's aperture: the iris and anything in front of it that blocks light.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aperture {
    /// The number of iris blades. Fewer than 3 gives a round aperture.
    pub blades: u32,
    /// Rotation of the iris, in radians.
    pub rotation: f32,
    /// How curved the blades are, from 0 (straight edges: a regular polygon) to 1 (a circle).
    pub roundness: f32,
    /// How much dust and how many scratches are on the front element, from 0 (clean) to 1. They scatter a little
    /// light into fine streaks and a faint haze around sources.
    pub dust: f32,
}

impl Default for Aperture {
    fn default() -> Self {
        Self { blades: 3, rotation: 0.0, roundness: 0.1, dust: 0.2 }
    }
}

impl Aperture {
    /// The radius of the aperture's edge at polar angle `theta`, for an aperture of radius 1 at its corners.
    fn edge_radius(&self, theta: f32) -> f32 {
        if self.blades < 3 {
            return 1.0;
        }
        let n = self.blades as f32;
        let sector = TAU / n;
        // distance from the centre to a straight edge, at this angle within the edge's sector
        let local = (theta - self.rotation).rem_euclid(sector) - sector * 0.5;
        let polygon = (PI / n).cos() / local.cos();
        polygon + (1.0 - polygon) * self.roundness.clamp(0.0, 1.0)
    }

    /// Transmission of the aperture at `(x, y)`, for an aperture of radius 1, without dust.
    fn transmits(&self, x: f32, y: f32) -> bool {
        (x * x + y * y).sqrt() <= self.edge_radius(y.atan2(x))
    }
}

/// A small deterministic random number generator (SplitMix64), so the dust pattern is the same every run.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// Opaque specks and thin scratches on the front element, in aperture units (radius 1).
struct Dust {
    specks: Vec<(f32, f32, f32)>,
    scratches: Vec<(f32, f32, f32, f32, f32)>,
}

impl Dust {
    fn new(amount: f32) -> Self {
        let amount = amount.clamp(0.0, 1.0);
        let mut rng = Rng(0x5EED);
        let speck_count = (amount * 160.0) as usize;
        let scratch_count = (amount * 10.0) as usize;
        let specks = (0..speck_count)
            .map(|_| {
                let r = rng.next().sqrt();
                let a = rng.next() * TAU;
                (r * a.cos(), r * a.sin(), 0.004 + 0.02 * rng.next() * rng.next())
            })
            .collect();
        let scratches = (0..scratch_count)
            .map(|_| {
                let (x, y) = (rng.next() * 2.0 - 1.0, rng.next() * 2.0 - 1.0);
                let a = rng.next() * PI;
                let half_length = 0.1 + 0.4 * rng.next();
                (x, y, a.cos(), a.sin(), half_length)
            })
            .collect();
        Self { specks, scratches }
    }

    /// Whether `(x, y)` is blocked by dust. `width` is the scratch width.
    fn blocks(&self, x: f32, y: f32, width: f32) -> bool {
        self.specks.iter().any(|&(sx, sy, r)| (x - sx).powi(2) + (y - sy).powi(2) < r * r)
            || self.scratches.iter().any(|&(sx, sy, dx, dy, half_length)| {
                let (px, py) = (x - sx, y - sy);
                let along = px * dx + py * dy;
                let across = -px * dy + py * dx;
                along.abs() < half_length && across.abs() < width
            })
    }
}

#[derive(Clone, Copy, Default)]
struct Complex {
    re: f32,
    im: f32,
}

impl Complex {
    fn mul(self, o: Self) -> Self {
        Self { re: self.re * o.re - self.im * o.im, im: self.re * o.im + self.im * o.re }
    }
}

/// In-place forward FFT (`X_k = Σ x_j e^{-2πi jk/n}`) of a power-of-two length: radix-2 Cooley-Tukey after a
/// bit-reversed permutation. `twiddles[k] = e^{-2πi k/n}` for k < n/2.
fn fft(line: &mut [Complex], twiddles: &[Complex]) {
    let n = line.len();
    let bits = n.trailing_zeros();
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - bits);
        if j > i {
            line.swap(i, j);
        }
    }
    let mut half = 1;
    while half < n {
        let step = n / (2 * half);
        for start in (0..n).step_by(2 * half) {
            for k in 0..half {
                let w = twiddles[k * step];
                let (a, c) = (line[start + k], line[start + k + half].mul(w));
                line[start + k] = Complex { re: a.re + c.re, im: a.im + c.im };
                line[start + k + half] = Complex { re: a.re - c.re, im: a.im - c.im };
            }
        }
        half *= 2;
    }
}

/// A square complex image, stored row by row.
struct Grid {
    size: usize,
    data: Vec<Complex>,
}

impl Grid {
    fn new(size: usize) -> Self {
        Self { size, data: vec![Complex::default(); size * size] }
    }

    /// In-place 2D forward FFT: every row, then every column.
    fn fft(&mut self) {
        let n = self.size;
        let twiddles: Vec<Complex> = (0..n / 2)
            .map(|k| {
                let a = -std::f64::consts::TAU * k as f64 / n as f64;
                Complex { re: a.cos() as f32, im: a.sin() as f32 }
            })
            .collect();
        for row in self.data.chunks_mut(n) {
            fft(row, &twiddles);
        }
        let mut column = vec![Complex::default(); n];
        for x in 0..n {
            for y in 0..n {
                column[y] = self.data[y * n + x];
            }
            fft(&mut column, &twiddles);
            for y in 0..n {
                self.data[y * n + x] = column[y];
            }
        }
    }
}

/// Signed distance from `i` to the origin of a wrapped (periodic) axis of length `n`.
fn wrapped(i: usize, n: usize) -> f32 {
    if i < n / 2 { i as f32 } else { i as f32 - n as f32 }
}

/// Bilinear lookup in a wrapped real image, at signed coordinates.
fn sample_wrapped(image: &[f32], n: usize, x: f32, y: f32) -> f32 {
    let half = (n / 2) as f32;
    if x.abs() >= half - 1.0 || y.abs() >= half - 1.0 {
        return 0.0;
    }
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let at = |dx: f32, dy: f32| {
        let xi = (x0 + dx).rem_euclid(n as f32) as usize;
        let yi = (y0 + dy).rem_euclid(n as f32) as usize;
        image[yi * n + xi]
    };
    let top = at(0.0, 0.0) * (1.0 - fx) + at(1.0, 0.0) * fx;
    let bottom = at(0.0, 1.0) * (1.0 - fx) + at(1.0, 1.0) * fx;
    top * (1.0 - fy) + bottom * fy
}

/// CIE 1931 2° colour matching functions, from the multi-lobe Gaussian fit of Wyman, Sloan and Shirley, *Simple
/// Analytic Approximations to the CIE XYZ Color Matching Functions* (JCGT 2013).
fn cie_xyz(wavelength: f32) -> [f32; 3] {
    let g = |x: f32, mu: f32, s1: f32, s2: f32| {
        let t = (x - mu) / if x < mu { s1 } else { s2 };
        (-0.5 * t * t).exp()
    };
    let l = wavelength;
    [
        1.056 * g(l, 599.8, 37.9, 31.0) + 0.362 * g(l, 442.0, 16.0, 26.7) - 0.065 * g(l, 501.1, 20.4, 26.2),
        0.821 * g(l, 568.8, 46.9, 40.5) + 0.286 * g(l, 530.9, 16.3, 31.1),
        1.217 * g(l, 437.0, 11.8, 36.0) + 0.681 * g(l, 459.0, 26.0, 13.8),
    ]
}

/// The linear sRGB weight of each wavelength, from an equal-energy spectrum.
fn wavelength_rgb(wavelength: f32) -> [f32; 3] {
    let [x, y, z] = cie_xyz(wavelength);
    [
        (3.2406 * x - 1.5372 * y - 0.4986 * z).max(0.0),
        (-0.9689 * x + 1.8758 * y + 0.0415 * z).max(0.0),
        (0.0557 * x - 0.2040 * y + 1.0570 * z).max(0.0),
    ]
}

/// Settings that determine the glare kernel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlareSettings {
    pub aperture: Aperture,
    /// The radius of the diffraction pattern's central disk at 550 nm, in texels of the FFT grid. Larger values make
    /// the starburst larger.
    pub airy_radius: f32,
    /// The fraction of the glare that is a smooth halo rather than diffraction.
    pub halo: f32,
    /// The halo's falloff exponent: its intensity drops as `1 / r^halo_falloff` far from the source.
    pub halo_falloff: f32,
}

/// The radius of the diffraction pattern's central disk, in texels of an `n` by `n` grid, for a requested radius. The
/// pupil fills at most half the grid, so its far field is sampled without aliasing, which sets a minimum of 2.44
/// texels. The first dark ring of a circular aperture is at 1.22 n / diameter texels.
pub fn effective_airy_radius(airy_radius: f32, n: usize) -> f32 {
    let diameter = (1.22 * n as f32 / airy_radius.max(1.0)).min(n as f32 * 0.5);
    1.22 * n as f32 / diameter
}

/// The glare kernel's spectrum for an `n` by `n` FFT grid: one `[r, g, b, 0]` per frequency. Each channel's PSF has
/// unit energy and is symmetric about its centre, so its spectrum is real with value 1 at frequency zero.
pub fn glare_kernel(settings: &GlareSettings, n: usize) -> Vec<[f32; 4]> {
    let diameter = 1.22 * n as f32 / effective_airy_radius(settings.airy_radius, n);
    let radius = diameter * 0.5;
    let dust = Dust::new(settings.aperture.dust);
    let scratch_width = 0.0015 + 1.0 / radius;
    let mut pupil = Grid::new(n);
    const SUBSAMPLES: usize = 4;
    for y in 0..n {
        let py = wrapped(y, n);
        if py.abs() > radius + 1.0 {
            continue;
        }
        for x in 0..n {
            let px = wrapped(x, n);
            if px.abs() > radius + 1.0 {
                continue;
            }
            let mut covered = 0;
            for sy in 0..SUBSAMPLES {
                for sx in 0..SUBSAMPLES {
                    let u = (px + (sx as f32 + 0.5) / SUBSAMPLES as f32 - 0.5) / radius;
                    let v = (py + (sy as f32 + 0.5) / SUBSAMPLES as f32 - 0.5) / radius;
                    if settings.aperture.transmits(u, v) && !dust.blocks(u, v, scratch_width) {
                        covered += 1;
                    }
                }
            }
            pupil.data[y * n + x].re = covered as f32 / (SUBSAMPLES * SUBSAMPLES) as f32;
        }
    }
    pupil.fft();
    let mono: Vec<f32> = pupil.data.iter().map(|c| c.re * c.re + c.im * c.im).collect();

    // Sum copies of the pattern scaled to each wavelength.
    let mut psf = vec![[0.0f32; 3]; n * n];
    for i in 0..16 {
        let wavelength = 400.0 + 20.0 * i as f32 + 10.0;
        let weight = wavelength_rgb(wavelength);
        // At a longer wavelength the pattern is larger: the value at `x` is the reference pattern's value at
        // `x * λ₀ / λ`. The factor `s²` keeps each copy's energy equal.
        let s = REFERENCE_WAVELENGTH / wavelength;
        for y in 0..n {
            let py = wrapped(y, n) * s;
            for x in 0..n {
                let value = sample_wrapped(&mono, n, wrapped(x, n) * s, py) * s * s;
                let texel = &mut psf[y * n + x];
                for c in 0..3 {
                    texel[c] += value * weight[c];
                }
            }
        }
    }

    // Normalise each channel to unit energy, then mix in the halo, which is also unit energy, and fade both out
    // before they would wrap around the grid.
    let window = |r: f32| {
        let t = ((r / (n as f32 * 0.5) - 0.8) / 0.2).clamp(0.0, 1.0);
        1.0 - t * t * (3.0 - 2.0 * t)
    };
    let halo_core = settings.airy_radius.max(1.0);
    let halo_at = |r: f32| (1.0 + (r / halo_core).powi(2)).powf(-0.5 * settings.halo_falloff);
    let radius_at = |i: usize| (wrapped(i % n, n).powi(2) + wrapped(i / n, n).powi(2)).sqrt();
    let mut sums = [0.0f64; 3];
    let mut halo_sum = 0.0f64;
    for (i, texel) in psf.iter_mut().enumerate() {
        let r = radius_at(i);
        let w = window(r);
        for c in 0..3 {
            texel[c] *= w;
            sums[c] += texel[c] as f64;
        }
        halo_sum += (halo_at(r) * w) as f64;
    }
    let halo = settings.halo.clamp(0.0, 1.0);
    for (i, texel) in psf.iter_mut().enumerate() {
        let r = radius_at(i);
        let h = halo_at(r) * window(r) / halo_sum as f32;
        for c in 0..3 {
            texel[c] = (1.0 - halo) * texel[c] / sums[c] as f32 + halo * h;
        }
    }

    // The spectra of R and G are taken in one complex FFT, and B in another.
    let mut rg = Grid::new(n);
    let mut b = Grid::new(n);
    for (i, texel) in psf.iter().enumerate() {
        rg.data[i] = Complex { re: texel[0], im: texel[1] };
        b.data[i] = Complex { re: texel[2], im: 0.0 };
    }
    rg.fft();
    b.fft();
    (0..n * n)
        .map(|i| {
            // Separate the two real signals: X(k) = R(k) + i G(k), and R, G are real-valued spectra because the PSF
            // is symmetric: R = Re (X + X') / 2, G = Re (X - X') / 2i with X' = conj(X(-k)).
            let (ky, kx) = (i / n, i % n);
            let (x, xm) = (rg.data[i], rg.data[((n - ky) % n) * n + (n - kx) % n]);
            [(x.re + xm.re) * 0.5, (x.im + xm.im) * 0.5, b.data[i].re, 0.0]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The spectrum at frequency zero is the PSF's total energy, which is 1 per channel.
    #[test]
    fn glare_kernel_conserves_energy() {
        let settings = GlareSettings {
            aperture: Aperture { blades: 6, rotation: 0.0, roundness: 0.2, dust: 0.3 },
            airy_radius: 2.0,
            halo: 0.3,
            halo_falloff: 2.5,
        };
        let k = glare_kernel(&settings, 128);
        for c in 0..3 {
            assert!((k[0][c] - 1.0).abs() < 1e-3, "{:?}", k[0]);
        }
    }

    /// The FFT matches the DFT's definition.
    #[test]
    fn fft_matches_dft() {
        let n = 16;
        let x: Vec<Complex> = (0..n).map(|i| Complex { re: (i as f32 * 0.7).sin(), im: (i as f32 * 0.3).cos() }).collect();
        let twiddles: Vec<Complex> = (0..n / 2)
            .map(|k| {
                let a = -TAU * k as f32 / n as f32;
                Complex { re: a.cos(), im: a.sin() }
            })
            .collect();
        let mut y = x.clone();
        fft(&mut y, &twiddles);
        for k in 0..n {
            let mut s = Complex::default();
            for (j, v) in x.iter().enumerate() {
                let a = -TAU * (j * k) as f32 / n as f32;
                let p = v.mul(Complex { re: a.cos(), im: a.sin() });
                s.re += p.re;
                s.im += p.im;
            }
            assert!((s.re - y[k].re).abs() < 1e-3 && (s.im - y[k].im).abs() < 1e-3);
        }
    }
}
