//! Eight rays at a time against a moving object's bounds (`Lod::mark_moved`). wasm runs the vector code, four rays to a
//! step; every other target the scalar code, which its compiler vectorises. Both take the same operations in the same
//! order, so their answers are equal to the bit (tools/ray8_check.sh runs both in one wasm).

/// eight directions' x, y and z
pub type Rays = [[f32; 8]; 3];

/// A moving object from a ray origin: its bounding sphere and its box, and the interval [start, end] along the rays.
pub struct Bounds {
    /// the sphere's centre from the origin, its radius squared
    pub v: [f32; 3],
    pub rr2: f32,
    /// the origin from the box's centre along the box's axes `ax`; its half extents
    pub o: [f32; 3],
    pub he: [f32; 3],
    pub ax: [[f32; 3]; 3],
    pub start: f32,
    pub end: f32,
}

/// Of the runs at the set bits of `of`, those with a ray that meets the sphere and the box within the interval.
pub fn meeting(of: u64, runs: &[Rays], b: &Bounds) -> u64 {
    #[cfg(target_arch = "wasm32")]
    return vector::meeting(of, runs, b);
    #[cfg(not(target_arch = "wasm32"))]
    scalar::meeting(of, runs, b)
}

#[cfg(any(not(target_arch = "wasm32"), ray8_check))]
mod scalar {
    use super::{Bounds, Rays};

    // (as f32x4_pmin and f32x4_pmax: `a` where either is no number)
    fn min(a: f32, b: f32) -> f32 {
        if b < a { b } else { a }
    }
    fn max(a: f32, b: f32) -> f32 {
        if a < b { b } else { a }
    }

    pub fn meeting(mut of: u64, runs: &[Rays], b: &Bounds) -> u64 {
        let mut out = 0;
        while of != 0 {
            let i = of.trailing_zeros();
            of &= of - 1;
            out |= (meets(&runs[i as usize], b) as u64) << i;
        }
        out
    }

    fn meets([x, y, z]: &Rays, b: &Bounds) -> bool {
        let dot = |w: [f32; 3], a: [f32; 3]| w[0] * a[0] + w[1] * a[1] + w[2] * a[2];
        let mut ball = 0;
        for i in 0..8 {
            // the ray's point nearest to the centre, from the centre
            let w = [x[i], y[i], z[i]];
            let t = min(max(dot(w, b.v), b.start), b.end);
            let p = [b.v[0] - w[0] * t, b.v[1] - w[1] * t, b.v[2] - w[2] * t];
            ball |= ((dot(p, p) < b.rr2) as u32) << i;
        }
        if ball == 0 {
            return false;
        }
        let mut slabs = 0;
        for i in 0..8 {
            let w = [x[i], y[i], z[i]];
            let (mut t0, mut t1) = (b.start, b.end);
            for a in 0..3 {
                // (along the slab: infinities of one sign outside it, of both inside)
                let inv = 1.0 / dot(w, b.ax[a]);
                let (ta, tb) = ((-b.he[a] - b.o[a]) * inv, (b.he[a] - b.o[a]) * inv);
                t0 = max(t0, min(ta, tb));
                t1 = min(t1, max(ta, tb));
            }
            slabs |= ((t0 <= t1) as u32) << i;
        }
        ball & slabs != 0
    }
}

#[cfg(target_arch = "wasm32")]
mod vector {
    use super::{Bounds, Rays};
    use core::arch::wasm32::*;

    #[target_feature(enable = "simd128")]
    pub fn meeting(mut of: u64, runs: &[Rays], b: &Bounds) -> u64 {
        let v = splat(b.v);
        let ax = [splat(b.ax[0]), splat(b.ax[1]), splat(b.ax[2])];
        let (o, he) = (b.o, b.he);
        // the slabs' two faces from the origin
        let lo = splat([-he[0] - o[0], -he[1] - o[1], -he[2] - o[2]]);
        let hi = splat([he[0] - o[0], he[1] - o[1], he[2] - o[2]]);
        let (rr2, start, end) = (f32x4_splat(b.rr2), f32x4_splat(b.start), f32x4_splat(b.end));
        let mut out = 0;
        while of != 0 {
            let i = of.trailing_zeros();
            of &= of - 1;
            let r = &runs[i as usize];
            for h in [0, 4] {
                let w = [four(&r[0], h), four(&r[1], h), four(&r[2], h)];
                let t = f32x4_pmin(f32x4_pmax(dot(w, v), start), end);
                let p = [f32x4_sub(v[0], f32x4_mul(w[0], t)), f32x4_sub(v[1], f32x4_mul(w[1], t)), f32x4_sub(v[2], f32x4_mul(w[2], t))];
                let ball = f32x4_lt(dot(p, p), rr2);
                if !v128_any_true(ball) {
                    continue;
                }
                let (mut t0, mut t1) = (start, end);
                for a in 0..3 {
                    let inv = f32x4_div(f32x4_splat(1.0), dot(w, ax[a]));
                    let (ta, tb) = (f32x4_mul(lo[a], inv), f32x4_mul(hi[a], inv));
                    t0 = f32x4_pmax(t0, f32x4_pmin(ta, tb));
                    t1 = f32x4_pmin(t1, f32x4_pmax(ta, tb));
                }
                if v128_any_true(v128_and(ball, f32x4_le(t0, t1))) {
                    out |= 1 << i;
                    break;
                }
            }
        }
        out
    }

    #[inline]
    #[target_feature(enable = "simd128")]
    fn splat(a: [f32; 3]) -> [v128; 3] {
        [f32x4_splat(a[0]), f32x4_splat(a[1]), f32x4_splat(a[2])]
    }

    /// four of eight, from the h-th
    #[inline]
    #[target_feature(enable = "simd128")]
    fn four(c: &[f32; 8], h: usize) -> v128 {
        let (at, _) = c[h..].split_first_chunk::<4>().unwrap();
        // SAFETY: `at` holds 16 readable bytes; the load needs no alignment
        unsafe { v128_load(at.as_ptr().cast()) }
    }

    #[inline]
    #[target_feature(enable = "simd128")]
    fn dot(w: [v128; 3], a: [v128; 3]) -> v128 {
        f32x4_add(f32x4_add(f32x4_mul(w[0], a[0]), f32x4_mul(w[1], a[1])), f32x4_mul(w[2], a[2]))
    }
}

/// Runs of `n` random cases for which the vector and the scalar code differ, and the runs that met an object.
#[cfg(ray8_check)]
pub fn differing(n: u32) -> (u32, u32) {
    let mut seed = 7u32;
    let mut rnd = move || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 / (1 << 23) as f32 - 1.0
    };
    let (mut differ, mut met) = (0, 0);
    for c in 0..n {
        let mut runs = [[[0.0f32; 8]; 3]; 64];
        for r in &mut runs {
            let (x, y, z) = (rnd(), rnd(), rnd());
            for i in 0..8 {
                // (some along the axes: slabs met at infinity)
                let w = if (c + i as u32) % 5 == 0 { [0.0, 0.0, 1.0] } else { [x + 0.1 * rnd(), y + 0.1 * rnd(), z + 0.1 * rnd()] };
                let l = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt().max(1e-6);
                for a in 0..3 {
                    r[a][i] = w[a] / l;
                }
            }
        }
        let he = [rnd().abs() + 0.01, rnd().abs() + 0.01, rnd().abs() + 0.01];
        let v = [4.0 * rnd(), 4.0 * rnd(), 4.0 * rnd()];
        let (s, k) = if c % 3 == 0 { (0.0, 1.0) } else { rnd().sin_cos() };
        let ax = [[k, s, 0.0], [-s, k, 0.0], [0.0, 0.0, 1.0]];
        // (some on a slab's face)
        let mut o = ax.map(|a| -(v[0] * a[0] + v[1] * a[1] + v[2] * a[2]));
        if c % 7 == 0 {
            o[0] = he[0];
        }
        let start = 2.0 * rnd().abs();
        let b = Bounds { v, rr2: he[0] * he[0] + he[1] * he[1] + he[2] * he[2], o, he, ax, start, end: 2.0 * start + 1.0 };
        let of = if c % 2 == 0 { u64::MAX } else { 0x8421_1248_0ff0_c003 };
        let (a, z) = (scalar::meeting(of, &runs, &b), vector::meeting(of, &runs, &b));
        differ += (a ^ z).count_ones();
        met += a.count_ones();
    }
    (differ, met)
}
