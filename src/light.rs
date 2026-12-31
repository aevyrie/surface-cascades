//! The light a scene starts with: the settled irradiance of its coarsest probes, baked natively (`--bake-light`) and
//! sent beside the scene's fields (web/record.mjs). It is what the first frame's rays read at their hits, in place of
//! none; every probe is traced in that frame and from then on, so whatever was stored, the light settles to the same.
//!
//! It is kept per grid cell (spacing and cell, so any camera finds the cells it has), 7 bytes a probe: the integral of its radiance over directions (rgb9e5) and that integral's first
//! moment over its luminance, one for all channels (3 × i8). Finer probes start with what their parents have.

use bevy::math::{IVec3, Vec3};
use bevy::platform::collections::HashMap;

use crate::linker::ParentLink;
use crate::scenes::{Bounds, MeshSpec, ProbeConfig};
#[cfg(not(target_arch = "wasm32"))]
use crate::rings::RingSet;

/// The file of the light of this name, relative to the repository root.
pub fn path(name: &blake3::Hash) -> std::path::PathBuf {
    std::path::Path::new("assets").join(DIR).join(format!("{}.light", &name.to_hex()[..32]))
}

/// The irradiance data of a probe: the cosine irradiance and the L1 radiance (irradiance.wgsl), with the alphas the mark
/// (0), 0, and the merged radiance's cosine irradiance (2..4).
pub type ProbeData = [[f32; 4]; 5];
/// The same as the shaders keep it (common.wgsl pd_pack): with what was last shown beside each value.
pub type ProbeWords = [[u32; 4]; 5];

/// Shown as it is from the start.
pub fn words(d: &ProbeData) -> ProbeWords {
    let half = |v: f32| half::f16::from_f32(v.clamp(-65504.0, 65504.0)).to_bits() as u32;
    let two = |a: f32, b: f32| half(a) | half(b) << 16;
    std::array::from_fn(|i| {
        let [r, g, b, a] = d[i];
        [two(r, g), two(b, r), two(g, b), match i { 0 => a.to_bits(), 1 => 0, _ => two(a, a) }]
    })
}

/// The new values of the shaders' words.
#[cfg(not(target_arch = "wasm32"))]
fn values(w: &ProbeWords) -> ProbeData {
    let half = |v: u32| half::f16::from_bits(v as u16).to_f32();
    std::array::from_fn(|i| {
        let [a, b, _, c] = w[i];
        [half(a), half(a >> 16), half(b), match i { 0 => f32::from_bits(c), 1 => 0.0, _ => half(c) }]
    })
}
/// the version of the file's layout and of the light the solver makes: a new one where the settled light changes
const LIGHT: &str = "start light 1";
/// where the files are, relative to the asset root (assets/)
pub const DIR: &str = "scenes/light";
const LUM: Vec3 = Vec3::new(0.2126, 0.7152, 0.0722);

/// per spacing (its bits) and cell the 7 bytes; first moment 0x80: a buried probe
#[derive(Default, Debug, PartialEq)]
pub struct Light(HashMap<(u32, IVec3), [u8; 7]>);

impl Light {
    /// The file's name: a hash of what the light is made from. `file`: the glTF file, which holds the geometry, the
    /// materials, the lights, the sky, the movers and the probe volumes.
    pub fn name(file: &blake3::Hash, m: &MeshSpec, p: &ProbeConfig, b: &Bounds) -> blake3::Hash {
        let some = |v: Option<f32>| v.unwrap_or(-1.0);
        let probes = [p.s0, p.levels as f32, some(p.l0), p.offset, some(p.max_ray), m.scale, m.emissive_scale];
        let part = blake3::hash(m.gltf_scene.unwrap_or("").as_bytes());
        let of = crate::stored::Name::new(LIGHT).hash(file).hash(&part).f32s(&probes);
        of.f32s(&[m.offset, b.min, b.size].map(|v| v.to_array()).concat()).finish()
    }

    /// The light of the file `b`, if it is the one of this name.
    pub fn read(name: &blake3::Hash, b: &[u8]) -> Option<Self> {
        let b = b.strip_prefix(&name.as_bytes()[..16])?;
        let mut words = b.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap()));
        let mut at = 4usize;
        let mut out = Self::default();
        for _ in 0..words.next()? {
            let [s, dx, dy, n] = [words.next()?, words.next()?, words.next()?, words.next().filter(|&n| n > 0)?];
            at += 16;
            // (the levels' bytes are padded to whole words)
            let len = (n as usize).checked_mul(11)?.next_multiple_of(4);
            let p = b.get(at..at.checked_add(len)?)?;
            at += len;
            words.nth(len / 4 - 1);
            let n = n as usize;
            let mut i = 0u32;
            for k in 0..n {
                i = i.wrapping_add(u32::from_le_bytes(std::array::from_fn(|c| p[c * n + k])));
                let cell = IVec3::new((i % dx.max(1)) as i32, (i / dx.max(1) % dy.max(1)) as i32, (i / (dx.max(1) * dy.max(1)).max(1)) as i32);
                out.0.insert((s, cell), std::array::from_fn(|c| p[(4 + c) * n + k]));
            }
        }
        (at == b.len()).then_some(out)
    }

    /// How far `other` is from this light (MAX_OFF); a cell that only one of them has counts whole.
    #[cfg(not(target_arch = "wasm32"))]
    fn off(&self, other: &Self) -> f32 {
        let at = |l: &Self, k: &(u32, IVec3)| l.0.get(k).map_or(0.0, lum);
        let cells: std::collections::HashSet<_> = self.0.keys().chain(other.0.keys()).collect();
        let (d, sum) = cells.iter().fold((0.0, 0.0), |(d, s), &k| (d + (at(self, k) - at(other, k)).abs(), s + at(self, k)));
        d / sum.max(1e-9)
    }

    /// The file: 16 bytes of its name, the number of spacings, and per spacing it, the extent of its cells in x and y,
    /// their number, and byte by byte the steps between their indices and their light.
    pub fn write(&self, name: &blake3::Hash) -> Vec<u8> {
        let mut levels = std::collections::BTreeMap::<u32, Vec<(IVec3, [u8; 7])>>::new();
        self.0.iter().for_each(|(&(s, a), &v)| levels.entry(s).or_default().push((a, v)));
        let mut out = name.as_bytes()[..16].to_vec();
        out.extend((levels.len() as u32).to_le_bytes());
        for (s, mut cells) in levels {
            cells.sort_unstable_by_key(|(a, _)| (a.z, a.y, a.x));
            let d = cells.iter().fold(IVec3::ZERO, |d, c| d.max(c.0 + 1));
            let index = |a: IVec3| (a.x + d.x * (a.y + d.y * a.z)) as u32;
            let mut last = 0;
            let steps: Vec<[u8; 4]> = cells.iter().map(|c| (index(c.0) - std::mem::replace(&mut last, index(c.0))).to_le_bytes()).collect();
            [s, d.x as u32, d.y as u32, cells.len() as u32].iter().for_each(|w| out.extend(w.to_le_bytes()));
            (0..4).for_each(|b| out.extend(steps.iter().map(|w| w[b])));
            (0..7).for_each(|b| out.extend(cells.iter().map(|c| c.1[b])));
            // (the head is a whole number of words)
            out.resize(out.len().next_multiple_of(4), 0);
        }
        out
    }
}

/// A scene's stored light while its first probes are placed: what each starts with.
pub struct Start {
    light: Light,
    /// per entry and slot what its probe started with, as stored; then 1 (0: nothing)
    data: Vec<Vec<[u8; 8]>>,
}

impl Start {
    /// `caps`: the slots of each entry.
    pub fn new(light: Light, caps: impl Iterator<Item = usize>) -> Self {
        Self { light, data: caps.map(|n| vec![[0; 8]; n]).collect() }
    }

    /// What the probe of normal n that slot k of entry e took in starts with: the light stored for its cell a at spacing
    /// s, else its parents' (`up`: their entry, whose probes have theirs). None: nothing.
    pub fn probe(&mut self, (e, k): (usize, usize), s: f32, a: IVec3, n: Vec3, up: Option<(usize, &ParentLink)>) -> Option<ProbeData> {
        let v = self.light.0.get(&(s.to_bits(), a)).copied().or_else(|| {
            let (up, l) = up?;
            let (mut sh, mut sum) = ([Vec3::ZERO; 4], 0.0);
            for (&i, &w) in l.idx.iter().zip(&l.w) {
                let Some([v @ .., 1]) = usize::try_from(i).ok().map(|i| self.data[up][i]) else { continue };
                if let Some(p) = unpack(&v) {
                    (0..4).for_each(|c| sh[c] += w * p[c]);
                    sum += w;
                }
            }
            (sum > 0.0).then(|| pack(sh.map(|v| v / sum), false))
        });
        let Some(v) = v else {
            self.data[e][k] = [0; 8];
            return None;
        };
        self.data[e][k][..7].copy_from_slice(&v);
        self.data[e][k][7] = 1;
        Some(unpack(&v).map_or([[0.0, 0.0, 0.0, 1.0], [0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4]], |sh| data(sh, n)))
    }
}

/// A probe's data from its L1 radiance about normal n.
fn data(sh: [Vec3; 4], n: Vec3) -> ProbeData {
    // (lookup.wgsl sh_eval)
    let e = (0.25 * (sh[0] + sh[1] * n.x + sh[2] * n.y + sh[3] * n.z)).max(Vec3::ZERO);
    [e.extend(0.0), sh[0].extend(0.0), sh[1].extend(e.x), sh[2].extend(e.y), sh[3].extend(e.z)].map(|v| v.to_array())
}

/// The L1 radiance (its integral, and that times the direction in x, y and z) of 7 bytes; None: a buried probe.
fn unpack(v: &[u8; 7]) -> Option<[Vec3; 4]> {
    let w = u32::from_le_bytes([v[0], v[1], v[2], v[3]]);
    let sum = Vec3::new((w & 511) as f32, (w >> 9 & 511) as f32, (w >> 18 & 511) as f32) * 2f32.powi((w >> 27) as i32 - 24);
    let dir = |i: usize| sum * (v[i] as i8 as f32 / 127.0);
    (v[4] != 0x80).then(|| [sum, dir(4), dir(5), dir(6)])
}

/// The luminance of a probe's integral; 0: a buried one.
#[cfg(not(target_arch = "wasm32"))]
fn lum(v: &[u8; 7]) -> f32 {
    unpack(v).map_or(0.0, |sh| sh[0].dot(LUM))
}

fn pack(sh: [Vec3; 4], buried: bool) -> [u8; 7] {
    let sum = sh[0].max(Vec3::ZERO);
    let e = (sum.max_element().max(1e-9).log2().floor() as i32 + 1).clamp(-15, 16);
    let q = (sum * 2f32.powi(9 - e)).round().min(Vec3::splat(511.0)).as_uvec3();
    let w = (q.x | q.y << 9 | q.z << 18 | ((e + 15) as u32) << 27).to_le_bytes();
    let l = sum.dot(LUM).max(1e-9);
    let d = [1, 2, 3].map(|i| if buried { 0x80 } else { (sh[i].dot(LUM) / l * 127.0).round().clamp(-127.0, 127.0) as i8 as u8 });
    [w[0], w[1], w[2], w[3], d[0], d[1], d[2]]
}

/// The spacings stored, coarsest first: as many as have together this many probes around the camera.
#[cfg(not(target_arch = "wasm32"))]
const STORED: usize = 12_000;

/// `--check-light` fails where the stored light is further than this from what the renderer makes: the sum of the cells'
/// differences in luminance over the sum of their luminance.
#[cfg(not(target_arch = "wasm32"))]
const MAX_OFF: f32 = 0.03;

/// `--bake-light`: writes the light of the coarsest probes as it is after a number of frames; `--check-light`: compares it
/// with the file.
#[cfg(not(target_arch = "wasm32"))]
pub struct Bake {
    pub path: std::path::PathBuf,
    pub name: blake3::Hash,
    pub check: bool,
    /// after this many frames
    pub frames: u32,
    /// (level, slot, spacing, cell) of each probe
    pub probes: Vec<(usize, usize, u32, IVec3)>,
}

#[cfg(not(target_arch = "wasm32"))]
impl Bake {
    pub fn new(path: std::path::PathBuf, name: blake3::Hash, check: bool, frames: u32, rings: &RingSet) -> Self {
        let mut spacings = std::collections::BTreeMap::<std::cmp::Reverse<u32>, Vec<_>>::new();
        for (l, po) in rings.pools.iter().enumerate() {
            for (k, (e, a)) in (0..po.cap()).filter_map(|k| Some((k, po.cell(k)?))) {
                let s = rings.entries[e].s.to_bits();
                spacings.entry(std::cmp::Reverse(s)).or_default().push((l, k, s, a));
            }
        }
        let mut n = 0;
        let some = spacings.into_values().take_while(|v| {
            n += v.iter().map(|p| p.3).collect::<std::collections::HashSet<_>>().len();
            n <= STORED
        });
        Self { path, name, check, frames, probes: some.flatten().collect() }
    }

    /// Writes the file, or compares with it: `data` holds every probe's, level l's from `base(l)`. False: the file is
    /// not of this light.
    pub fn done(&self, data: &[ProbeWords], base: impl Fn(usize) -> usize) -> bool {
        let mut l = Light::default();
        for &(level, k, s, a) in &self.probes {
            let p = values(&data[base(level) + k]);
            let v = pack([1, 2, 3, 4].map(|i| Vec3::from_slice(&p[i])), p[0][3] > 0.5);
            // of the stacks that have the cell, some don't keep its probe up to date, or without the light from nearby (a
            // parent only): what is missing makes it darker
            let had = l.0.entry((s, a)).or_insert(v);
            if lum(&v) > lum(had) {
                *had = v;
            }
        }
        let path = self.path.display();
        if self.check {
            let stored = std::fs::read(&self.path).ok().and_then(|b| Light::read(&self.name, &b));
            let off = stored.as_ref().map(|s| l.off(s));
            match off {
                Some(off) => println!("CHECK-LIGHT {path}: {:.1} % off", 100.0 * off),
                None => println!("CHECK-LIGHT {path}: none stored for the scene as it is"),
            }
            return off.is_some_and(|o| o <= MAX_OFF);
        }
        let b = l.write(&self.name);
        std::fs::create_dir_all(self.path.parent().unwrap()).unwrap();
        std::fs::write(&self.path, &b).unwrap_or_else(|e| panic!("{path}: {e}"));
        println!("BAKE-LIGHT {path}: {} probes of {} cells, {} bytes", self.probes.len(), l.0.len(), b.len());
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn probe(e: f32, d: Vec3) -> [u8; 7] {
        let sum = Vec3::new(e, 0.5 * e, 0.1 * e);
        pack([sum, sum * d.x, sum * d.y, sum * d.z], false)
    }

    #[test]
    fn file() {
        let mut l = Light::default();
        for (i, a) in [IVec3::new(3, 0, 0), IVec3::new(0, 2, 1), IVec3::new(700, 1, 9), IVec3::ZERO].into_iter().enumerate() {
            l.0.insert((1f32.to_bits(), a), probe(0.01 * 9f32.powi(i as i32), Vec3::new(0.3, -0.2, 0.9)));
            l.0.insert((2f32.to_bits(), a), probe(0.0, Vec3::ZERO));
        }
        let (name, other) = (blake3::hash(b"a"), blake3::hash(b"b"));
        let b = l.write(&name);
        let read = Light::read(&name, &b).unwrap();
        assert_eq!(read, l);
        assert_eq!(l.off(&read), 0.0);
        l.0.insert((1f32.to_bits(), IVec3::ZERO), probe(0.5 * 7.29, Vec3::X));
        assert!(l.off(&read) > 0.4, "{}", l.off(&read));
        assert_eq!(Light::read(&other, &b), None, "of another name");
        assert_eq!(Light::read(&name, &b[..b.len() - 1]), None, "cut short");
        assert_eq!(Light::read(&name, &[]), None);
    }

    #[test]
    fn shader_words() {
        let d = data([Vec3::new(3.0, 2.0, 1.0), Vec3::X, -0.5 * Vec3::Y, 0.25 * Vec3::Z], Vec3::Y);
        for (a, b) in d.iter().flatten().zip(values(&words(&d)).iter().flatten()) {
            assert!((a - b).abs() <= 1e-3 * a.abs(), "{a} {b}");
        }
        // (the old value beside the new is the same)
        assert_eq!(words(&d)[1][1] >> 16, words(&d)[1][0] & 0xffff);
    }

    /// Whatever changes in the scene, its light has another name.
    #[test]
    fn names() {
        let m = MeshSpec { path: "a.glb", gltf_scene: None, scale: 1.0, offset: Vec3::ZERO, outside: &[], emissive_scale: 1.0, clip_voxel: None, copies: &[] };
        let (f, p, b) = (blake3::hash(b"a glb"), ProbeConfig::default(), Bounds { min: Vec3::ZERO, size: Vec3::ONE });
        let names = [
            Light::name(&f, &m, &p, &b),
            Light::name(&blake3::hash(b"a glc"), &m, &p, &b),
            Light::name(&f, &MeshSpec { gltf_scene: Some("b"), ..m.clone() }, &p, &b),
            Light::name(&f, &MeshSpec { scale: 2.0, ..m.clone() }, &p, &b),
            Light::name(&f, &MeshSpec { offset: Vec3::X, ..m.clone() }, &p, &b),
            Light::name(&f, &MeshSpec { emissive_scale: 2.0, ..m.clone() }, &p, &b),
            Light::name(&f, &m, &ProbeConfig { s0: 0.125, ..p }, &b),
            Light::name(&f, &m, &ProbeConfig { levels: 4, ..p }, &b),
            Light::name(&f, &m, &ProbeConfig { l0: Some(0.1), ..p }, &b),
            Light::name(&f, &m, &ProbeConfig { offset: 0.01, ..p }, &b),
            Light::name(&f, &m, &ProbeConfig { max_ray: Some(9.0), ..p }, &b),
            Light::name(&f, &m, &p, &Bounds { size: Vec3::X, ..b }),
        ];
        assert_eq!(names.iter().collect::<std::collections::HashSet<_>>().len(), names.len());
        assert_eq!(names[0], Light::name(&f, &MeshSpec { path: "moved.glb", ..m }, &p, &b));
    }

    /// A probe starts with its cell's light, else with its parents' that have any and are not buried.
    #[test]
    fn starts() {
        let (a, b) = (probe(4.0, Vec3::new(0.5, -0.25, 0.75)), pack([Vec3::ONE; 4], true));
        let light = Light([((2f32.to_bits(), IVec3::X), a), ((2f32.to_bits(), IVec3::Y), b)].into_iter().collect());
        let mut s = Start::new(light, [1, 3].into_iter());
        let n = Vec3::new(0.6, 0.0, 0.8);
        let up = s.probe((1, 0), 2.0, IVec3::X, n, None).unwrap();
        assert_eq!(s.probe((1, 1), 2.0, IVec3::Y, n, None).unwrap()[0], [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(s.probe((1, 2), 2.0, IVec3::Z, n, None), None);
        for (x, y) in [up[1][0], up[1][1], up[1][2], up[2][3]].iter().zip([4.0, 2.0, 0.4, 0.25 * 4.0 * 1.9]) {
            assert!((x - y).abs() < 0.03, "{up:?}");
        }
        let link = |idx: [i32; 3]| ParentLink { idx: std::array::from_fn(|i| idx.get(i).copied().unwrap_or(-1)), w: [0.25; 8] };
        assert_eq!(s.probe((0, 0), 1.0, IVec3::X, n, Some((1, &link([0, 1, 2])))), Some(up));
        assert_eq!(s.probe((0, 0), 1.0, IVec3::X, n, Some((1, &link([-1, 1, 2])))), None);
    }
}
