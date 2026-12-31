//! Glowing balls shot from the camera (viewer.rs `Controls::shoot`), up to MAX_ORBS at a time. They fall, bounce off the
//! scene's static distance field and are gone after LIFE seconds. In the frame each is one more sphere light (`Slots`), so
//! what it lights and what throws shadows from it is as with the scene's own; `OrbPass` draws the balls themselves
//! (shaders/orb.wgsl) into the view pass's samples, with their motion for TAA and the motion blur. Reflections don't show
//! them, and they pass through each other and through moving objects.

use crate::gpu_util::*;
use crate::scenes::{SphereLight, MAX_LIGHTS};
use crate::snapper::SdfFn;
use bevy::math::{UVec2, Vec2, Vec3};
use bytemuck::{Pod, Zeroable};

/// in flight at once: another shot takes the place of the oldest
pub const MAX_ORBS: usize = 4;
/// meters, seconds
const RADIUS: f32 = 0.08;
const LIFE: f32 = 5.0;
/// it shrinks away over the last of them
const FADE: f32 = 0.5;
const SPEED: f32 = 7.0;
const GRAVITY: f32 = 9.8;
/// the shares of the speed that a bounce keeps, away from the surface and along it
const BOUNCE: f32 = 0.65;
const SLIDE: f32 = 0.92;
/// A ball's luminance in units of the scene's exposure: at 1 m, a surface of albedo 0.5 is about half as bright as white.
const GLOW: f32 = 144.0;
/// The shots' colours, in turn, each far from the one before; scaled to the same luminance.
const COLS: [Vec3; 5] = [Vec3::new(1.0, 0.59, 0.25), Vec3::new(0.12, 0.4, 1.0), Vec3::new(1.0, 0.12, 0.3), Vec3::new(0.15, 1.0, 0.35), Vec3::new(0.7, 0.2, 1.0)];
const LUMA: Vec3 = Vec3::new(0.2126, 0.7152, 0.0722);

/// A ball in flight.
#[derive(Clone, Copy)]
pub struct Orb {
    /// which shot it is
    id: u32,
    pos: Vec3,
    v: Vec3,
    age: f32,
    col: Vec3,
}

/// The balls that a frame shows, oldest first.
pub type Shot = [Option<Shown>; MAX_ORBS];

/// A ball as a frame shows it.
#[derive(Clone, Copy, Debug)]
pub struct Shown {
    id: u32,
    pub light: SphereLight,
}

impl Orb {
    /// Shot from the eye along `fw`; `expo`: the scene's exposure.
    pub fn shoot(id: u32, eye: Vec3, fw: Vec3, up: Vec3, expo: f32) -> Self {
        let c = COLS[id.wrapping_sub(1) as usize % COLS.len()];
        Self { id, pos: eye + 0.3 * fw - 0.1 * up, v: SPEED * fw + up, age: 0.0, col: c * (GLOW / (c.dot(LUMA) * expo.max(1e-3))) }
    }

    /// `dt` seconds on; None: it is gone. `field`: the static scene's distance field, while there is one.
    pub fn step(mut self, field: Option<&SdfFn>, dt: f32) -> Option<Self> {
        self.age += dt;
        if self.age >= LIFE {
            return None;
        }
        // (no step longer than half the ball: it can't pass a wall)
        let n = ((self.v.length() + GRAVITY * dt) * dt / (0.5 * RADIUS)).ceil().clamp(1.0, 64.0);
        for _ in 0..n as usize {
            self.v.y -= GRAVITY * dt / n;
            self.pos += self.v * dt / n;
            let Some(field) = field else { continue };
            let d = field(self.pos);
            if d < RADIUS {
                const E: f32 = 0.01;
                let up = Vec3::from_array([Vec3::X, Vec3::Y, Vec3::Z].map(|a| field(self.pos + a * E) - field(self.pos - a * E))).normalize_or(Vec3::Y);
                self.pos += up * (RADIUS - d);
                let into = self.v.dot(up);
                if into < 0.0 {
                    self.v = (self.v - up * into) * SLIDE - up * into * BOUNCE;
                }
            }
        }
        Some(self)
    }

    pub fn shown(&self) -> Shown {
        let r = RADIUS * ((LIFE - self.age) / FADE).clamp(0.0, 1.0);
        Shown { id: self.id, light: SphereLight { pos: self.pos, r, col: self.col } }
    }
}

/// The balls among the frame's lights: each in a slot of its own while one is free, else for its whole flight in that of
/// the light that gives least at the eye when it is shot.
#[derive(Default)]
pub struct Slots(Vec<(u32, usize)>);

impl Slots {
    pub fn light(&mut self, spheres: &mut Vec<SphereLight>, orbs: &Shot, eye: Vec3) {
        let own = spheres.len().min(MAX_LIGHTS);
        self.0.retain(|t| orbs.iter().flatten().any(|o| o.id == t.0));
        // (a ball keeps the slot it took even once one is free: the light it stands for comes back when it is gone)
        for o in orbs.iter().flatten() {
            if let Some(t) = self.0.iter().find(|t| t.0 == o.id && t.1 < own) {
                spheres[t.1] = o.light;
            } else if spheres.len() < MAX_LIGHTS {
                spheres.push(o.light);
            } else {
                let at_eye = |l: &SphereLight| l.col.dot(LUMA) * l.r * l.r / l.pos.distance_squared(eye).max(l.r * l.r).max(1e-6);
                let free = (0..own).filter(|i| self.0.iter().all(|t| t.1 != *i));
                if let Some(i) = free.min_by(|&a, &b| at_eye(&spheres[a]).total_cmp(&at_eye(&spheres[b]))) {
                    self.0.push((o.id, i));
                    spheres[i] = o.light;
                }
            }
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct OrbU {
    /// eye (w: tan_h), rt, up, fw: this frame's and the last one's
    cam: [[f32; 4]; 4],
    prev: [[f32; 4]; 4],
    /// w: radius
    pos: [f32; 4],
    /// where it was in the last frame
    last: [f32; 4],
    col: [f32; 4],
    res: [f32; 2],
    jit: [f32; 2],
}

/// between two balls' uniforms (WebGPU's least alignment of a dynamic offset)
const STRIDE: usize = 256;

pub struct OrbPass {
    l: wgpu::BindGroupLayout,
    pipe: Pipe<wgpu::RenderPipeline>,
    u: wgpu::Buffer,
    /// (the samples, the G-buffer's motion, its distances bound)
    target: Option<(wgpu::TextureView, wgpu::TextureView, wgpu::BindGroup)>,
    /// the last frame's camera, and the balls in it and where they were
    last: Option<([[f32; 4]; 4], Vec<(u32, Vec3)>)>,
    /// the parts of the image to draw this frame, farthest ball first
    at: Vec<Option<[u32; 4]>>,
}

impl OrbPass {
    pub fn new(device: &wgpu::Device) -> Self {
        let visibility = wgpu::ShaderStages::FRAGMENT;
        let l = layout(
            device,
            "orb",
            &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: wgpu::BufferSize::new(size_of::<OrbU>() as u64) }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
            ],
        );
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("orb"), bind_group_layouts: &[Some(&l)], immediate_size: 0 });
        let pipe = Pipe::lazy(device, "orb", || format!("{}\n{}", src("camera.wgsl"), src("orb.wgsl")), move |device, module| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("orb"),
                layout: Some(&pl),
                vertex: wgpu::VertexState { module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState { module, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::TextureFormat::Rgba16Float.into()), Some(crate::raster::GBUF_FORMATS[3].into())] }),
                multiview_mask: None,
                cache: None,
            })
        });
        Self { l, pipe, u: uniform_init(device, "orb u", &[[0u8; STRIDE]; MAX_ORBS]), target: None, last: None, at: vec![] }
    }

    /// Whether its pipeline has compiled; starts it if nothing has.
    pub fn ready(&self) -> bool {
        self.pipe.get().is_some()
    }

    /// `raw`: the view pass's samples; `dist`, `motion`: the G-buffer's.
    pub fn set_target(&mut self, device: &wgpu::Device, raw: &wgpu::TextureView, dist: &wgpu::TextureView, motion: &wgpu::TextureView) {
        let bg = bind_group(device, "orb", &self.l, &[wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &self.u, offset: 0, size: wgpu::BufferSize::new(size_of::<OrbU>() as u64) }), wgpu::BindingResource::TextureView(dist)]);
        self.target = Some((raw.clone(), motion.clone(), bg));
    }

    /// `jit`: the samples' offset from the pixel centres (taa.rs).
    pub fn prepare(&mut self, uploads: &mut Uploads, f: &crate::state::FrameState, jit: Vec2) {
        self.at.clear();
        // (the G-buffer tells what is in front of them)
        let mut orbs: Vec<Shown> = f.orbs.iter().flatten().copied().filter(|_| f.primary == 2 && f.debug == 0 && f.view == 0).collect();
        if orbs.is_empty() {
            self.last = None;
            return;
        }
        orbs.sort_by(|a, b| b.light.pos.distance_squared(f.eye).total_cmp(&a.light.pos.distance_squared(f.eye)));
        let cam = [f.eye.extend(f.tan_h), f.rt.extend(0.0), f.up.extend(0.0), f.fw.extend(0.0)].map(|v| v.to_array());
        let (prev, were) = self.last.replace((cam, orbs.iter().map(|o| (o.id, o.light.pos)).collect())).unwrap_or((cam, vec![]));
        for (i, o) in orbs.iter().enumerate() {
            let last = were.iter().find(|w| w.0 == o.id).map_or(o.light.pos, |w| w.1);
            let u = OrbU {
                cam,
                prev,
                pos: o.light.pos.extend(o.light.r).to_array(),
                last: last.extend(0.0).to_array(),
                col: o.light.col.extend(0.0).to_array(),
                res: f.res.as_vec2().to_array(),
                jit: jit.to_array(),
            };
            uploads.write_buffer(&self.u, (i * STRIDE) as u64, bytemuck::bytes_of(&u));
            self.at.push(bounds(o.light.pos, o.light.r, f));
        }
    }

    pub fn encode(&self, enc: &mut wgpu::CommandEncoder, timer: &mut crate::perf::GpuTimer) {
        let Some((raw, motion, bg)) = &self.target else { return };
        if self.at.iter().all(|a| a.is_none()) {
            return;
        }
        let Some(pipe) = self.pipe.get() else { return };
        let to = |view| Some(wgpu::RenderPassColorAttachment { view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store } });
        serial_barrier(enc);
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("orb"),
            color_attachments: &[to(raw), to(motion)],
            depth_stencil_attachment: None,
            timestamp_writes: timer.render_writes("orb"),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipe);
        for (i, at) in self.at.iter().enumerate() {
            let Some([x, y, w, h]) = *at else { continue };
            pass.set_scissor_rect(x, y, w, h);
            pass.set_bind_group(0, bg, &[(i * STRIDE) as u32]);
            pass.draw(0..3, 0..1);
        }
    }
}

/// The pixels (x, y, width, height) that a ball can cover: those of the box around it, square to the camera.
fn bounds(pos: Vec3, r: f32, f: &crate::state::FrameState) -> Option<[u32; 4]> {
    let res = f.res.as_vec2();
    let d = pos - f.eye;
    let (x, y, z) = (d.dot(f.rt), d.dot(f.up), d.dot(f.fw));
    if z + r <= 0.0 || r <= 0.0 {
        return None;
    }
    let (mut lo, mut hi) = (Vec2::ZERO, res);
    if z - r > 0.01 {
        let k = 0.5 * res.y / f.tan_h;
        let at = |s: f32, z: f32| 0.5 * res + Vec2::new(x + s * r, -y + s * r) * k / z;
        // (two pixels more: the samples lie off the pixel centres)
        lo = (at(-1.0, z - r).min(at(-1.0, z + r)) - 2.0).clamp(Vec2::ZERO, res);
        hi = (at(1.0, z - r).max(at(1.0, z + r)) + 2.0).clamp(Vec2::ZERO, res);
    }
    let (lo, hi): (UVec2, UVec2) = (lo.floor().as_uvec2(), hi.ceil().as_uvec2());
    (hi.x > lo.x && hi.y > lo.y).then(|| [lo.x, lo.y, hi.x - lo.x, hi.y - lo.y])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// In a closed room it stays inside, bounces lower each time, and is gone after LIFE.
    #[test]
    fn it_bounces_and_goes() {
        let room = |p: Vec3| (Vec3::new(2.0, 1.5, 2.0) - (p - Vec3::Y * 1.5).abs()).min_element();
        let mut o = Orb::shoot(1, Vec3::new(0.0, 1.6, 0.0), Vec3::new(0.6, 0.0, 0.8), Vec3::Y, 1.0);
        let (mut n, mut late) = (0, 0f32);
        while let Some(next) = o.step(Some(&room), 1.0 / 60.0) {
            o = next;
            n += 1;
            assert!(room(o.pos) > 0.9 * RADIUS, "frame {n} at {}", o.pos);
            if n > 200 {
                late = late.max(o.pos.y);
            }
        }
        assert!((299..=301).contains(&n), "{n} frames");
        assert!(late < 0.8, "still {late} m high");
    }

    /// Each takes a free slot, or for its whole flight that of the light that gives least where it was shot; the lights
    /// come back when it is gone.
    #[test]
    fn they_take_the_weakest_slots() {
        let lamp = |x: f32| SphereLight { pos: Vec3::X * x, r: 0.1, col: Vec3::ONE };
        let shot = |ids: &[u32]| -> Shot { std::array::from_fn(|i| ids.get(i).map(|&id| Orb::shoot(id, Vec3::Y * id as f32, Vec3::Z, Vec3::Y, 1.0).shown())) };
        let with = |slots: &mut Slots, lamps: &[SphereLight], ids: &[u32], eye: Vec3| {
            let mut l = lamps.to_vec();
            slots.light(&mut l, &shot(ids), eye);
            l.iter().map(|l| if l.pos.z > 0.0 { l.pos.y.round() as i32 } else { -1 }).collect::<Vec<_>>()
        };
        let mut s = Slots::default();
        assert_eq!(with(&mut s, &[lamp(1.0)], &[5, 6], Vec3::ZERO), [-1, 5, 6]);
        // (the farthest from the start is number 2, then number 1)
        let all: Vec<_> = (0..MAX_LIGHTS).map(|i| lamp(1.0 + ((i + 5) % MAX_LIGHTS) as f32)).collect();
        assert_eq!(with(&mut s, &all, &[7], Vec3::ZERO), [-1, -1, 7, -1, -1, -1, -1, -1]);
        assert_eq!(with(&mut s, &all, &[7, 8], Vec3::ZERO), [-1, 8, 7, -1, -1, -1, -1, -1]);
        assert_eq!(with(&mut s, &all, &[7, 8], Vec3::X * 20.0), [-1, 8, 7, -1, -1, -1, -1, -1]);
        assert_eq!(with(&mut s, &all, &[8], Vec3::ZERO), [-1, 8, -1, -1, -1, -1, -1, -1]);
        assert_eq!(with(&mut s, &all, &[], Vec3::ZERO), [-1; MAX_LIGHTS]);
    }
}
