//! The table of lights behind the materials in the probes' buffer: each a record of four vec4s (hit.wgsl `emitter`) in
//! the world's frame. It holds the small glowing solids (scenes/emitters.rs). A light keeps its number, its place in
//! the table, and its record is written again when it changes.

use crate::scenes::emitters::Emitter;
use crate::scenes::{Pose, Scene, SceneTime};
use bevy::math::Vec3;

/// A light's record: its centre and its material, whose emission it gives off; its two longer half axes, with its patches
/// along each; its third half axis and the share of its box's surface its own has (0: no light).
pub type Record = [[f32; 4]; 4];

const NONE: Record = [[0.0; 4]; 4];

/// `at`: where the object it is part of is, if it is part of one.
fn record(e: &Emitter, at: Option<Pose>) -> Record {
    let p = at.unwrap_or(Pose::at(Vec3::ZERO, true));
    if !p.on {
        return NONE;
    }
    let [u, v, w] = e.axes.map(|a| p.rot * a);
    [(p.pos + p.rot * e.c).extend(e.mat as f32), u.extend(e.cuts[0]), v.extend(e.cuts[1]), w.extend(e.fill)].map(|r| r.to_array())
}

/// The table as the CPU keeps it.
#[derive(Clone)]
pub struct Table {
    /// each with the pose of the object it is part of
    lights: Vec<(Emitter, Option<fn(&SceneTime) -> Pose>)>,
    /// what the GPU holds
    sent: Vec<Record>,
}

impl Table {
    pub fn new(scene: &Scene) -> Self {
        let lights: Vec<_> = scene.emitters.iter().map(|e| (e.clone(), e.mover.map(|m| scene.movers[m].pose))).collect();
        Self { sent: vec![NONE; lights.len()], lights }
    }

    pub fn len(&self) -> usize {
        self.lights.len()
    }

    /// Those that stand still: centre and radius.
    pub fn still(&self) -> Vec<[f32; 4]> {
        self.lights.iter().filter(|s| s.1.is_none()).map(|(e, _)| e.c.extend(e.radius()).to_array()).collect()
    }

    /// The records that the GPU's buffer starts with.
    pub fn sent(&self) -> &[[f32; 4]] {
        self.sent.as_flattened()
    }

    /// The records that changed by time t, each with its number.
    pub fn update(&mut self, t: &SceneTime) -> Vec<(usize, Record)> {
        let new = self.lights.iter().map(|(e, pose)| record(e, pose.map(|p| p(t))));
        let mut changed = vec![];
        for (i, (r, old)) in new.zip(&mut self.sent).enumerate() {
            if r != *old {
                *old = r;
                changed.push((i, r));
            }
        }
        changed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::math::Mat3;

    /// A solid follows its object, and only what moves is sent again.
    #[test]
    fn what_moves_is_sent_again() {
        let e = Emitter { c: Vec3::X, axes: [Vec3::X * 0.3, Vec3::Y * 0.2, Vec3::Z * 0.1], mat: 7, cuts: [2.0, 1.0], fill: 1.0, mover: Some(0) };
        let door: fn(&SceneTime) -> Pose = |t| Pose { pos: Vec3::Y * t.time_ms as f32, rot: Mat3::from_cols(Vec3::Y, -Vec3::X, Vec3::Z), on: t.light_on };
        let mut t = Table { lights: vec![(Emitter { mover: None, ..e.clone() }, None), (e, Some(door))], sent: vec![NONE; 2] };
        let at = |ms: f64, on: bool| SceneTime { time_ms: ms, light_on: on, poses: vec![], joints: vec![] };
        assert_eq!(t.still().len(), 1);
        assert_eq!(t.update(&at(0.0, true)).len(), 2);
        assert!(t.update(&at(0.0, true)).is_empty());
        let moved = t.update(&at(2.0, true));
        assert_eq!(moved, [(1, [[0.0, 3.0, 0.0, 7.0], [0.0, 0.3, 0.0, 2.0], [-0.2, 0.0, 0.0, 1.0], [0.0, 0.0, 0.1, 1.0]])]);
        assert_eq!(t.update(&at(2.0, false)), [(1, NONE)]);
    }
}
