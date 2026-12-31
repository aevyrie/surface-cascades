//! The walking camera (setting cam=walk; the zoo starts with it): the eye of someone on foot, whom the scene's static
//! distance field stops at walls and carries over floors, stairs and kerbs. Moving objects don't.

use crate::snapper::SdfFn;
use bevy::math::{Vec2, Vec3};
use std::sync::{Arc, Mutex};

/// The loaded scene's field (sdf.rs), until the scene goes.
pub static FIELD: Mutex<Option<Arc<SdfFn>>> = Mutex::new(None);

/// the eye's height above the ground (m)
const EYE: f32 = 1.65;
/// the body: balls of this radius at these depths below the eye; under them are steps, which it climbs
const RADIUS: f32 = 0.25;
const BODY: [f32; 4] = [0.05, 0.45, 0.8, 1.1];
/// the longest stretch between two looks at the walls (m): under the radius, so none is jumped over
const STRIDE: f32 = 0.1;
/// where the search for the ground starts below the eye, and how far down it goes
const FROM: f32 = 1.1;
const DEEPEST: f32 = 60.0;
const GRAVITY: f32 = 9.8;
/// the start of a jump (m/s): 0.6 m high
const JUMP: f32 = 3.4;
/// how fast the eye follows the ground up a step (1/s)
const CLIMB: f32 = 14.0;

#[derive(Clone, Copy, Default)]
pub struct Walker {
    /// upward speed (m/s)
    rise: f32,
    /// neither falling nor climbing: nothing to do until the next step
    rests: bool,
}

impl Walker {
    /// The eye after `dt` seconds of walking at `v` (m/s, along x and z). Someone put down in the air stays there until
    /// they first move.
    pub fn step(&mut self, field: &SdfFn, eye: Vec3, v: Vec2, jump: bool, dt: f32) -> Vec3 {
        if v == Vec2::ZERO && !jump && self.rests {
            return eye;
        }
        let mut p = eye;
        let way = v * dt;
        let n = (way.length() / STRIDE).ceil().clamp(1.0, 64.0);
        for _ in 0..n as usize {
            p += Vec3::new(way.x, 0.0, way.y) / n;
            p = clear(field, p);
        }
        let Some(ground) = ground(field, p) else {
            // nothing below: over the scene's edge
            (self.rise, self.rests) = (0.0, true);
            return p;
        };
        let stand = ground + EYE;
        if jump && self.rise == 0.0 && p.y < stand + 0.05 {
            self.rise = JUMP;
        }
        if self.rise > 0.0 || p.y > stand + 1e-3 {
            self.rise -= GRAVITY * dt;
            p.y += self.rise * dt;
            if self.rise > 0.0 && field(p) < RADIUS {
                self.rise = 0.0; // the head meets a ceiling
            }
            if p.y <= stand && self.rise <= 0.0 {
                (p.y, self.rise) = (stand, 0.0);
            }
        } else {
            self.rise = 0.0;
            p.y = stand + (p.y - stand) * (-CLIMB * dt).exp();
            if stand - p.y < 1e-3 {
                p.y = stand;
            }
        }
        self.rests = self.rise == 0.0 && p.y == stand;
        p
    }

    /// Put down somewhere else.
    pub fn placed() -> Self {
        Self { rise: 0.0, rests: true }
    }
}

/// p moved sideways until the body is out of the walls, as far as a few steps bring it.
fn clear(field: &SdfFn, mut p: Vec3) -> Vec3 {
    for _ in 0..4 {
        let mut free = true;
        for h in BODY {
            let c = p - Vec3::Y * h;
            let d = field(c);
            if d < RADIUS {
                const E: f32 = 0.02;
                let g = [Vec3::X, Vec3::Z].map(|a| field(c + a * E) - field(c - a * E));
                let g = Vec2::from_array(g).normalize_or_zero();
                p += Vec3::new(g.x, 0.0, g.y) * (RADIUS - d);
                free &= RADIUS - d < 1e-3;
            }
        }
        if free {
            break;
        }
    }
    p
}

/// The height of the ground under the eye p.
fn ground(field: &SdfFn, p: Vec3) -> Option<f32> {
    let mut y = p.y - FROM;
    while y > p.y - DEEPEST {
        let d = field(Vec3::new(p.x, y, p.z));
        if d < 0.004 {
            return Some(y - d);
        }
        y -= d;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// a floor at 0, a wall whose face is at x = 2, a step of 0.2 m from z = 1 on, a ceiling at 3 m
    fn room(p: Vec3) -> f32 {
        let slab = |d: Vec3| d.max(Vec3::ZERO).length() + d.max_element().min(0.0);
        let step = slab(Vec3::new(-1e3, p.y - 0.2, 1.0 - p.z));
        p.y.min(2.0 - p.x).min(step).min(3.0 - p.y)
    }
    fn walk(from: Vec3, v: Vec2, jump: bool, s: f32) -> (Vec3, f32) {
        let (mut w, mut p, mut top) = (Walker::placed(), from, from.y);
        for i in 0..(s * 60.0) as usize {
            p = w.step(&room, p, v, jump && i == 0, 1.0 / 60.0);
            top = top.max(p.y);
        }
        (p, top)
    }

    #[test]
    fn walls_stop_and_steps_carry() {
        // through the wall at a run: it stops at the body's radius, and slides along it
        let (p, _) = walk(Vec3::new(0.0, EYE, -3.0), Vec2::new(12.0, 0.5), false, 2.0);
        assert!((p.x - (2.0 - RADIUS)).abs() < 0.02 && (p.z + 2.0).abs() < 0.05 && (p.y - EYE).abs() < 0.01, "{p}");
        // up the step
        let (p, _) = walk(Vec3::new(0.0, EYE, 0.0), Vec2::new(0.0, 1.5), false, 2.0);
        assert!((p.z - 3.0).abs() < 0.05 && (p.y - EYE - 0.2).abs() < 0.01, "{p}");
        // down it again, from the air
        let (p, _) = walk(Vec3::new(0.0, 2.4, 2.0), Vec2::new(0.0, -1.5), false, 2.0);
        assert!((p.y - EYE).abs() < 0.01, "{p}");
        // a jump comes back down
        let (p, top) = walk(Vec3::new(0.0, EYE, -3.0), Vec2::ZERO, true, 2.0);
        assert!((p.y - EYE).abs() < 1e-3 && top > EYE + 0.4, "{p} {top}");
        // someone put down in the air stays there while still
        assert_eq!(walk(Vec3::new(0.0, 2.4, -3.0), Vec2::ZERO, false, 1.0).0.y, 2.4);
    }
}
