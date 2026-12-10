//! Shared animation for the GI showcase scene (gi_showcase.rs: cove, reflector and leak rooms).
//!
//! Animation runs from the scene time like every other scene, so the global controls apply:
//! - `light` (L key, "Moving objects / lights" in the web panel): off holds the scene at its rest pose
//!   (phase 0: neutral light, reflector at 0°, door open);
//! - `freeze` / `--freeze-time ms` (Z key, "Freeze time" in the panel): pause, or pick a phase.
//!
//! Two scene settings, from the command line / page URL at startup and live afterwards (viewer::apply_setting
//! keys `giSpeed`, `giColor`; the web panel's GI showcase row):
//! - `--gi-speed f` / `?giSpeed=f`: animation speed multiplier (default 1);
//! - `--gi-color cycle|white|red|blue` / `?giColor=...`: light colour; `cycle` steps white → red → white → blue
//!   (4 s each, 1.5 s blends). Default: `cycle` for the cove lights, `white` for the sun.

use bevy::math::{vec3, Vec3};
use std::sync::{Mutex, OnceLock};

use super::SceneTime;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GiColor {
    Default,
    Cycle,
    Fixed(usize),
}

#[derive(Clone, Copy)]
pub struct GiAnim {
    pub speed: f64,
    pub color: GiColor,
    /// phase continuity across speed changes: phase = phase0 + (t - t0) * speed
    t0_ms: f64,
    phase0: f64,
    /// a speed change waits for the next phase_s call (which knows the time) to rebase
    pending_speed: Option<f64>,
}

pub fn parse_color(v: &str) -> Option<GiColor> {
    Some(match v {
        "cycle" => GiColor::Cycle,
        "white" | "neutral" => GiColor::Fixed(0),
        "red" => GiColor::Fixed(1),
        "blue" => GiColor::Fixed(3),
        "default" => GiColor::Default,
        _ => return None,
    })
}

fn state() -> &'static Mutex<GiAnim> {
    static A: OnceLock<Mutex<GiAnim>> = OnceLock::new();
    A.get_or_init(|| {
        let args = crate::cli_args();
        let val = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
        let speed = val("--gi-speed").and_then(|v| v.parse::<f64>().ok()).unwrap_or(1.0).clamp(0.0, 20.0);
        let color = val("--gi-color").and_then(|v| parse_color(&v)).unwrap_or(GiColor::Default);
        Mutex::new(GiAnim { speed, color, t0_ms: 0.0, phase0: 0.0, pending_speed: None })
    })
}

pub fn anim() -> GiAnim {
    *state().lock().unwrap()
}

/// Live setting (viewer::apply_setting "giSpeed"); takes effect without a jump in the animation.
pub fn set_speed(s: f64) {
    state().lock().unwrap().pending_speed = Some(s.clamp(0.0, 20.0));
}

/// Current colour setting by its URL name (UI snapshot).
pub fn color_name() -> &'static str {
    match anim().color {
        GiColor::Default => "default",
        GiColor::Cycle => "cycle",
        GiColor::Fixed(1) => "red",
        GiColor::Fixed(3) => "blue",
        GiColor::Fixed(_) => "white",
    }
}

/// Live setting (viewer::apply_setting "giColor"): cycle | white | red | blue | default. False if unknown.
pub fn set_color(v: &str) -> bool {
    match parse_color(v) {
        Some(c) => {
            state().lock().unwrap().color = c;
            true
        }
        None => false,
    }
}

/// Animation phase in seconds (0 when `light` is off).
pub fn phase_s(t: &SceneTime) -> f64 {
    if !t.light_on {
        return 0.0;
    }
    let mut a = state().lock().unwrap();
    if let Some(s) = a.pending_speed.take() {
        a.phase0 += (t.time_ms - a.t0_ms) * 0.001 * a.speed;
        a.t0_ms = t.time_ms;
        a.speed = s;
    }
    a.phase0 + (t.time_ms - a.t0_ms) * 0.001 * a.speed
}

/// Unit-luminance-ish light tints: neutral warm white, saturated red, neutral, saturated blue.
const KEYS: [Vec3; 4] = [vec3(1.0, 0.92, 0.82), vec3(1.6, 0.12, 0.05), vec3(1.0, 0.92, 0.82), vec3(0.12, 0.35, 1.6)];
const SEG: f64 = 4.0;
const BLEND: f64 = 1.5;

/// Light tint at this frame. `cycle_default`: whether `GiColor::Default` means cycling (else neutral).
pub fn light_tint(t: &SceneTime, cycle_default: bool) -> Vec3 {
    let cycle = match anim().color {
        GiColor::Cycle => true,
        GiColor::Fixed(i) => return KEYS[i],
        GiColor::Default => cycle_default,
    };
    if !cycle {
        return KEYS[0];
    }
    let s = phase_s(t).rem_euclid(SEG * KEYS.len() as f64);
    let i = (s / SEG) as usize % KEYS.len();
    let f = ((s - i as f64 * SEG - (SEG - BLEND)) / BLEND).clamp(0.0, 1.0);
    let f = (f * f * (3.0 - 2.0 * f)) as f32;
    KEYS[i].lerp(KEYS[(i + 1) % KEYS.len()], f)
}

/// Smooth 0..1..0 open/close cycle: hold at 0 for `hold` s, ramp `ramp` s, hold at 1, ramp back.
pub fn hold_ramp(s: f64, hold: f64, ramp: f64) -> f32 {
    let period = 2.0 * (hold + ramp);
    let u = s.rem_euclid(period);
    let f = if u < hold {
        0.0
    } else if u < hold + ramp {
        (u - hold) / ramp
    } else if u < 2.0 * hold + ramp {
        1.0
    } else {
        1.0 - (u - 2.0 * hold - ramp) / ramp
    };
    (f * f * (3.0 - 2.0 * f)) as f32
}
