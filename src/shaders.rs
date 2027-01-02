//! Shader files: every pipeline takes its WGSL from [`src`], by file name under `src/shaders`, through the
//! `shader-registry` crate (composition, dependency tracking, hot reload).
//!
//! Natively the files are read from the source tree (`$CARGO_MANIFEST_DIR/src/shaders`, else `./src/shaders`).
//! Release and web builds also embed every file, used when the source tree is absent and as the fallback for a
//! file on disk that doesn't build at startup; dev builds don't, so editing a shader never rebuilds Rust.

pub use shader_registry::{error, reload, src, watch, Pipe};
#[cfg(not(target_arch = "wasm32"))]
pub use shader_registry::{building, wait_all};

#[cfg(any(not(debug_assertions), target_arch = "wasm32"))]
macro_rules! embedded {
    ($($name:literal),* $(,)?) => { &[$(($name, include_str!(concat!("shaders/", $name)))),*] };
}

#[cfg(any(not(debug_assertions), target_arch = "wasm32"))]
const EMBEDDED: &[(&str, &str)] = embedded!(
    "blocks.wgsl",
    "camera.wgsl",
    "cascade.wgsl",
    "clip_composite.wgsl",
    "clip_fill.wgsl",
    "clip_plain.wgsl",
    "clip_sharp.wgsl",
    "common.wgsl",
    "entries.wgsl",
    "composite.wgsl",
    "fields.wgsl",
    "flare.wgsl",
    "glare_up.wgsl",
    "hit.wgsl",
    "hit_put.wgsl",
    "hit_shade.wgsl",
    "irradiance.wgsl",
    "light_lists.wgsl",
    "light_sight.wgsl",
    "light_used.wgsl",
    "light_walk.wgsl",
    "light_map.wgsl",
    "light_vis.wgsl",
    "lookup.wgsl",
    "motion_blur.wgsl",
    "mover_casc.wgsl",
    "mover_common.wgsl",
    "mover_irr.wgsl",
    "mover_link.wgsl",
    "mover_lookup.wgsl",
    "near_field.wgsl",
    "near_irr.wgsl",
    "orb.wgsl",
    "overlay.wgsl",
    "place.wgsl",
    "probe_ref.wgsl",
    "raster.wgsl",
    "reference.wgsl",
    "scene_lib.wgsl",
    "schedule.wgsl",
    "sdf_analytic.wgsl",
    "sdf_clip.wgsl",
    "taa.wgsl",
    "view.wgsl",
    "waits.wgsl",
    "words.wgsl",
);

#[cfg(all(debug_assertions, not(target_arch = "wasm32")))]
const EMBEDDED: &[(&str, &str)] = &[];

/// Point the registry at the source tree's shader directory (if present) and the embedded copies.
pub fn init() {
    #[cfg(not(target_arch = "wasm32"))]
    let dir = {
        let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/shaders");
        let cwd = std::path::PathBuf::from("src/shaders");
        [manifest, cwd].into_iter().find(|d| d.join("common.wgsl").is_file())
    };
    #[cfg(target_arch = "wasm32")]
    let dir = None;
    shader_registry::init(dir, EMBEDDED);
}

/// WGSL's grammar (enforced by browsers' Tint, not by naga) lets an operand of `|`, `&`, `^`, `<<` or `>>` only be a
/// unary expression: `a << 8u | b`, `a & b == c` and `a + b | c` need parentheses, and a shift can't chain. This
/// lint finds such expressions; it returns "file:line: text" for each.
#[cfg(test)]
pub fn precedence_lint(name: &str, src: &str) -> Vec<String> {
    // strip comments, keep line numbers
    let mut s = String::with_capacity(src.len());
    let mut it = src.chars().peekable();
    while let Some(c) = it.next() {
        if c == '/' && it.peek() == Some(&'/') {
            while it.peek().is_some_and(|&c| c != '\n') {
                it.next();
            }
        } else if c == '/' && it.peek() == Some(&'*') {
            it.next();
            let mut prev = ' ';
            for c in it.by_ref() {
                if c == '\n' {
                    s.push('\n');
                }
                if prev == '*' && c == '/' {
                    break;
                }
                prev = c;
            }
        } else {
            s.push(c);
        }
    }
    // tokens: (text, line)
    const OPS: [&str; 19] = ["<<=", ">>=", "<<", ">>", "<=", ">=", "==", "!=", "&&", "||", "->", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^="];
    let b = s.as_bytes();
    let (mut toks, mut i, mut line) = (Vec::<(String, usize)>::new(), 0, 1);
    while i < b.len() {
        let c = b[i] as char;
        if c == '\n' {
            line += 1;
            i += 1;
        } else if c.is_whitespace() {
            i += 1;
        } else if c.is_alphanumeric() || c == '_' || c == '.' && b.get(i + 1).is_some_and(|d| d.is_ascii_digit()) {
            let st = i;
            while i < b.len() && ((b[i] as char).is_alphanumeric() || b[i] == b'_' || b[i] == b'.' && b.get(i + 1).is_some_and(|d| d.is_ascii_digit())) {
                i += 1;
            }
            toks.push((s[st..i].to_string(), line));
        } else {
            let op = OPS.iter().find(|o| s[i..].starts_with(*o)).map_or(1, |o| o.len());
            toks.push((s[i..i + op].to_string(), line));
            i += op;
        }
    }
    // template lists (`vec3<f32>`, `var<private>`, `array<u32, 8>`) are not comparisons: blank them out
    let generic = |t: &str| {
        matches!(t, "var" | "array" | "ptr" | "atomic" | "bitcast" | "vec2" | "vec3" | "vec4")
            || t.starts_with("mat") || t.starts_with("texture_")
    };
    let mut k = 0;
    while k + 1 < toks.len() {
        if toks[k + 1].0 == "<" && generic(&toks[k].0) {
            let mut depth = 0;
            for t in toks.iter_mut().skip(k + 1) {
                match t.0.as_str() {
                    "<" => depth += 1,
                    ">" => depth -= 1,
                    ">>" => depth -= 2,
                    _ => {}
                }
                t.0 = "T".into();
                if depth <= 0 {
                    break;
                }
            }
        }
        k += 1;
    }
    // per expression level: binary operators between separators
    const BIN: [&str; 18] = ["|", "&", "^", "<<", ">>", "+", "-", "*", "/", "%", "<", ">", "<=", ">=", "==", "!=", "&&", "||"];
    let operand_end = |t: &str| t == ")" || t == "]" || t == "T" || t.chars().next().is_some_and(|c| c.is_alphanumeric() || c == '_' || c == '.');
    let mut out = Vec::new();
    let mut stack: Vec<Vec<(String, usize)>> = vec![vec![]];
    let check = |ops: &[(String, usize)], out: &mut Vec<String>| {
        let strict = |o: &str| matches!(o, "|" | "&" | "^" | "<<" | ">>");
        if let Some((o, l)) = ops.iter().find(|(o, _)| strict(o)) {
            let shift = o == "<<" || o == ">>";
            if ops.iter().any(|(p, _)| p != o) || shift && ops.len() > 1 {
                let list: Vec<&str> = ops.iter().map(|(p, _)| p.as_str()).collect();
                out.push(format!("{name}:{l}: '{o}' mixed with {list:?} without parentheses"));
            }
        }
    };
    for (j, (t, l)) in toks.iter().enumerate() {
        match t.as_str() {
            "(" | "[" | "{" => stack.push(vec![]),
            ")" | "]" | "}" => {
                let g = stack.pop().unwrap_or_default();
                check(&g, &mut out);
                if stack.is_empty() {
                    stack.push(vec![]);
                }
            }
            ";" | "," | "=" | ":" | "->" | "+=" | "-=" | "*=" | "/=" | "%=" | "&=" | "|=" | "^=" | "<<=" | ">>=" | "if" | "return" | "let" | "var" => {
                let g = std::mem::take(stack.last_mut().unwrap());
                check(&g, &mut out);
            }
            o if BIN.contains(&o) && j > 0 && operand_end(&toks[j - 1].0) => stack.last_mut().unwrap().push((o.to_string(), *l)),
            _ => {}
        }
    }
    out
}

#[cfg(test)]
pub mod tests {
    #[test]
    fn precedence_lint_catches_what_tint_rejects() {
        for bad in ["let a = s << 8u | b;", "let a = x & y == z;", "let a = x + y | z;", "let a = 1u << 2u << 3u;", "f(a | b & c);"] {
            assert!(!super::precedence_lint("t", bad).is_empty(), "missed: {bad}");
        }
        for ok in ["let a = (s << 8u) | b;", "let a = (x & y) == z;", "let a = x | y | z;", "var<private> v: vec3<f32> = vec3<f32>(1.);",
            "let a = array<u32, 4>(1u, 2u, 3u, 4u);", "atomicAdd(&w[i * 4u], 1u);", "if (a < b && c > d) { x = -y * z; }", "let p = &w;"] {
            assert!(super::precedence_lint("t", ok).is_empty(), "false positive: {ok}: {:?}", super::precedence_lint("t", ok));
        }
    }

    /// Release and web builds carry every shader file (a web build has no source tree to fall back on).
    #[cfg(not(debug_assertions))]
    #[test]
    fn every_shader_file_is_embedded() {
        for e in std::fs::read_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/src/shaders")).unwrap() {
            let name = e.unwrap().file_name().into_string().unwrap();
            assert!(!name.ends_with(".wgsl") || super::EMBEDDED.iter().any(|(n, _)| *n == name), "{name} is not in EMBEDDED");
        }
    }

    /// Every shader file and every scene's WGSL passes the lint (browsers reject what it reports).
    #[test]
    fn shaders_parse_under_wgsl_precedence() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/src/shaders");
        let mut bad = Vec::new();
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            if p.extension().is_some_and(|x| x == "wgsl") {
                bad.extend(super::precedence_lint(&p.file_name().unwrap().to_string_lossy(), &std::fs::read_to_string(&p).unwrap()));
            }
        }
        let sc = crate::scenes::find("furnace").unwrap();
        bad.extend(super::precedence_lint(sc.key, sc.wgsl));
        for w in crate::scenes::gltf_scene::WGSL.iter().flatten() {
            bad.extend(super::precedence_lint("glTF scenes", w));
        }
        assert!(bad.is_empty(), "WGSL operator precedence:\n{}", bad.join("\n"));
    }

    /// The GI and view pipelines' sources, composed as solver.rs and viewer.rs compose them, and the clipmap
    /// composite pass naga validates for every glTF scene variant on the clipmap and for the analytic furnace.
    #[test]
    fn pipelines_validate() {
        use super::src;
        init_once();
        let check = |name: &str, s: &str| -> Option<String> {
            let m = match naga::front::wgsl::parse_str(s) {
                Ok(m) => m,
                Err(e) => return Some(format!("{name}: {}", e.emit_to_string(s))),
            };
            let mut v = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all());
            v.validate(&m).err().map(|e| format!("{name}: {}", e.emit_to_string(s)))
        };
        let furnace = crate::scenes::find("furnace").unwrap();
        let scenes = crate::scenes::gltf_scene::WGSL.iter().flatten().map(|w| (*w, "sdf_clip.wgsl")).chain([(furnace.wgsl, "sdf_analytic.wgsl")]);
        let mut bad = vec![];
        // with the fewest lights' per-slot arrays and the most
        for ((scene, sdf), lights) in scenes.flat_map(|x| [(x, 0), (x, 1000)]) {
            // (clear coats, movers read from their own fields and a sky map with the most)
            let t = crate::solver::Prelude { scene, sdf, fixed: true, lights, movers_in_clip: sdf == "sdf_clip.wgsl", mover_fine: lights > 0, coats: lights > 0, sharp: lights > 0, sky: (lights > 0).then_some(crate::sky::SkyMap { path: "", background: Some([0.1; 3]) }) };
            let (t, view) = (t.text(), t.view_text());
            let tv = t.replace(crate::movers::MOVER_STUB, &src("mover_lookup.wgsl"));
            for (name, s) in [
                ("cascade", format!("{tv}\n{}\n{}\n{}\n{}", src("hit.wgsl"), src("hit_put.wgsl"), src("waits.wgsl"), src("cascade.wgsl"))),
                ("hit shade", format!("{tv}\n{}\n{}", src("hit.wgsl"), src("hit_shade.wgsl"))),
                ("light_vis", format!("{}\n{}", t.replace(crate::lights::SEEN_STUB, ""), src("light_vis.wgsl"))),
                ("light lists", format!("{t}\n{}\n{}\n{}", src("light_used.wgsl"), src("light_sight.wgsl"), src("light_lists.wgsl"))),
                ("light walk", format!("{t}\n{}\n{}", src("light_used.wgsl"), src("light_walk.wgsl"))),
                ("irradiance", format!("{t}\n{}", src("irradiance.wgsl"))),
                ("view", format!("{view}\n{}\n{}\n{}", src("hit.wgsl"), src("camera.wgsl"), src("view.wgsl"))),
            ] {
                bad.extend(check(&format!("{name} ({sdf}, {lights} lights)"), &s));
            }
        }
        bad.extend(check("clip composite", &format!("{}\n{}\n{}", src("fields.wgsl"), src("clip_composite.wgsl"), src("clip_plain.wgsl"))));
        bad.extend(check("clip sharp", &format!("{}\n{}\n{}", src("fields.wgsl"), src("clip_composite.wgsl"), src("clip_sharp.wgsl"))));
        assert!(bad.is_empty(), "{}", bad.join("\n"));
    }

    /// The light slots' layout is one: the shaders' constants (evaluated by naga from the view pass's composed source)
    /// match the Rust ones that size the frame uniform, the probes' visibility words and the view scratch, and every
    /// slot has a bit in a u32 mask.
    #[test]
    fn light_slot_layout_matches_the_shaders() {
        use super::src;
        init_once();
        let scene = crate::scenes::gltf_scene::WGSL.iter().flatten().next().unwrap();
        let t = crate::solver::Prelude { scene, sdf: "sdf_clip.wgsl", fixed: true, lights: 1000, movers_in_clip: true, mover_fine: false, coats: true, sharp: true, sky: None }.text();
        let s = format!("{}\n{}\n{}\n{}", t.replace(crate::movers::MOVER_STUB, &src("mover_lookup.wgsl")), src("hit.wgsl"), src("camera.wgsl"), src("view.wgsl"));
        let m = naga::front::wgsl::parse_str(&s).map_err(|e| e.emit_to_string(&s)).unwrap();
        let c = |name: &str| -> u64 {
            let (_, k) = m.constants.iter().find(|(_, k)| k.name.as_deref() == Some(name)).unwrap_or_else(|| panic!("no const {name}"));
            match m.global_expressions[k.init] {
                naga::Expression::Literal(naga::Literal::U32(v)) => v as u64,
                naga::Expression::Literal(naga::Literal::I32(v)) => v as u64,
                ref e => panic!("{name}: {e:?}"),
            }
        };
        use crate::scenes::{MAX_LIGHTS, MAX_RECTS, N_SLOTS, SLOT_WORDS};
        assert_eq!(c("MAX_LIGHTS"), MAX_LIGHTS as u64);
        assert_eq!(c("MAX_RECTS"), MAX_RECTS as u64);
        assert_eq!(c("N_SLOTS"), N_SLOTS as u64);
        assert_eq!(c("SLOT_WORDS"), SLOT_WORDS as u64);
        assert!(N_SLOTS < 31, "a bit each in a u32, past them the one for the lights past the slots, and in VIS_SMASK the top bit");
        assert_eq!(c("TILE_N"), crate::viewer::TILE_N);
        let frame = m.types.iter().find(|(_, t)| t.name.as_deref() == Some("Frame")).unwrap().1;
        let naga::TypeInner::Struct { span, .. } = frame.inner else { panic!("Frame is not a struct") };
        assert_eq!(span as usize, std::mem::size_of::<crate::gpu_util::FrameUniform>());
        // a scene's per-slot arrays: a slot for each of its lights, the words filled up
        for (lights, slots) in [(5, 7), (7, 7), (8, 11), (23, 23), (1000, 23)] {
            let t = crate::solver::Prelude { scene, sdf: "sdf_clip.wgsl", fixed: true, lights, movers_in_clip: true, mover_fine: false, coats: false, sharp: false, sky: None }.text();
            assert!(t.contains(&format!("const S_SLOTS: u32 = {slots}u;")), "{lights} lights");
            assert!(t.contains(&format!("const CROWDED: bool = {};", lights > slots)), "{lights} lights");
            let t = format!("{t}\n@compute @workgroup_size(VIS_WORDS) fn words() {{}}");
            let m = naga::front::wgsl::parse_str(&t).unwrap();
            assert_eq!(m.entry_points.iter().find(|e| e.name == "words").unwrap().workgroup_size[0], crate::solver::vis_words(slots) as u32);
        }
    }

    /// The shader registry, set up once for the tests that compose sources (they run in parallel).
    pub fn init_once() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(super::init);
    }

    /// Every pass's source (name, text), composed as the pass composes it, for each scene variant.
    fn pass_sources() -> Vec<(String, String)> {
        use super::src;
        let furnace = crate::scenes::find("furnace").unwrap();
        let scenes = crate::scenes::gltf_scene::WGSL.iter().flatten().map(|w| (*w, "sdf_clip.wgsl")).chain([(furnace.wgsl, "sdf_analytic.wgsl")]);
        let mut srcs: Vec<(String, String)> = vec![];
        for (scene, sdf) in scenes {
            let t = crate::solver::Prelude { scene, sdf, fixed: true, lights: 1000, movers_in_clip: sdf == "sdf_clip.wgsl", mover_fine: true, coats: true, sharp: true, sky: None };
            let (t, view) = (t.text(), t.view_text());
            let tv = t.replace(crate::movers::MOVER_STUB, &src("mover_lookup.wgsl"));
            let (hit, put) = (src("hit.wgsl"), src("hit_put.wgsl"));
            srcs.extend([
                ("cascade", format!("{tv}\n{hit}\n{put}\n{}\n{}", src("waits.wgsl"), src("cascade.wgsl"))),
                ("hit shade", format!("{tv}\n{hit}\n{}", src("hit_shade.wgsl"))),
                ("light_vis", format!("{}\n{}", t.replace(crate::lights::SEEN_STUB, ""), src("light_vis.wgsl"))),
                ("light lists", format!("{t}\n{}\n{}\n{}", src("light_used.wgsl"), src("light_sight.wgsl"), src("light_lists.wgsl"))),
                ("light walk", format!("{t}\n{}\n{}", src("light_used.wgsl"), src("light_walk.wgsl"))),
                ("irradiance", format!("{t}\n{}", src("irradiance.wgsl"))),
                ("near irradiance", format!("{t}\n{}", src("near_irr.wgsl"))),
                ("near field", format!("{tv}\n{hit}\n{put}\n{}", src("near_field.wgsl"))),
                ("place", format!("{t}\n{}", src("place.wgsl"))),
                ("mover link", format!("{tv}\n{hit}\n{}", src("mover_link.wgsl"))),
                ("mover cascade", format!("{tv}\n{hit}\n{put}\n{}", src("mover_casc.wgsl"))),
                ("mover irradiance", format!("{tv}\n{hit}\n{}", src("mover_irr.wgsl"))),
                ("view", format!("{view}\n{hit}\n{}\n{}", src("camera.wgsl"), src("view.wgsl"))),
            ]
            .map(|(n, s)| (format!("{n} ({sdf})"), s)));
        }
        srcs.extend(
            [
                ("clip movers", format!("{}\n{}\n{}", src("fields.wgsl"), src("clip_composite.wgsl"), src("clip_plain.wgsl"))),
                ("clip movers sharp", format!("{}\n{}\n{}", src("fields.wgsl"), src("clip_composite.wgsl"), src("clip_sharp.wgsl"))),
                ("clip fill", format!("{}\n{}\n{}", src("fields.wgsl"), src("clip_fill.wgsl"), src("clip_plain.wgsl"))),
                ("clip fill sharp", format!("{}\n{}\n{}", src("fields.wgsl"), src("clip_fill.wgsl"), src("clip_sharp.wgsl"))),
                ("words", src("words.wgsl").to_string()),
                ("schedule", format!("{}\n{}\n{}", src("schedule.wgsl"), src("blocks.wgsl"), src("waits.wgsl"))),
                ("taa", format!("{}\n{}\n{}", src("camera.wgsl"), src("glare_up.wgsl"), src("taa.wgsl"))),
                ("motion blur", format!("{}\n{}", src("camera.wgsl"), src("motion_blur.wgsl"))),
                ("composite", src("composite.wgsl").to_string()),
                ("orb", format!("{}\n{}", src("camera.wgsl"), src("orb.wgsl"))),
                ("flare", format!("{}\n{}", src("glare_up.wgsl"), src("flare.wgsl"))),
                ("raster", format!("{}\n{}", src("camera.wgsl"), src("raster.wgsl"))),
            ]
            .map(|(n, s)| (n.to_string(), s)),
        );
        srcs
    }

    /// Each entry point's own part of its source (shader_registry::prune) is a valid module with that entry point alone.
    #[test]
    fn pruned_sources_validate() {
        init_once();
        let mut bad = vec![];
        for (name, s) in pass_sources() {
            let entries: Vec<String> = naga::front::wgsl::parse_str(&s).map_err(|e| e.emit_to_string(&s)).unwrap().entry_points.iter().map(|e| e.name.clone()).collect();
            for e in &entries {
                let p = shader_registry::prune(s.clone(), e);
                if p == s {
                    bad.push(format!("{name}, {e}: not taken apart"));
                }
                match naga::front::wgsl::parse_str(&p) {
                    Ok(m) => {
                        if m.entry_points.len() != 1 || m.entry_points[0].name != *e {
                            bad.push(format!("{name}, {e}: {} entry points", m.entry_points.len()));
                        }
                        let mut v = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all());
                        bad.extend(v.validate(&m).err().map(|x| format!("{name}, {e}: {}", x.emit_to_string(&p))));
                    }
                    Err(x) => bad.push(format!("{name}, {e}: {}", x.emit_to_string(&p))),
                }
            }
        }
        assert!(bad.is_empty(), "{}", bad.join("\n"));
    }

    /// WebGPU's default (and wgpu's downlevel) limit of storage buffers per shader stage.
    const MAX_STORAGE_BUFFERS: usize = 8;

    /// Every compute and render pipeline's entry point, its source composed as its pass composes it, uses at most
    /// MAX_STORAGE_BUFFERS storage buffers.
    #[test]
    fn storage_buffers_per_stage_within_limit() {
        init_once();
        let count = |name: &str, s: &str| -> Result<usize, String> {
            let m = naga::front::wgsl::parse_str(s).map_err(|e| format!("{name}: {}", e.emit_to_string(s)))?;
            let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&m).map_err(|e| format!("{name}: {e:?}"))?;
            let storage = |i: usize| m.global_variables.iter().filter(|(h, g)| matches!(g.space, naga::AddressSpace::Storage { .. }) && !info.get_entry_point(i)[*h].is_empty()).count();
            Ok((0..m.entry_points.len()).map(storage).max().unwrap_or(0))
        };
        let srcs = pass_sources();
        let mut bad = vec![];
        for (name, s) in &srcs {
            match count(name, s) {
                Ok(n) if n > MAX_STORAGE_BUFFERS => bad.push(format!("{name}: {n} storage buffers")),
                Ok(_) => {}
                Err(e) => bad.push(e),
            }
        }
        assert!(bad.is_empty(), "over {MAX_STORAGE_BUFFERS} storage buffers per stage:\n{}", bad.join("\n"));
    }
}
