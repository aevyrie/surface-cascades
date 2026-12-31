//! A composed source cut down to what one entry point reaches.
//!
//! Passes are composed of whole files, so their text holds constants and functions that they never use and that differ
//! from scene to scene. Without those, a pass whose own code is the same in two scenes has one text, and so one pipeline.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex};

/// A source's module-scope declarations.
struct Parsed {
    /// their text, without comments and blank lines
    text: Vec<String>,
    /// the declarations each one names
    uses: Vec<Vec<usize>>,
    by_name: HashMap<String, usize>,
}

/// The sources parsed last, by hash: a scene's passes share a few of them.
static PARSED: Mutex<Vec<(u64, Arc<Parsed>)>> = Mutex::new(vec![]);
const KEEP: usize = 24;

/// `source` with the module-scope declarations that `entry` reaches, in their order. A declaration counts as reached where its
/// name appears, also as that of a local or a member. A source this doesn't take apart (no such entry point, a directive,
/// something it doesn't know) comes back whole.
pub fn prune(source: String, entry: &str) -> String {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    source.hash(&mut h);
    let h = h.finish();
    let known = PARSED.lock().unwrap().iter().find(|p| p.0 == h).map(|p| p.1.clone());
    let parsed = match known {
        Some(p) => p,
        None => {
            let Some(p) = parse(&source) else { return source };
            let p = Arc::new(p);
            let mut all = PARSED.lock().unwrap();
            if all.len() >= KEEP {
                all.remove(0);
            }
            all.push((h, p.clone()));
            p
        }
    };
    let Some(&first) = parsed.by_name.get(entry) else { return source };
    let mut reached = vec![false; parsed.text.len()];
    reached[first] = true;
    let mut next = vec![first];
    while let Some(i) = next.pop() {
        for &u in &parsed.uses[i] {
            if !std::mem::replace(&mut reached[u], true) {
                next.push(u);
            }
        }
    }
    let mut out = String::new();
    for (t, _) in parsed.text.iter().zip(&reached).filter(|(_, r)| **r) {
        out.push_str(t);
        out.push('\n');
    }
    out
}

fn parse(source: &str) -> Option<Parsed> {
    let s = without_comments(source)?;
    let (mut text, mut names) = (vec![], vec![]);
    let (mut depth, mut from) = (0i32, 0);
    for (i, c) in s.bytes().enumerate() {
        match c {
            b'{' | b'(' | b'[' => depth += 1,
            b'}' | b')' | b']' => depth -= 1,
            _ => {}
        }
        if depth < 0 {
            return None;
        }
        if depth == 0 && (c == b';' || c == b'}') {
            let d = s[from..=i].trim();
            from = i + 1;
            // (a struct may be followed by a semicolon)
            if d == ";" {
                continue;
            }
            names.push(declared(d)?.to_string());
            text.push(d.lines().map(str::trim_end).filter(|l| !l.is_empty()).collect::<Vec<_>>().join("\n"));
        }
    }
    if depth != 0 || !s[from..].trim().is_empty() {
        return None;
    }
    let mut by_name = HashMap::new();
    for (i, n) in names.into_iter().enumerate() {
        if by_name.insert(n, i).is_some() {
            return None; // two of one name: an error for the compiler to report
        }
    }
    let uses = text
        .iter()
        .map(|t| {
            let mut u: Vec<usize> = words(t).filter_map(|w| by_name.get(w).copied()).collect();
            u.sort_unstable();
            u.dedup();
            u
        })
        .collect();
    Some(Parsed { text, uses, by_name })
}

/// Comments become a space (WGSL's block comments nest).
fn without_comments(s: &str) -> Option<String> {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find("/").filter(|_| rest.contains("//") || rest.contains("/*")) {
        let (head, tail) = rest.split_at(i);
        out.push_str(head);
        if tail.starts_with("//") {
            rest = tail.find('\n').map_or("", |n| &tail[n..]);
        } else if tail.starts_with("/*") {
            let (mut depth, mut at) = (1, 2);
            while depth > 0 {
                let (open, close) = (tail[at..].find("/*"), tail[at..].find("*/")?);
                match open.filter(|o| *o < close) {
                    Some(o) => (depth, at) = (depth + 1, at + o + 2),
                    None => (depth, at) = (depth - 1, at + close + 2),
                }
            }
            out.push(' ');
            rest = &tail[at..];
        } else {
            out.push('/');
            rest = &tail[1..];
        }
    }
    out.push_str(rest);
    Some(out)
}

/// The name a module-scope declaration declares (None: a directive, or unknown).
fn declared(d: &str) -> Option<&str> {
    let mut d = d.trim_start();
    // attributes: @name or @name(...)
    while let Some(r) = d.strip_prefix('@') {
        let r = r.trim_start().trim_start_matches(is_word).trim_start();
        d = if r.starts_with('(') { after(r, '(', ')')? } else { r }.trim_start();
    }
    let kind = words(d).next()?;
    if !d.starts_with(kind) || !["fn", "struct", "const", "override", "alias", "var"].contains(&kind) {
        return None;
    }
    let mut r = d[kind.len()..].trim_start();
    if r.starts_with('<') {
        r = after(r, '<', '>')?.trim_start();
    }
    let name = words(r).next()?;
    r.starts_with(name).then_some(name)
}

/// What follows the bracketed part that `s` starts with.
fn after(s: &str, open: char, close: char) -> Option<&str> {
    let mut depth = 0;
    for (i, c) in s.char_indices() {
        depth += (c == open) as i32 - (c == close) as i32;
        if depth == 0 {
            return Some(&s[i + c.len_utf8()..]);
        }
    }
    None
}

fn is_word(c: char) -> bool {
    c == '_' || c.is_alphanumeric()
}

fn words(s: &str) -> impl Iterator<Item = &str> {
    s.split(|c| !is_word(c)).filter(|w| !w.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_what_the_entry_point_reaches() {
        let s = "// a comment; with { signs\nconst A: u32 = 1u;   // used by b\nconst UNUSED: bool = true;\n/* one /* in */ another } */\n\
                 struct S { x: f32, n: array<u32, A> };\n@group(0) @binding(1) var<storage, read_write> buf: array<S>;\nvar<private> g: f32 = 6. / 2.;\n\
                 fn other() { g = 1.; }\nfn half(v: f32) -> f32 { return v / 2.; }\n\n\
                 @compute @workgroup_size(8, 8)\nfn main(@builtin(global_invocation_id) id: vec3u) { buf[id.x].x = half(3.); }\n@compute @workgroup_size(1)\nfn second() { other(); }\n";
        let m = prune(s.into(), "main");
        for (word, there) in [("const A", true), ("struct S", true), ("buf: array", true), ("fn half", true), ("return v / 2.;", true), ("fn main", true), ("@workgroup_size(8, 8)", true), ("UNUSED", false), ("fn other", false), ("var<private> g", false), ("second", false), ("comment", false), ("another", false)] {
            assert_eq!(m.contains(word), there, "{word} in\n{m}");
        }
        let two = prune(s.into(), "second");
        assert!(two.contains("6. / 2.") && two.contains("fn other") && !two.contains("fn half"), "{two}");
    }

    /// Two sources that differ only in what an entry point doesn't use are one to it, and two to one that does.
    #[test]
    fn unused_differences_go() {
        let s = |on: bool| format!("const ON: bool = {on}; // {on}\nfn a() {{ if (ON) {{ return; }} }}\nfn b() {{ }}\n");
        assert_eq!(prune(s(true), "b"), prune(s(false), "b"));
        assert_ne!(prune(s(true), "a"), prune(s(false), "a"));
    }

    #[test]
    fn leaves_what_it_does_not_know() {
        for s in ["enable f16;\nfn main() { }", "fn main() { ", "const A = 1;\nconst A = 2;\nfn main() { }", "fn other() { }"] {
            assert_eq!(prune(s.into(), "main"), s);
        }
    }
}
