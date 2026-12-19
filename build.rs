//! Stamps the binary with a hash of the Rust sources it was compiled from (SOURCE_HASH: FNV-1a 64 over Cargo.toml,
//! Cargo.lock and every .rs file under src/ and crates/, by sorted relative path, each as path, NUL, contents, NUL).
//! The renderer prints it (viewer.rs, BUILD line) and tools/qgate.py hashes the checkout the same way, so a gate run
//! by a binary built from other sources (a worktree sharing the target dir, a build cargo took as fresh) stops.
//! Shaders are not hashed: the binary reads them from its source tree at run time.

use std::path::{Path, PathBuf};

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            walk(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") || p.file_name().is_some_and(|n| n == "Cargo.toml") {
            out.push(p);
        }
    }
}

fn main() {
    let root = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let mut files = vec![root.join("Cargo.toml"), root.join("Cargo.lock")];
    walk(&root.join("src"), &mut files);
    walk(&root.join("crates"), &mut files);
    let mut rel: Vec<(String, PathBuf)> = files.into_iter().filter(|p| p.is_file()).map(|p| (p.strip_prefix(&root).unwrap().to_string_lossy().replace('\\', "/"), p)).collect();
    rel.sort();
    let mut h: u64 = 0xcbf29ce484222325;
    let mut eat = |b: &[u8]| {
        for &x in b {
            h = (h ^ x as u64).wrapping_mul(0x100000001b3);
        }
    };
    for (r, p) in &rel {
        eat(r.as_bytes());
        eat(&[0]);
        eat(&std::fs::read(p).unwrap());
        eat(&[0]);
        println!("cargo:rerun-if-changed={}", p.display());
    }
    // no directory watches (cargo scans one whole, shaders included): a new .rs file comes in with the `mod` line that
    // changes a hashed one
    println!("cargo:rustc-env=SOURCE_HASH={h:016x}");
}
