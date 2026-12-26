#!/usr/bin/env bash
# The web build's vector ray tests against the scalar ones (src/ray8.rs), both in one wasm, run by node: 0 may differ.
# Needs the wasm32-unknown-unknown target and node.
set -e
cd "$(dirname "$0")/.."
d=$(mktemp -d); trap 'rm -rf "$d"' EXIT
cat > "$d/lib.rs" <<RS
#[path = "$PWD/src/ray8.rs"]
mod ray8;
#[no_mangle]
pub extern "C" fn differ(n: u32) -> u32 { ray8::differing(n).0 }
#[no_mangle]
pub extern "C" fn met(n: u32) -> u32 { ray8::differing(n).1 }
RS
rustc --edition 2021 --crate-type cdylib --target wasm32-unknown-unknown -O --cfg ray8_check -A dead_code -o "$d/c.wasm" "$d/lib.rs"
node -e '
const e = new WebAssembly.Instance(new WebAssembly.Module(require("fs").readFileSync(process.argv[1]))).exports;
const n = 20000, differ = e.differ(n) >>> 0, met = e.met(n) >>> 0;
console.log(`${differ} of ${n * 64} runs differ, ${met} meet the object`);
process.exit(differ || !met ? 1 : 0)' "$d/c.wasm"
