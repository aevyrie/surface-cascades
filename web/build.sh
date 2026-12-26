#!/usr/bin/env bash
# Build the web (wasm32 + WebGPU) version into web/pkg, then serve the workspace root:
#   ./web/build.sh            build and serve the repo root on http://localhost:8080/web/?scene=cornell
#   ./web/build.sh --no-serve build only
# Needs: rustup target add wasm32-unknown-unknown; cargo install wasm-bindgen-cli --version <Cargo.lock's wasm-bindgen>;
# binaryen (wasm-opt); node (the scene list, web/catalog.mjs)
set -e
cd "$(dirname "$0")/.."
cargo build --profile web --target wasm32-unknown-unknown
wasm-bindgen --target web --no-typescript --out-dir web/pkg target/wasm32-unknown-unknown/web/surface-rc.wasm
# size pass over the bindgen output (binaryen's wasm-opt; the features rustc's wasm32 target emits, and
# the vector instructions of src/ray8.rs)
wasm-opt -Os --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext --enable-mutable-globals --enable-simd \
  --enable-reference-types --enable-multivalue -o web/pkg/surface-rc_bg.wasm web/pkg/surface-rc_bg.wasm
# the scene list for the page, from the wasm itself (no GPU, the app isn't started)
node web/catalog.mjs > web/pkg/catalog.json
# build id: app.js loads the pkg with it in the URL (no stale js/wasm pairs from the browser cache)
shasum web/pkg/surface-rc_bg.wasm web/pkg/surface-rc.js | shasum | cut -c1-16 > web/pkg/build-id.txt
ls -lh web/pkg/*.wasm
[[ "$1" == "--no-serve" ]] && exit 0
# Serve the repo root: the page is web/, scene assets are fetched from assets/ (paths as in the scenes).
echo "open http://localhost:8080/web/?scene=cornell"
exec python3 web/serve.py 8080
