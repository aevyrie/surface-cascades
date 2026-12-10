#!/bin/zsh
# Build the web (wasm32 + WebGPU) version into web/pkg, then serve the workspace root:
#   ./web/build.sh            build (release) and serve on http://localhost:8080/bevy-port/web/?scene=cornell
#   ./web/build.sh --no-serve build only
# Needs: rustup target add wasm32-unknown-unknown; cargo install wasm-bindgen-cli --version <Cargo.lock's wasm-bindgen>
set -e
cd "$(dirname "$0")/.."
cargo build --profile web --target wasm32-unknown-unknown
wasm-bindgen --target web --no-typescript --out-dir web/pkg target/wasm32-unknown-unknown/web/surface-rc.wasm
ls -lh web/pkg/*.wasm
[[ "$1" == "--no-serve" ]] && exit 0
# The page fetches scene assets by workspace-relative paths, so serve the folder that contains bevy-port/.
cd ..
echo "open http://localhost:8080/bevy-port/web/?scene=cornell"
exec python3 -m http.server 8080 --bind 127.0.0.1
