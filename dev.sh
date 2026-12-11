#!/usr/bin/env bash
# Run a scene with shader and Rust hot reload (dev build under the Dioxus CLI; see README "Development"):
#   ./dev.sh                         cornell
#   ./dev.sh sponza --view split     scene, then any surface-rc flags
# Needs: cargo install dioxus-cli --version 0.7.12 --locked
set -e
cd "$(dirname "$0")"
scene=${1:-cornell}
shift || true
case "$(uname -s)" in
  Darwin) platform=macos ;;
  Linux) platform=linux ;;
  *) platform=windows ;;
esac
exec dx serve --hot-patch --features hotpatch --platform "$platform" --args="--scene $scene $*"
