#!/usr/bin/env bash
# Build the web version and stage the deployable site in dist/ (index.html, app.js, early.js, pipelines.js,
# textures.js, hitch.js, last.js, pkg/, assets/scenes/). CI deploys dist/ to the web-dist branch, which Netlify publishes (.github/workflows/web.yml). The scenes' glbs
# (assets/scenes/*.glb, committed) and their baked per-mesh fields (assets/scenes/fields, baked here by the native
# build: `surface-rc --bake-fields`) go to dist/assets/scenes, where the app fetches them.
#   ./web/dist.sh             build the wasm, bake the fields, stage
#   ./web/dist.sh --prebuilt  stage web/pkg and assets/scenes/fields as they are (CI builds them in parallel jobs)
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "${1:-}" != "--prebuilt" ]]; then
  ./web/build.sh --no-serve
  cargo build --profile ci
  ./target/ci/surface-rc --bake-fields
fi
ls assets/scenes/fields/*.sdf.ktx2 > /dev/null || { echo "no baked fields in assets/scenes/fields"; exit 1; }
rm -rf dist && mkdir -p dist
cp web/index.html web/app.js web/early.js web/pipelines.js web/textures.js web/hitch.js web/last.js web/netlify.toml dist/
cp -r web/pkg dist/pkg
mkdir -p dist/assets/scenes/fields
cp assets/scenes/*.glb dist/assets/scenes/
cp assets/scenes/fields/*.sdf.ktx2 dist/assets/scenes/fields/
# the scenes' start light (src/light.rs, committed), packed below, and sky maps (src/sky.rs, committed)
cp -r assets/scenes/light assets/scenes/sky dist/assets/scenes/
# what each scene's first frame needs, for the page to ask for as it opens (web/early.js)
node web/record.mjs dist
