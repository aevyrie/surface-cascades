#!/usr/bin/env bash
# Build the web version and stage the deployable site in dist/ (index.html, app.js, pkg/). CI deploys dist/ to
# the web-dist branch, which Netlify publishes (.github/workflows/web.yml). The scenes' glbs (assets/scenes/*.glb, committed) go to dist/assets/scenes, where the app fetches them.
set -euo pipefail
cd "$(dirname "$0")/.."
./web/build.sh --no-serve
rm -rf dist && mkdir -p dist
cp web/index.html web/app.js web/netlify.toml dist/
cp -r web/pkg dist/pkg
mkdir -p dist/assets/scenes
cp assets/scenes/*.glb dist/assets/scenes/
