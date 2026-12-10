#!/usr/bin/env bash
# Build the web version and stage the deployable site in dist/ (index.html, app.js, pkg/). CI deploys dist/ to
# Netlify (.github/workflows/web.yml). Mesh-scene assets (assets/, gitignored) are not included: analytic scenes only.
set -euo pipefail
cd "$(dirname "$0")/.."
./web/build.sh --no-serve
rm -rf dist && mkdir -p dist
cp web/index.html web/app.js dist/
cp -r web/pkg dist/pkg
