#!/bin/zsh
# Reference independence test: the path-traced reference must not depend on the real-time SDF representation.
# Renders the reference (time frozen, <spp> samples, deterministic seeds) under several --sdf modes / resolutions
# and checks the accumulated radiance (REF_DUMP, f32 rgba) is bit-identical across them.
#   ./reftest.sh [spp=8]            furnace (baked / analytic / hybrid), house (baked / clipmap / coarser voxels)
#   ./reftest.sh 8 <scene> -- <variant args> -- <variant args> ...
# one scripted renderer at a time, machine-wide (tools/gpulock.py)
[ -n "$SURFACE_RC_GPU_LOCKED" ] || { mkdir -p ~/.cache/surface-rc; SURFACE_RC_GPU_LOCKED=1 exec /usr/bin/lockf -k ~/.cache/surface-rc/gpu.lock "$0" "$@"; }
spp=${1:-8}; shift 2>/dev/null
out=${TMPDIR:-/tmp}/reftest_$$; mkdir -p $out
fail=0
run() { # scene, variant args...
  local scene=$1; shift
  local f=$out/${scene}_$(echo "$*" | tr -c 'a-zA-Z0-9.' '_').bin
  REF_DUMP=$f ./target/release/surface-rc --scene $scene --view reference --freeze-time 1000 --ref-samples $spp \
    --frames $((spp * 40 + 200)) --shot $out/x.png "$@" > $f.log 2>&1
  [[ -s $f ]] || { echo "  $scene $*: no dump (see $f.log)"; fail=1; return; }
  echo "  $scene ${*:-(default)}: $(shasum $f | cut -c1-16)"
  if [[ -z $first ]]; then first=$f; elif ! cmp -s $first $f; then echo "    DIFFERS from the first variant"; fail=1; fi
}
check() { # scene -- variants separated by --
  local scene=$1; shift; first=
  echo "$scene:"
  local args=()
  for a in "$@" --; do
    if [[ $a == -- ]]; then run $scene "${args[@]}"; args=(); else args+=($a); fi
  done
}
if [[ $# -gt 0 ]]; then
  scene=$1; shift; shift; check $scene "$@"
else
  check furnace --sdf baked -- --sdf analytic -- --sdf hybrid
  check house --sdf baked -- --sdf clipmap -- --sdf clipmap --clip-voxel 0.1 --mesh-voxel 0.2
fi
rm -rf $out
[[ $fail == 0 ]] && echo "PASS: reference identical across SDF modes" || { echo "FAIL"; exit 1; }
