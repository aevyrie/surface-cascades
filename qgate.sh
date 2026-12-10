#!/bin/zsh
# Quality gate: error of the RC image against the path-traced reference (time frozen, so both converge).
#   ./qgate.sh <scene> [spp=256] [extra args...]     e.g. ./qgate.sh sponza 256 --near-rays 2
# Prints relL1 / MRE / MAE / RMSE at <spp> reference samples (640x400 reference, deterministic, so the numbers
# compare across RC variants). Frames: enough for the reference to reach <spp>.
scene=$1; spp=${2:-256}; shift 2 2>/dev/null
./target/release/surface-rc --scene $scene --view diff --freeze-time 1000 --ref-samples $spp --frames $((spp * 10 + 200)) \
  --shot ${TMPDIR:-/tmp}/qgate_$$.png "$@" 2>&1 | grep -E "relL1" | tail -1 | sed "s/^PERF reference/$scene $*:/"
rm -f ${TMPDIR:-/tmp}/qgate_$$.png
