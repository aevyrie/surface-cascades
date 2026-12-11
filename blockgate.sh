#!/bin/zsh
# Blockiness gate: is the probe grid visible in the diffuse lighting of a smooth curved surface?
#   ./blockgate.sh [extra args...]      (BIN=path/to/surface-rc to test another build; MAX=threshold, default 0.07)
# Frames cornell's orbiting blue sphere (a mover, time frozen at 0 next to the green wall) so it fills the view,
# renders RC and the path-traced reference (2048 spp at quarter resolution, deterministic), and runs blocky.py:
# `blocky` = RMS of the RC's luminance on the sphere about its own smooth (degree-4 polynomial) fit, relative to the
# reference mean. The reference's lighting there is smooth: its non-smooth part is pixel noise ("reference floor":
# its residual less that noise). Fails when blocky > MAX. About 3 minutes.
cd "$(dirname "$0")"
bin=${BIN:-./target/release/surface-rc}
t=${TMPDIR:-/tmp}/blockgate_$$
REF_DUMP=$t.ref.f32 RC_DUMP=$t.rc.f32 $bin --scene cornell --freeze-time 0 --target 0.6,1.45,0 --dist 0.55 --pitch -0.3 \
  --view diff --ref-scale 0.25 --ref-samples 2048 --frames 4000 --shot $t.png "$@" 2>&1 | grep -E "relL1" | tail -1
out=$(python3 blocky.py $t.ref.f32 $t.rc.f32 320 200)
rm -f $t.ref.f32 $t.rc.f32 $t.png
echo $out
python3 -c "import sys; b = float(sys.argv[1].split()[1]); m = float(sys.argv[2]); print('PASS' if b <= m else 'FAIL', 'blocky', b, '<=' if b <= m else '>', m); sys.exit(b > m)" "$out" ${MAX:-0.07}
