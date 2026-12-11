#!/bin/sh
# Scripted render: ./shot.sh <name> <args...>  -> shots/<name>.png, shots/<name>.log
# Runs `surface-rc <args> --shot shots/<name>.png`, kills it after $SHOT_TIMEOUT s (default 150).
# one scripted renderer at a time, machine-wide (tools/gpulock.py)
[ -n "$SURFACE_RC_GPU_LOCKED" ] || { mkdir -p ~/.cache/surface-rc; SURFACE_RC_GPU_LOCKED=1 exec /usr/bin/lockf -k ~/.cache/surface-rc/gpu.lock "$0" "$@"; }
cd "$(dirname "$0")"
name=$1; shift
./target/release/surface-rc "$@" --shot "shots/$name.png" > "shots/$name.log" 2>&1 &
pid=$!
i=0; while kill -0 $pid 2>/dev/null && [ $i -lt ${SHOT_TIMEOUT:-150} ]; do sleep 1; i=$((i+1)); done
kill $pid 2>/dev/null
echo "== $name (${i}s)"
grep -E "glTF|SDF bake|probe build|mesh bounds|GPU setup|PERF|BENCH|ERROR|panicked|error" "shots/$name.log" | grep -v "^\s*$" | head -40
