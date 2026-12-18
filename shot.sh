#!/bin/sh
# Scripted render: ./shot.sh <name> <args...>  -> shots/<name>.png, shots/<name>.log
# Runs `surface-rc <args> --shot shots/<name>.png` (it queues its own GPU work; its watchdog ends a stalled run).
cd "$(dirname "$0")"
name=$1; shift
t0=$(date +%s)
./target/release/surface-rc "$@" --shot "shots/$name.png" > "shots/$name.log" 2>&1
echo "== $name ($(( $(date +%s) - t0 ))s)"
grep -E "glTF|SDF bake|probe build|mesh bounds|GPU setup|PERF|BENCH|ERROR|panicked|error" "shots/$name.log" | grep -v "^\s*$" | head -40
