#!/bin/zsh
# Interleaved A/B of one pass: ./ab.sh <scene> <pass> <rounds> "<label>=<env/args>" ...
#   e.g. ./ab.sh sponza view 3 "base=" "wg16=VIEW_WG=16x4"  (tokens with '=' before any '--' are env vars)
# Prints the per-run average and the median across rounds for each config.
# one scripted renderer at a time, machine-wide (tools/gpulock.py)
[ -n "$SURFACE_RC_GPU_LOCKED" ] || { mkdir -p ~/.cache/surface-rc; SURFACE_RC_GPU_LOCKED=1 exec /usr/bin/lockf -k ~/.cache/surface-rc/gpu.lock "$0" "$@"; }
scene=$1 pass=$2 rounds=$3; shift 3
typeset -A res
for r in $(seq $rounds); do
  for cfg in "$@"; do
    label=${cfg%%=*}; rest=${cfg#*=}
    envs=() args=()
    for tok in ${=rest}; do if [[ $tok == *=* && ${#args} -eq 0 ]]; then envs+=$tok; else args+=$tok; fi; done
    v=$(env $envs ./target/release/surface-rc --scene $scene --bench 2 $args 2>&1 | awk -v p="$pass" '$1=="BENCH" { l=""; for(i=2;i<=NF-4;i++) l=l (i>2?" ":"") $i; if (l==p) print $(NF-3) }')
    res[$label]="${res[$label]} $v"
  done
done
for cfg in "$@"; do
  label=${cfg%%=*}
  echo "$label: ${res[$label]}  median $(echo ${res[$label]} | tr ' ' '\n' | grep . | sort -n | awk '{a[NR]=$1} END {print a[int((NR+1)/2)]}')"
done
