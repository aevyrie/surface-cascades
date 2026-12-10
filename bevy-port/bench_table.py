#!/usr/bin/env python3
"""Per-pass avg GPU ms table (markdown) from a `--bench all` log: python3 bench_table.py shots/bench_all.log"""
import re, sys
rows, passes, scene = {}, [], None
for line in open(sys.argv[1]):
    m = re.match(r"BENCH (\S+) \(", line)
    if m: scene = m.group(1); rows[scene] = {}; continue
    m = re.match(r"BENCH   (.+?)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$", line)
    if m and scene and m.group(1).strip() != "pass (ms)":
        p = m.group(1).strip(); rows[scene][p] = float(m.group(2))
        if p not in passes: passes.append(p)
order = [p for p in passes if p.startswith("cascade")] + [p for p in passes if not p.startswith("cascade") and p not in ("total", "frame (CPU)")] + ["total"]
order = [p for p in order if p in passes]
print("| scene | " + " | ".join(order) + " |"); print("|---" * (len(order) + 1) + "|")
for s, r in rows.items():
    print(f"| {s} | " + " | ".join(f"{r[p]:.2f}" if p in r else "" for p in order) + " |")
