"""Blender startup script: each render holds a gpuq slot (the machine-wide GPU queue), from render_pre to render_post
or render_cancel, so Cycles' GPU work queues like the renderer's. Scene loading, BVH builds outside the render and
image writes stay outside the slot. A render must fit in one slot (15 s at most): the module `gpuq_blender`
(sys.modules) holds the slot's length (slot_s) and the last render's time in its slot (last_s), from which a script
sizes its renders (tools/cycles_ref.py renders in passes). Prints `GPUQ-SLOT <seconds>` per render.

  blender -b --factory-startup --python tools/gpuq_blender.py --python <script> -- <args>
"""
import os, shutil, subprocess, sys, time, types
import bpy

_gpuq = os.environ.get("GPUQ_BIN") or shutil.which("gpuq") or os.path.expanduser("~/.cargo/bin/gpuq")
sys.path.insert(0, subprocess.check_output([_gpuq, "python-path"], text=True).strip())
import gpuq  # noqa: E402

_args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
_label = ("blender " + " ".join(os.path.basename(a) for a in _args))[:150]
_held = None  # (slot, start)
state = sys.modules["gpuq_blender"] = types.SimpleNamespace(slot_s=15.0, last_s=0.0)


@bpy.app.handlers.persistent
def _take(*_):
    global _held
    if _held is None:
        s = gpuq.slot(_label).acquire()
        _held = (s, time.monotonic())
        state.slot_s = s.remaining()


@bpy.app.handlers.persistent
def _release(*_):
    global _held
    if _held is not None:
        (s, t), _held = _held, None
        s.release()
        state.last_s = time.monotonic() - t
        print(f"GPUQ-SLOT {time.monotonic() - t:.3f}", flush=True)


bpy.app.handlers.render_pre.append(_take)
bpy.app.handlers.render_post.append(_release)
bpy.app.handlers.render_cancel.append(_release)
