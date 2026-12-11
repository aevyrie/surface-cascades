"""Machine-wide GPU lock: one scripted renderer runs at a time, so each runs at full speed and its GPU timings are clean.

Every tool that starts surface-rc holds ~/.cache/surface-rc/gpu.lock (flock) for the life of that process. Shell
scripts take the same lock with /usr/bin/lockf, which uses flock too. A process started under the lock gets
SURFACE_RC_GPU_LOCKED=1 in its environment, and nested tools then run without taking it again. A Python holder
writes its pid and command into the lock file; a waiter prints it.

  from gpulock import run      # subprocess.run under the lock
"""
import contextlib, fcntl, os, subprocess, sys, time

LOCK = os.path.expanduser("~/.cache/surface-rc/gpu.lock")
HELD = "SURFACE_RC_GPU_LOCKED"


@contextlib.contextmanager
def gpu():
    if os.environ.get(HELD):
        yield
        return
    os.makedirs(os.path.dirname(LOCK), exist_ok=True)
    with open(LOCK, "a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            t = time.time()
            f.seek(0)
            print(f"  waiting for the GPU lock (holder: {f.read().strip() or 'a shell script (lockf)'})", file=sys.stderr, flush=True)
            fcntl.flock(f, fcntl.LOCK_EX)
            print(f"  got the GPU lock after {time.time() - t:.0f} s", file=sys.stderr, flush=True)
        # the holder, for waiters: pid, start time, command
        f.truncate(0)
        f.write(f"pid {os.getpid()} since {time.strftime('%H:%M:%S')}: {' '.join(sys.argv)[:200]}\n")
        f.flush()
        try:
            yield
        finally:
            f.truncate(0)
            f.flush()
            fcntl.flock(f, fcntl.LOCK_UN)


def run(cmd, env=None, **kw):
    """subprocess.run(cmd) holding the GPU lock"""
    with gpu():
        return subprocess.run(cmd, env={**(env or os.environ), HELD: "1"}, **kw)
