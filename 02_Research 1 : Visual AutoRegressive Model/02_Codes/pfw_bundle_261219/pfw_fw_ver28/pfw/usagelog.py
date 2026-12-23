"""GPU memory time series for the usage graphs (ver13).

Enabled only when the environment variable PFW_USAGE_LOG=<file> is set.  A background thread writes, every 20 ms,
    S,<seconds>,<allocated bytes>,<reserved bytes>
and the benchmark writes, right after every timed run,
    E,<seconds at the end of the run>,<duration of the run in seconds>,<N>,<label>
The first line is  T,<perf_counter>,<unix time>.  Both use the same clock (time.perf_counter), so the graph can cut out exactly the timed run (no model loading, no warm-up).
torch.cuda.memory_allocated() only reads a counter of PyTorch's allocator: it does not touch the GPU and does not wait.
"""
import os
import threading
import time

_F = None
_LOCK = threading.Lock()


def start():
    global _F
    path = os.environ.get("PFW_USAGE_LOG")
    if not path or _F is not None:
        return
    import torch
    _F = open(path, "w", buffering=1)
    _F.write(f"T,{time.perf_counter():.4f},{time.time():.4f}\n")             # perf_counter <-> wall clock

    def loop():
        while True:
            line = f"S,{time.perf_counter():.4f},{torch.cuda.memory_allocated()},{torch.cuda.memory_reserved()}\n"
            with _LOCK:
                _F.write(line)
            time.sleep(0.02)
    threading.Thread(target=loop, daemon=True).start()


def enabled():
    return _F is not None


def mark_step(t0, t1, label):
    """ver22: one line per step (engine) or per scale (original code):  P,<start>,<end>,<scales in it, e.g. S12+S3>.
    The caller synchronises the GPU before t0 and before t1, so the window really holds that step's work."""
    if _F is None:
        return
    with _LOCK:
        _F.write(f"P,{t0:.5f},{t1:.5f},{label}\n")


def mark_end(seconds, n, label):
    if _F is None:
        return
    with _LOCK:
        _F.write(f"E,{time.perf_counter():.4f},{seconds:.4f},{n},{label}\n")
