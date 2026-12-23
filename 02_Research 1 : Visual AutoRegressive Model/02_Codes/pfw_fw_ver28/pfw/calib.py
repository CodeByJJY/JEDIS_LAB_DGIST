"""Step-time calibration for the `fit:EPS` policy ("backfill without slowing the primary").

timed_run  = Engine.run() with a CUDA sync + wall clock around every packed step.
calibrate  = measure, for every pair (primary scale p, extra scale s <= p):
                 alone[p]   ms of a step that contains ONLY the primary at scale p
                 marg[p,s]  extra ms when ONE request at scale s rides along (pair time - alone[p])
             Pairs come from stagger runs with 2 requests: request B starts d steps after A, so (p, s = p - d) occurs for
             every d = 0..12.  Pass 0 of `reps` is a warm-up (Triton autotune, allocator) and is dropped; the median of
             the rest is used.  The last scale is skipped (its step also contains the VAE decode).
"""
import statistics
import time
from collections import deque, defaultdict

import torch

from .policy import Lockstep, Stagger


def timed_run(eng, requests, policy):
    waiting, active, step, out = deque(requests), [], 0, []
    while waiting or active:
        for _ in range(policy.n_admit(step, active, waiting, len(eng.free_slots))):
            r = waiting.popleft()
            eng.admit(r)
            active.append(r)
        run = policy.select(step, active)
        comp = sorted(r.si for r in run)                    # scales executed in this step
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        eng.step(run)
        torch.cuda.synchronize()
        out.append((comp, (time.perf_counter() - t0) * 1e3))
        for r in [r for r in active if r.done]:
            eng.release(r)
        active = [r for r in active if not r.done]
        step += 1
    return out


def calibrate(eng, make_reqs, n_scales, reps=3):
    """make_reqs(n) -> list of n fresh Requests.  Needs an engine with >= 2 slots."""
    obs = defaultdict(list)

    def add(log, rep):
        if rep == 0:
            return
        for comp, ms in log:
            if max(comp) >= n_scales - 1:
                continue
            obs[tuple(comp)].append(ms)

    for rep in range(reps):
        add(timed_run(eng, make_reqs(1), Lockstep()), rep)
        add(timed_run(eng, make_reqs(2), Lockstep()), rep)                      # d = 0: same scale
        for d in range(1, n_scales):
            add(timed_run(eng, make_reqs(2), Stagger(d, n_scales, 2)), rep)     # B starts d steps after A
    med = {k: statistics.median(v) for k, v in obs.items()}
    alone = {k[0]: v for k, v in med.items() if len(k) == 1}
    marg = {}
    for k, v in med.items():
        if len(k) == 2 and k[1] in alone:
            s, p = k
            marg[(p, s)] = max(0.0, v - alone[p])
    return alone, marg


def print_table(alone, marg, tok):
    print("[calib] primary scale p: alone ms | extra cost of ONE request at scale s, as % of alone[p]", flush=True)
    for p in sorted(alone):
        cells = " ".join(f"s{s}:{100 * marg[(p, s)] / alone[p]:4.1f}" for s in range(p + 1) if (p, s) in marg)
        print(f"[calib] p={p:<2} ({2 * tok[p]:5d} rows) {alone[p]:8.1f} ms | {cells}", flush=True)


def slowdown(log, alone):
    """Realised primary slowdown of a timed run: per primary scale, median of step_ms / alone[p] over steps with backfill."""
    by_p = defaultdict(list)
    for comp, ms in log:
        p = max(comp)
        if len(comp) > 1 and p in alone:
            by_p[p].append(ms / alone[p])
    return {p: statistics.median(v) for p, v in sorted(by_p.items())}, len([1 for c, _ in log if len(c) > 1]), len(log)
