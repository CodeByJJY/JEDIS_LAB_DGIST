"""Where does the GPU time of ONE original-Infinity image go, per scale?  (~2 min; original code is NOT modified)

Method (concepts):
  * torch.profiler records every GPU kernel with its start time and duration (CUPTI).
  * A forward pre-hook on model.head (called once per scale by the original) launches a ~1 us marker kernel
    (torch.cuda._sleep) so the trace shows where each scale ends.  Segment k = head+sampling of scale k-1 + blocks of scale k;
    the last segment = head+sampling of the last scale + VAE decode (same convention as profile_scales.py).
  * Each kernel is put in a category by its name: gemm (matmul), attn (attention), mem (memcpy/memset), glue (everything else:
    LayerNorm, scale/shift, residual add, GELU, RoPE, softmax/sampling, dtype casts ...).
  * busy% = sum of kernel durations / segment wall time.  100 - busy% = the GPU sat idle (launch gaps / CPU-bound).

    cd <Infinity root> && python -m pfw.profile_kernels <original Infinity args> --prof_B 1
"""
import bisect
import json
import os
import re
from collections import defaultdict

import torch
from torch.profiler import ProfilerActivity, profile

from .common import batch_conds, build_parser, cleanup, encode_one, finalize_args, load_all, orig_infer, read_prompts

ATTN = re.compile(r"fmha|flash|attention|attn|sdpa", re.I)           # checked BEFORE gemm: cutlass-based fmha kernels contain "cutlass"
GEMM = re.compile(r"gemm|nvjet|cutlass|cublas|xmma|wgmma|gemv|matmul", re.I)
GPU_CATS = ("kernel", "gpu_memcpy", "gpu_memset")


def categorize(name, cat):
    if cat in ("gpu_memcpy", "gpu_memset"):
        return "mem"
    if ATTN.search(name):
        return "attn"
    if GEMM.search(name):
        return "gemm"
    return "glue"


def analyze(events):
    """events: chrome-trace dicts. Returns (rows per segment, totals per category, top kernels)."""
    ev = sorted((e for e in events if e.get("cat") in GPU_CATS and "dur" in e), key=lambda e: e["ts"])
    markers = [e for e in ev if e["cat"] == "kernel" and "spin" in e["name"].lower()]
    ev = [e for e in ev if e not in markers] if markers else ev
    mts = [m["ts"] for m in markers]
    t0, t1 = ev[0]["ts"], max(e["ts"] + e["dur"] for e in ev)
    bounds = [t0] + mts + [t1]                                       # segment k = [bounds[k], bounds[k+1])
    nseg = len(bounds) - 1
    seg = [defaultdict(float) for _ in range(nseg)]
    tot, top = defaultdict(float), defaultdict(lambda: [0.0, 0, ""])
    for e in ev:
        c = categorize(e["name"], e["cat"])
        k = min(bisect.bisect_right(mts, e["ts"]), nseg - 1)
        seg[k][c] += e["dur"]
        tot[c] += e["dur"]
        t = top[e["name"]]
        t[0] += e["dur"]; t[1] += 1; t[2] = c
    rows = []
    for k in range(nseg):
        wall = bounds[k + 1] - bounds[k]
        busy = sum(seg[k].values())
        rows.append(dict(seg=k, wall_ms=wall / 1e3, busy_pct=100 * busy / wall if wall else 0,
                         **{c: (100 * seg[k][c] / busy if busy else 0) for c in ("gemm", "attn", "glue", "mem")}))
    total_wall = t1 - t0
    return rows, dict(tot), total_wall, sorted(top.items(), key=lambda kv: -kv[1][0])[:12], len(markers)


def report(rows, tot, total_wall, top, nmark):
    busy = sum(tot.values())
    print(f"\n[markers found: {nmark}]  (expected 13 = one per scale)")
    print(f"{'segment':>8} {'wall ms':>9} {'busy %':>7} | {'gemm %':>7} {'attn %':>7} {'glue %':>7} {'mem %':>6}   (shares are of BUSY time)")
    for r in rows:
        print(f"{r['seg']:>8} {r['wall_ms']:9.1f} {r['busy_pct']:7.1f} | {r['gemm']:7.1f} {r['attn']:7.1f} {r['glue']:7.1f} {r['mem']:6.1f}")
    print(f"\nTOTAL wall {total_wall / 1e3:.0f} ms, GPU busy {100 * busy / total_wall:.1f}%  |  " +
          "  ".join(f"{c} {100 * tot.get(c, 0) / busy:.1f}%" for c in ("gemm", "attn", "glue", "mem")))
    print("\nTop kernels (total ms, calls, category):")
    for name, (t, n, c) in top:
        print(f"  {t / 1e3:8.1f} ms  {n:6d}  {c:5s}  {name[:110]}")


def main():
    p = build_parser()
    p.add_argument("--prof_B", type=int, default=1)
    args = finalize_args(p.parse_args())
    os.makedirs(args.out_dir, exist_ok=True)
    tok, enc, vae, model, sched = load_all(args)
    B = args.prof_B
    conds = [encode_one(tok, enc, pr) for pr in read_prompts(args)[:B]]
    del enc, tok
    cleanup()
    cond = batch_conds(conds)
    for _ in range(2):                                                # warm-up (compile / autotune / allocator), not profiled
        orig_infer(model, vae, sched, cond, B, 0, args)
    torch.cuda.synchronize()
    hook = model.head.register_forward_pre_hook(lambda _m, _i: torch.cuda._sleep(2000))
    trace = os.path.join(args.out_dir, f"trace_B{B}.json")
    try:
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            orig_infer(model, vae, sched, cond, B, 100, args)
            torch.cuda.synchronize()
    finally:
        hook.remove()
    prof.export_chrome_trace(trace)
    events = json.load(open(trace))["traceEvents"]
    rows, tot, wall, top, nm = analyze(events)
    print(f"\n===== original Infinity, B={B}, one run, GPU={torch.cuda.get_device_name(0)} =====")
    report(rows, tot, wall, top, nm)
    json.dump(dict(B=B, rows=rows, totals=tot, wall_us=wall, markers=nm), open(os.path.join(args.out_dir, f"profile_kernels_B{B}.json"), "w"), indent=1)
    os.remove(trace)


if __name__ == "__main__":
    main()
