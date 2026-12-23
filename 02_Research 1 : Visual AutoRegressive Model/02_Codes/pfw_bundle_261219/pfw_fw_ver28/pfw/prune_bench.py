"""Throughput with REAL token pruning.  N requests are all waiting at t=0; every (N, config, policy) is repeated --xreps times.

The scheduling (primary + backfill = cap:R, lockstep, no backfill = cap:1) is unchanged: pruning only makes every late-scale
item smaller, so more items fit next to the primary.  Memory does not grow with N: only `slots` requests are in flight, the
others wait as (text condition) only, and finished images are dropped.

    config comparison :  python -m pfw.prune_bench $ARGS8B --norm_backend triton --ns 32 --xreps 3
    N sweep           :  python -m pfw.prune_bench $ARGS8B --norm_backend triton --ns 1,2,4,8,16,32,64,128,256,512,1024 \
                             --keeps 0.5 --fills prev --policies cap:2048 --xreps 1
"""
import json
import os
import statistics as st
import time

import torch

from . import usagelog
from .bench import sync
from .common import build_parser, cleanup, encode_one, finalize_args, gib, is_oom, load_all, seq_tokens, small_kw, merge_kw
from .engine import MixedScaleEngine
from .policy import make_policy
from .prune_common import PROMPTS64, add_prune_args, configs_of, prune_requests


def run_timed(eng, requests, policy):
    sync()
    t0 = time.perf_counter()
    log = eng.run(requests, policy, log_steps=True, keep_images=False)       # ver19: keep the step log (one small list per step)
    sync()
    dt = time.perf_counter() - t0
    usagelog.mark_end(dt, len(requests), "engine")                           # ver13 (no-op unless PFW_USAGE_LOG is set)
    run_timed.last_comp = step_composition(log)                              # ver19
    return dt


def step_composition(log):
    """ver19: {"12": 31, "12,3": 4, ...} = how many steps held exactly these scales (most advanced first)."""
    comp = {}
    for stp in log:
        k = ",".join(str(si) for si in sorted((x[1] for x in stp), reverse=True))
        comp[k] = comp.get(k, 0) + 1
    return comp


def main():
    p = add_prune_args(build_parser())
    p.add_argument("--ns", type=str, default="32", help="request counts, e.g. 1,2,4,...,1024")
    p.add_argument("--xreps", type=int, default=3)
    p.add_argument("--skip_full", type=int, default=0, help="1 = do not run the unpruned reference again")
    p.set_defaults(policies="cap:1,cap:2048,lockstep", out_dir="pfw_out/prune_bench", prompts=PROMPTS64)
    args = finalize_args(p.parse_args())
    ns = [int(x) for x in args.ns.split(",") if x]
    cfgs = configs_of(args)
    if args.skip_full:
        cfgs = cfgs[1:]
    specs = [x for x in args.policies.split(",") if x]
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"[prunebench] GPU={torch.cuda.get_device_name(0)} N={ns} reps={args.xreps} "
          f"configs={[c[0] for c in cfgs]} policies={specs} norm={args.norm_backend}", flush=True)
    tok, enc, vae, model, sched = load_all(args)
    usagelog.start()                                                          # ver13
    uniq = [l.strip() for l in open(args.prompts) if l.strip()]
    uconds = [encode_one(tok, enc, pr) for pr in uniq]                        # every prompt encoded once, reused cyclically
    del enc, tok
    cleanup()
    Lmax = seq_tokens(sched)
    kv_req = MixedScaleEngine.kv_bytes_per_request(model, Lmax)
    slots = args.slots or max(1, int((torch.cuda.mem_get_info()[0] - args.reserve_gib * 2 ** 30) // kv_req))   # --slots 3 = at most 3 requests in flight (like the original's batch limit)
    eng = MixedScaleEngine(model, vae, slots=slots, max_seq_tokens=Lmax, attn_backend=args.attn_backend,
                           norm_backend=args.norm_backend, qkv_backend=args.qkv_backend, vae_backend=args.vae_backend, **small_kw(args, sched, model, slots), **merge_kw(args, sched))
    print(f"[prunebench] slots={slots} (big) small_slots={eng.n_small} (up to scale {args.small_last}, {eng.Lsmall} tokens) attn={eng.attn_backend}", flush=True)
    rows, t_start = [], time.perf_counter()
    for cfg in cfgs:                                                          # warm-up of every shape, not timed
        for spec in specs:
            run_timed(eng, prune_requests(uconds[:2], sched, args, cfg), make_policy(spec, len(sched), slots))
    for N in ns:
        conds = [uconds[i % len(uconds)] for i in range(N)]
        for cfg in cfgs:
            name, keep, fill = cfg[0], cfg[1], cfg[2]
            for spec in specs:
                secs, status, comp = [], "ok", {}
                try:
                    for _ in range(args.xreps):
                        torch.cuda.reset_peak_memory_stats()
                        secs.append(run_timed(eng, prune_requests(conds, sched, args, cfg), make_policy(spec, len(sched), slots)))
                        comp = run_timed.last_comp                            # ver19: same for every repetition (the schedule is deterministic)
                except Exception as e:                                        # noqa: BLE001
                    if not is_oom(e):
                        raise
                    status = "OOM"
                if status == "OOM" or not secs:
                    rows.append(dict(N=N, config=name, keep=keep, fill=fill, policy=spec, status="OOM", img_s=None))
                    print(f"N={N:<5} {name:10s} {spec:9s} OOM", flush=True)
                    raise SystemExit("OOM: the engine state is not recoverable, stop here")
                ips = [N / s for s in secs]
                rows.append(dict(N=N, config=name, keep=keep, fill=fill, policy=spec, secs=secs, img_s=st.mean(ips),
                                 std=st.stdev(ips) if len(ips) > 1 else 0.0, peak_gib=gib(torch.cuda.max_memory_allocated()),
                                 slots=slots, small_slots=eng.n_small, status="ok", norm=args.norm_backend, steps=sum(comp.values()),
                                 steps_with_backfill=sum(c for k, c in comp.items() if "," in k), comp=comp))
                print(f"N={N:<5} {name:10s} {spec:9s} {rows[-1]['img_s']:.4f} img/s  std {rows[-1]['std']:.4f}  "
                      f"peak {rows[-1]['peak_gib']:.1f} GiB  n={len(ips)}", flush=True)
                json.dump(dict(rows=rows), open(os.path.join(args.out_dir, "prune_bench.json"), "w"), indent=1)
        print(f"[prunebench] N={N} done, {(time.perf_counter() - t_start) / 60:.0f} min elapsed", flush=True)

    def g(N, name, spec):
        return next(x for x in rows if x["N"] == N and x["config"] == name and x["policy"] == spec)
    cols = [(c[0], spec) for c in cfgs for spec in specs]
    print("\n| N | " + " | ".join(f"{n_} {s_}" for n_, s_ in cols) + " | peak GiB |")
    print("|---:|" + "---:|" * (len(cols) + 1))
    for N in ns:
        print(f"| {N} | " + " | ".join(f"{g(N, n_, s_)['img_s']:.3f}" for n_, s_ in cols)
              + f" | {max(g(N, n_, s_)['peak_gib'] for n_, s_ in cols):.1f} |")


if __name__ == "__main__":
    main()
