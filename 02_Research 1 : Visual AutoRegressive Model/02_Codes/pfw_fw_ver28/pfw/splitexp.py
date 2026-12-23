"""Which reduction makes batching / backfill pay off:  fewer ROWS (token pruning)  or  a shorter KV cache (KV compression)?

ver03 keepexp shrank both together.  Here they are separated (timing only, images are meaningless, NO quality result):
    both   rows AND KV shrink at scales >= --late_from                  (= ver03 keepexp)
    rows   only the first keep*L tokens go through the 40 blocks, the KV cache still grows by the full L
           -> GEMM / FFN / glue work shrinks, attention still reads the full-length cache          (pruning without a shorter cache)
    kv     all L tokens are computed, but only keep*L of them stay in the cache for LATER scales (scales >= --late_from)
           -> only self-attention over the cache shrinks                                           (KV compression of the late scales)
    kvall  like kv, applied to EVERY scale                                                         (KV compression of the whole cache)
Every (mode, keep, policy) is run --reps times on the same N requests; mean / std / min / max are reported.

    cd <Infinity root> && python -m pfw.splitexp $ARGS8B --norm_backend triton --n 32 --keeps 0.5,0.25 --reps 10
"""
import json
import os
import statistics as st
import time

import torch

from .bench import sync
from .common import build_parser, cleanup, encode_one, finalize_args, gib, load_all, read_prompts, seq_tokens
from .engine import MixedScaleEngine, Request
from .policy import make_policy


def keep_lists(mode, keep, n_scales, late_from):
    """-> (keep per scale for the computed rows, kv_keep per scale for the cache growth)"""
    late = [keep if i >= late_from else 1.0 for i in range(n_scales)]
    if mode == "full":
        return None, None
    if mode == "both":
        return late, None                       # cache grows by the computed rows
    if mode == "rows":
        return late, [1.0] * n_scales           # cache grows by the full scale
    if mode == "kv":
        return None, late
    if mode == "kvall":
        return None, [keep] * n_scales
    raise ValueError(mode)


def make_requests(conds, sched, args, mode, keep):
    k, kv = keep_lists(mode, keep, len(sched), args.late_from)
    return [Request(rid=i, text_cond=c, scale_schedule=sched, cfg=args.cfg, tau=args.tau, seed=args.seed + i,
                    top_k=args.top_k, top_p=args.top_p, keep=k, kv_keep=kv) for i, c in enumerate(conds)]


def run_timed(eng, requests, policy):
    sync()
    t0 = time.perf_counter()
    eng.run(requests, policy, log_steps=False)
    sync()
    return time.perf_counter() - t0


def main():
    p = build_parser()
    p.add_argument("--n", type=int, default=32, help="number of waiting requests")
    p.add_argument("--keeps", type=str, default="0.5,0.25")
    p.add_argument("--modes", type=str, default="both,rows,kv,kvall")
    p.add_argument("--xreps", type=int, default=10, help="timed repetitions of every (mode, keep, policy)")
    p.set_defaults(policies="cap:1,cap:2048,lockstep", out_dir="pfw_out/splitexp")
    args = finalize_args(p.parse_args())
    args.n_req = args.n
    keeps = [float(x) for x in args.keeps.split(",")]
    modes = [x for x in args.modes.split(",") if x]
    specs = [x for x in args.policies.split(",") if x]
    configs = [("full", 1.0)] + [(m, k) for m in modes for k in keeps]
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"[splitexp] GPU={torch.cuda.get_device_name(0)} N={args.n} reps={args.xreps} late_from=S{args.late_from} "
          f"configs={configs} policies={specs} norm={args.norm_backend}", flush=True)

    tok, enc, vae, model, sched = load_all(args)
    conds = [encode_one(tok, enc, pr) for pr in read_prompts(args)]
    del enc, tok
    cleanup()
    Lmax = seq_tokens(sched)
    kv_req = MixedScaleEngine.kv_bytes_per_request(model, Lmax)
    slots = max(1, min(args.n, int((torch.cuda.mem_get_info()[0] - args.reserve_gib * 2 ** 30) // kv_req)))
    eng = MixedScaleEngine(model, vae, slots=slots, max_seq_tokens=Lmax, attn_backend=args.attn_backend,
                           norm_backend=args.norm_backend)
    for t in eng.k_cache + eng.v_cache:          # "rows" mode attends cache rows that were never written -> they must be finite
        t.zero_()
    print(f"[splitexp] slots={slots} attn={eng.attn_backend} full tokens/request={Lmax}", flush=True)

    rows, t_start = [], time.perf_counter()
    for ci, (mode, keep) in enumerate(configs):
        rq = make_requests(conds[:1], sched, args, mode, keep)[0]
        kvlen = 0
        for si in range(len(sched)):             # cache length a request ends with (per stream), for the table
            rq.si = si
            L = rq.full_tokens()
            kvlen += rq.next_tokens() if rq.kv_keep is None else max(1, int(round(L * rq.kv_keep[si])))
        for spec in specs:                       # warm-up for the new shapes, not timed
            run_timed(eng, make_requests(conds[:2], sched, args, mode, keep), make_policy(spec, len(sched), slots))
        for spec in specs:
            secs = []
            for _ in range(args.xreps):
                torch.cuda.reset_peak_memory_stats()
                secs.append(run_timed(eng, make_requests(conds, sched, args, mode, keep), make_policy(spec, len(sched), slots)))
            ips = [args.n / s for s in secs]
            rows.append(dict(mode=mode, keep=keep, policy=spec, secs=secs, img_s=st.mean(ips),
                             std=st.stdev(ips) if len(ips) > 1 else 0.0, lo=min(ips), hi=max(ips), kv_len=kvlen,
                             peak_gib=gib(torch.cuda.max_memory_allocated()), N=args.n, slots=slots))
            r = rows[-1]
            print(f"{mode:5s} keep={keep:<5} {spec:9s} {r['img_s']:.4f} img/s  std {r['std']:.4f}  "
                  f"[{r['lo']:.4f}, {r['hi']:.4f}]  n={len(ips)}", flush=True)
        json.dump(dict(rows=rows), open(os.path.join(args.out_dir, "splitexp.json"), "w"), indent=1)
        cleanup(model)
        el = time.perf_counter() - t_start
        print(f"[splitexp] {ci + 1}/{len(configs)} configs done, {el / 60:.0f} min elapsed", flush=True)

    def g(mode, keep, spec):
        return next(x for x in rows if x["mode"] == mode and x["keep"] == keep and x["policy"] == spec)
    has = all(s_ in specs for s_ in ("cap:1", "cap:2048", "lockstep"))
    print("\n| mode | keep | KV len | " + " | ".join(f"{s_} img/s (std)" for s_ in specs)
          + (" | cap:2048 / cap:1 | lockstep / cap:1 |" if has else " |"))
    print("|---|---:|---:|" + "---:|" * (len(specs) + (2 if has else 0)))
    for mode, keep in configs:
        cells = [f"{g(mode, keep, s_)['img_s']:.3f} ({g(mode, keep, s_)['std']:.3f})" for s_ in specs]
        extra = (f" | {g(mode, keep, 'cap:2048')['img_s'] / g(mode, keep, 'cap:1')['img_s']:.3f}"
                 f" | {g(mode, keep, 'lockstep')['img_s'] / g(mode, keep, 'cap:1')['img_s']:.3f} |") if has else " |"
        print(f"| {mode} | {keep} | {g(mode, keep, specs[0])['kv_len']} | " + " | ".join(cells) + extra)


if __name__ == "__main__":
    main()
