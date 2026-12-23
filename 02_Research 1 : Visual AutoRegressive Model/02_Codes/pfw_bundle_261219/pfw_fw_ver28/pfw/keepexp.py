"""Go / no-go timing experiment:  does the pipeline (primary + backfill) gain MORE when the late scales are lighter?

Idea to test: token pruning shrinks the rows of the late scales (S9..S12 = 72% of the time).  Then (a) the primary leaves
room for other requests' small steps, and (b) the idle early scales are a bigger share of the total.  If so, the throughput
gain of "pipeline vs no pipeline" must GROW as the kept fraction `keep` shrinks.

For every keep in --keeps and every policy in --policies the SAME N requests are run end to end and timed:
    cap:1      no pipeline    : only the primary (most advanced request) runs; nothing is added to its step
    cap:2048   pipeline       : primary first, then other requests while the sum of rows <= 2048
    lockstep   static batching: `slots` requests move through the scales together (reference)
Timing only!  At scales >= --late_from only the first keep*L tokens go through the 40 blocks (engine.Request.keep); the
other tokens get zero logits so sampling / VAE work stays full size.  The images are meaningless - NO quality result.
An upper-bound-style approximation of real pruning (no token-selection overhead, equal rows for every request).

    cd <Infinity root> && python -m pfw.keepexp $ARGS8B --norm_backend triton --n 32 --keeps 1.0,0.75,0.5,0.25
"""
import json
import os
import time

import torch

from .bench import make_requests, sync
from .common import build_parser, cleanup, encode_one, finalize_args, gib, load_all, read_prompts, seq_tokens
from .engine import MixedScaleEngine
from .policy import make_policy


def run_timed(eng, requests, policy):
    sync()
    t0 = time.perf_counter()
    eng.run(requests, policy, log_steps=False)
    sync()
    return time.perf_counter() - t0


def main():
    p = build_parser()
    p.add_argument("--n", type=int, default=32, help="number of waiting requests")
    p.add_argument("--keeps", type=str, default="1.0,0.75,0.5,0.25", help="kept fraction of late-scale tokens, one run per value")
    p.set_defaults(policies="cap:1,cap:2048,lockstep", out_dir="pfw_out/keepexp")
    args = finalize_args(p.parse_args())
    args.n_req = args.n
    keeps = [float(x) for x in args.keeps.split(",")]
    specs = [x for x in args.policies.split(",") if x]
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"[keepexp] GPU={torch.cuda.get_device_name(0)} N={args.n} keeps={keeps} late_from=S{args.late_from} "
          f"policies={specs} norm={args.norm_backend}", flush=True)

    tok, enc, vae, model, sched = load_all(args)
    conds = [encode_one(tok, enc, pr) for pr in read_prompts(args)]
    del enc, tok
    cleanup()
    Lmax = seq_tokens(sched)
    kv_req = MixedScaleEngine.kv_bytes_per_request(model, Lmax)
    slots = max(1, min(args.n, int((torch.cuda.mem_get_info()[0] - args.reserve_gib * 2 ** 30) // kv_req)))
    eng = MixedScaleEngine(model, vae, slots=slots, max_seq_tokens=Lmax, attn_backend=args.attn_backend,
                           norm_backend=args.norm_backend)
    print(f"[keepexp] slots={slots}  full tokens/request={Lmax}", flush=True)
    rows_per_scale = [2 * h * w for _, h, w in sched]

    rows = []
    for keep in keeps:
        args.late_keep = keep
        kept = [int(round(r_ * (keep if i >= args.late_from else 1.0))) for i, r_ in enumerate(rows_per_scale)]
        print(f"[keepexp] keep={keep}: rows per scale (2 streams) = {kept}", flush=True)
        for spec in specs:                                     # warm-up (Triton / allocator for the new shapes), not timed
            run_timed(eng, make_requests(conds[:2], sched, args), make_policy(spec, len(sched), slots))
        for spec in specs:
            sec = run_timed(eng, make_requests(conds, sched, args), make_policy(spec, len(sched), slots))
            peak = gib(torch.cuda.max_memory_allocated())
            rows.append(dict(keep=keep, policy=spec, sec=sec, img_s=args.n / sec, peak_gib=peak, N=args.n, slots=slots))
            print(f"keep={keep:<5} {spec:9s} {sec:8.2f}s {args.n / sec:6.3f} img/s", flush=True)
        json.dump(dict(rows=rows), open(os.path.join(args.out_dir, "keepexp.json"), "w"), indent=1)
        cleanup(model)

    print("\n| keep | " + " | ".join(f"{s} img/s" for s in specs) + " | cap:2048 / cap:1 |\n|---:|" + "---:|" * (len(specs) + 1))
    for keep in keeps:
        r = {x["policy"]: x["img_s"] for x in rows if x["keep"] == keep}
        gain = f"{r['cap:2048'] / r['cap:1']:.3f}" if "cap:2048" in r and "cap:1" in r else "-"
        print(f"| {keep} | " + " | ".join(f"{r[s]:.3f}" for s in specs) + f" | {gain} |")


if __name__ == "__main__":
    main()
