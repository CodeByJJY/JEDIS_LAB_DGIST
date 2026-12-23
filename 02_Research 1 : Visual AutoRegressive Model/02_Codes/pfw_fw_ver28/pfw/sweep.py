"""Throughput vs number of waiting requests N: ORIGINAL (static batch B=3) vs engine policies, one process, results printed as soon as each point finishes.

    cd <Infinity root> && python -m pfw.sweep <original Infinity args> --n_list 1,2,4,8,16,32,64,128,256 --policies prime:7,lockstep

Per N:  (1) original with B=min(3,N)  ->  free its KV  ->  (2) build the engine KV pool  ->  (3) every policy  ->  free the pool.
(The original needs ~70 GiB at B=3 and the pool ~56 GiB, so they cannot be resident together.)
Repetitions: 2 for N<=16, 1 for larger N (a 256-image run already takes ~8 min); the median is reported.
"""
import json
import os
import statistics
import time

import torch

from .bench import make_requests, run_original, sync
from .common import build_parser, cleanup, encode_one, finalize_args, gib, load_all, read_prompts, seq_tokens
from .engine import MixedScaleEngine
from .calib import calibrate, print_table, slowdown, timed_run
from .policy import make_policy


def reps_for(n):
    return 2 if n <= 16 else 1


def timed(fn, reps):
    secs = []
    for _ in range(reps):
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        fn()
        sync()
        secs.append(time.perf_counter() - t0)
    return statistics.median(secs), gib(torch.cuda.max_memory_allocated())


def main():
    p = build_parser()
    p.add_argument("--n_list", type=str, default="1,2,4,8,16,32,64,128,256")
    p.add_argument("--skip_orig", action="store_true", help="skip the original B=3 runs (engine policies only)")
    args = finalize_args(p.parse_args())
    ns = [int(x) for x in args.n_list.split(",")]
    args.n_req = max(ns)
    os.makedirs(args.out_dir, exist_ok=True)
    out_json = os.path.join(args.out_dir, "sweep.json")
    print(f"[sweep] GPU={torch.cuda.get_device_name(0)} N list={ns} policies={args.policies}", flush=True)

    tok, enc, vae, model, sched = load_all(args)
    conds_all = [encode_one(tok, enc, pr) for pr in read_prompts(args)]
    del enc, tok
    cleanup()
    Lmax = seq_tokens(sched)
    kv_req = MixedScaleEngine.kv_bytes_per_request(model, Lmax)
    specs = [x for x in args.policies.split(",") if x]

    if not args.skip_orig:
        for B in (1, 2, 3):                                   # one-time warm-up of every wave size the original will see
            run_original(model, vae, sched, conds_all[:B], B, args, warm=True)
        cleanup(model)

    calib = None
    if any(x.startswith("fit") for x in specs):             # step-time calibration (once, on a 2-slot engine)
        eng2 = MixedScaleEngine(model, vae, slots=2, max_seq_tokens=Lmax, attn_backend=args.attn_backend,
                                norm_backend=args.norm_backend)
        eng2.run(make_requests(conds_all[:2], sched, args), make_policy("lockstep", len(sched), 2), log_steps=False)
        t0 = time.perf_counter()
        calib = calibrate(eng2, lambda n: make_requests(conds_all[:n], sched, args), len(sched))
        print(f"[calib] done in {time.perf_counter() - t0:.0f}s", flush=True)
        print_table(*calib, [int(h * w) for _, h, w in sched])
        json.dump(dict(alone=calib[0], marg={f"{p},{s}": v for (p, s), v in calib[1].items()}),
                  open(os.path.join(args.out_dir, "calib.json"), "w"), indent=1)
        del eng2
        cleanup(model)
    diag_done = set()

    rows = []
    for N in ns:
        conds, reps = conds_all[:N], reps_for(N)
        B = min(3, N)
        if not args.skip_orig:
            sec, peak = timed(lambda: run_original(model, vae, sched, conds, B, args, warm=False), reps)
            cleanup(model)
            rows.append(dict(N=N, system="original", config=f"B={B}", sec=sec, img_s=N / sec, peak_gib=peak, reps=reps))
            print(f"N={N:<4} original B={B}        {sec:8.2f}s {N / sec:6.3f} img/s  peak {peak:5.1f} GiB  (reps={reps})", flush=True)

        slots = max(1, min(N, int((torch.cuda.mem_get_info()[0] - args.reserve_gib * 2 ** 30) // kv_req)))
        eng = MixedScaleEngine(model, vae, slots=slots, max_seq_tokens=Lmax, attn_backend=args.attn_backend,
                               norm_backend=args.norm_backend)
        eng.run(make_requests(conds_all[:min(2, N)], sched, args), make_policy("lockstep", len(sched), slots), log_steps=False)
        sync()
        for spec in specs:
            if spec.startswith("fit") and N >= 8 and spec not in diag_done:       # realised slowdown of the primary (once per spec)
                diag_done.add(spec)
                dlog = timed_run(eng, make_requests(conds[:10], sched, args), make_policy(spec, len(sched), slots, calib))
                per_p, n_bf, n_all = slowdown(dlog, calib[0])
                print(f"[diag] {spec}: steps with backfill {n_bf}/{n_all}; primary step time / alone, median per scale: "
                      + " ".join(f"p{p}:{v:.2f}" for p, v in per_p.items()), flush=True)
            try:
                sec, peak = timed(lambda: eng.run(make_requests(conds, sched, args), make_policy(spec, len(sched), slots, calib),
                                                  log_steps=False), reps)
            except Exception as e:                            # noqa: BLE001
                print(f"N={N:<4} engine {spec:10s} FAILED: {type(e).__name__}: {str(e)[:100]}", flush=True)
                continue
            rows.append(dict(N=N, system="engine", config=spec, slots=slots, sec=sec, img_s=N / sec, peak_gib=peak, reps=reps))
            print(f"N={N:<4} engine {spec:10s}    {sec:8.2f}s {N / sec:6.3f} img/s  peak {peak:5.1f} GiB  slots={slots}", flush=True)
        eng = None
        cleanup(model)
        json.dump(dict(rows=rows), open(out_json, "w"), indent=1)

    print("\n| N | system | config | img/s | vs original B=3 | peak GiB |\n|---:|---|---|---:|---:|---:|")
    for r in rows:
        o = next((x for x in rows if x["N"] == r["N"] and x["system"] == "original"), None)
        ratio = f"{r['img_s'] / o['img_s']:.2f}x" if o else "-"
        print(f"| {r['N']} | {r['system']} | {r['config']} | {r['img_s']:.3f} | {ratio} | {r['peak_gib']:.1f} |")


if __name__ == "__main__":
    main()
