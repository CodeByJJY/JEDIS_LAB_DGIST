"""Throughput of the ORIGINAL code (static batch --orig_b) for a list of request counts.

    cd <Infinity root> && python -m pfw.orig_sweep $ARGS8B --ns 1,2,4,8,16,32,64,128,256,512,1024 --orig_b 3
"""
import json
import os
import statistics as st

import torch

from . import usagelog
from .bench import run_original
from .common import build_parser, cleanup, encode_one, finalize_args, gib, load_all
from .prune_common import PROMPTS64


def log_scales(model):
    """ver22: write one  P,<start>,<end>,S<i>  line per scale of the ORIGINAL code into the usage log.
    A scale starts when the first transformer block is entered; it ends when the next scale starts.  The last scale
    ends when the image is returned, so 'S12' also holds the VAE decode (same as the engine's last step)."""
    import time

    from . import bench
    st = dict(si=-1, t=0.0)

    def close(now):
        if st["si"] >= 0:
            usagelog.mark_step(st["t"], now, f"S{st['si']}")

    def pre(_m, _i):
        torch.cuda.synchronize()
        now = time.perf_counter()
        close(now)
        st["si"], st["t"] = st["si"] + 1, now

    model.unregistered_blocks[0].register_forward_pre_hook(pre)
    inner = bench.orig_infer

    def wrapped(*a, **k):
        st["si"] = -1
        out = inner(*a, **k)
        torch.cuda.synchronize()
        close(time.perf_counter())
        st["si"] = -1
        return out
    bench.orig_infer = wrapped


def main():
    p = build_parser()
    p.add_argument("--ns", type=str, default="1,2,4,8,16,32,64,128,256,512,1024")
    p.add_argument("--orig_b", type=int, default=3)
    p.add_argument("--xreps", type=int, default=1, help="ver19: timed repetitions per N (the warm-up is done once before them)")
    p.set_defaults(out_dir="pfw_out/orig_sweep", prompts=PROMPTS64)
    args = finalize_args(p.parse_args())
    os.makedirs(args.out_dir, exist_ok=True)
    tok, enc, vae, model, sched = load_all(args)
    usagelog.start()                                                          # ver13
    uconds = [encode_one(tok, enc, l.strip()) for l in open(args.prompts) if l.strip()]
    del enc, tok
    cleanup()
    print(f"[origsweep] GPU={torch.cuda.get_device_name(0)} B={args.orig_b}", flush=True)
    if usagelog.enabled():                                                    # ver22: usage runs only
        log_scales(model)
    rows = []
    for N in [int(x) for x in args.ns.split(",") if x]:
        conds = [uconds[i % len(uconds)] for i in range(N)]
        B = min(args.orig_b, N)
        secs = []
        for i in range(max(1, args.xreps)):                                   # ver19: repetitions, like the engine runs
            sec, _ = run_original(model, vae, sched, conds, B, args, warm=(i == 0))
            usagelog.mark_end(sec, N, 'original')                             # ver13: run_original ends right after its timed part
            secs.append(sec)
            cleanup(model)
        ips = [N / x for x in secs]
        sec = N / (sum(ips) / len(ips))
        rows.append(dict(N=N, B=B, sec=sec, secs=secs, img_s=sum(ips) / len(ips), std=st.stdev(ips) if len(ips) > 1 else 0.0,
                         peak_gib=gib(torch.cuda.max_memory_allocated())))
        print(f"N={N:<5} original B={B}  {rows[-1]['img_s']:.4f} img/s  std {rows[-1]['std']:.4f}  peak {rows[-1]['peak_gib']:.1f} GiB  n={len(ips)}", flush=True)
        json.dump(dict(rows=rows), open(os.path.join(args.out_dir, "orig_sweep.json"), "w"), indent=1)
        cleanup(model)
    print("\n| N | original B=%d img/s | peak GiB |\n|---:|---:|---:|" % args.orig_b)
    for r in rows:
        print(f"| {r['N']} | {r['img_s']:.3f} | {r['peak_gib']:.1f} |")


if __name__ == "__main__":
    main()
