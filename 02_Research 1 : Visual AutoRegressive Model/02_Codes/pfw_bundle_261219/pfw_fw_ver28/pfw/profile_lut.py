"""Latency & Resource Profiling for the Lookup Table (ver14).

What a "step" is: the engine takes the rows of the selected requests and sends them once through the 40 blocks.
This program runs every step composition that can occur with 2 KV slots,
    alone  (p)      : one request at scale p                      p = 0..12
    pair   (p, s)   : a request at scale p and one at scale s     s <= p
and records for every step: start time, end time, peak GPU memory.  The GPU is synchronised before and after every
step so that the time really belongs to that step.  Run it once plainly (latency) and once under nsys (the report
script then reads SM / DRAM-bandwidth usage inside every step's time window).

Before every run the GPU is left idle for --gap seconds.  The idle gaps are how the report script lines up this
program's clock with the nsys clock (the first GPU activity after each gap is the start of a run).

    python -m pfw.profile_lut $ARGS8B --norm_backend orig --reps 3 --out_dir lut/orig/plain
"""
import json
import os
import time
from collections import deque

import torch

from .bench import make_requests
from .common import build_parser, cleanup, encode_one, finalize_args, gib, load_all, read_prompts, seq_tokens, merge_kw
from .engine import MixedScaleEngine
from .policy import Lockstep, Stagger


def run_logged(eng, requests, policy, gap, rec, run_id, kind, rep):
    torch.cuda.synchronize()
    time.sleep(gap)                                                           # GPU idle: alignment mark for nsys
    waiting, active, step = deque(requests), [], 0
    t_run = time.perf_counter()
    while waiting or active:
        for _ in range(policy.n_admit(step, active, waiting, len(eng.free_slots))):
            r = waiting.popleft()
            eng.admit(r)
            active.append(r)
        run = policy.select(step, active)
        comp = sorted((r.si for r in run), reverse=True)                      # scales in this step, primary first
        rows = sum(2 * r.next_tokens() for r in run)                          # 2 = the two CFG streams
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        eng.step(run)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        rec.append(dict(run=run_id, kind=kind, rep=rep, step=step, comp=comp, rows=rows, t_run=t_run, t0=t0, t1=t1,
                        peak=torch.cuda.max_memory_allocated(), alloc=torch.cuda.memory_allocated()))
        for r in [r for r in active if r.done]:
            eng.release(r)
            r.image = None
        active = [r for r in active if not r.done]
        step += 1


def main():
    p = build_parser()
    p.add_argument("--gap", type=float, default=0.5, help="idle seconds before every run")
    p.set_defaults(out_dir="lut/plain", reps=3)                               # --reps already exists in the common parser (ver16)
    args = finalize_args(p.parse_args())
    args.n_req = 2
    os.makedirs(args.out_dir, exist_ok=True)
    tok, enc, vae, model, sched = load_all(args)
    conds = [encode_one(tok, enc, pr) for pr in read_prompts(args)]
    del enc, tok
    cleanup()
    S, Lmax = len(sched), seq_tokens(sched)
    eng = MixedScaleEngine(model, vae, slots=2, max_seq_tokens=Lmax, attn_backend=args.attn_backend, norm_backend=args.norm_backend,
                           **merge_kw(args, sched))   # ver28
    total = torch.cuda.get_device_properties(0).total_memory
    print(f"[lut] GPU={torch.cuda.get_device_name(0)} total={gib(total):.1f} GiB  norm={args.norm_backend} attn={eng.attn_backend} "
          f"scales={S} reps={args.reps}", flush=True)
    rec, run_id, t_all = [], 0, time.perf_counter()
    for rep in range(args.reps):
        plan = [("alone", 1, Lockstep()), ("same", 2, Lockstep())] + [(f"stagger{d}", 2, Stagger(d, S, 2)) for d in range(1, S)]
        for kind, n, pol in plan:
            run_logged(eng, make_requests(conds[:n], sched, args), pol, args.gap, rec, run_id, kind, rep)
            run_id += 1
        print(f"[lut] rep {rep} done: {run_id} runs, {len(rec)} steps, {(time.perf_counter() - t_all) / 60:.1f} min", flush=True)
        json.dump(dict(gpu=torch.cuda.get_device_name(0), total_bytes=total, norm=args.norm_backend, reps=args.reps, gap=args.gap,
                       tokens=[int(t * h * w) for t, h, w in sched],
                       t_wall=time.time(), t_perf=time.perf_counter(), steps=rec),
                  open(os.path.join(args.out_dir, "steps.json"), "w"))
    torch.cuda.synchronize()
    time.sleep(args.gap)
    print(f"N={run_id} runs  LUT profiling DONE  ({len(rec)} steps)", flush=True)


if __name__ == "__main__":
    main()
