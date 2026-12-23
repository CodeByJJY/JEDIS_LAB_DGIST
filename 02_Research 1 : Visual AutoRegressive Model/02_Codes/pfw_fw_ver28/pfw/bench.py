"""Throughput table: ORIGINAL static batching at increasing batch (until OOM)  vs  our packed engine.

Scenario (a): N requests are all waiting at t=0.  Timed region = from "all requests ready" to "all N images
decoded" (T5 text encoding excluded for both; VAE decode included for both).  Same prompts, same seeds.

    cd <Infinity root> && python -m pfw.bench <original Infinity args> --n_req 12 ...
"""
import json
import os
import time

import torch

from .common import (batch_conds, build_parser, cleanup, encode_one, finalize_args, gib, is_oom, load_all,
                     orig_infer, read_prompts, save_img, seq_tokens)
from .engine import MixedScaleEngine, Request
from .policy import make_policy


def sync():
    torch.cuda.synchronize()


def run_original(model, vae, sched, conds, B, args, warm=True):
    """N requests in waves of B (static batching). Returns (seconds, images of first wave) or raises OOM."""
    N = len(conds)
    if warm:        # torch.compile / autotune / allocator warm-up for EVERY wave size that occurs (B and the remainder), not timed
        for wb in sorted({min(B, N), N % B or B}, reverse=True):
            orig_infer(model, vae, sched, batch_conds(conds[:wb]), wb, 0, args)
        sync()
    torch.cuda.reset_peak_memory_stats()
    first = None
    t0 = time.perf_counter()
    for w, a in enumerate(range(0, N, B)):
        wave = conds[a:a + B]
        img = orig_infer(model, vae, sched, batch_conds(wave), len(wave), args.seed + a, args)
        if w == 0:
            first = img[:1].clone()
    sync()
    return time.perf_counter() - t0, first


def make_requests(conds, sched, args):
    keep = None
    if getattr(args, "late_keep", 1.0) < 1.0:                   # timing experiment: fewer rows in the late scales
        keep = [1.0] * args.late_from + [args.late_keep] * (len(sched) - args.late_from)
    return [Request(rid=i, text_cond=c, scale_schedule=sched, cfg=args.cfg, tau=args.tau, seed=args.seed + i,
                    top_k=args.top_k, top_p=args.top_p, keep=keep) for i, c in enumerate(conds)]


def main():
    args = finalize_args(build_parser().parse_args())
    out = args.out_dir
    os.makedirs(out, exist_ok=True)
    dev = torch.cuda.get_device_name(0)
    print(f"[bench] GPU={dev}  total={gib(torch.cuda.get_device_properties(0).total_memory):.1f} GiB")

    tok, enc, vae, model, sched = load_all(args)
    prompts = read_prompts(args)
    conds = [encode_one(tok, enc, p) for p in prompts]
    del enc, tok
    cleanup()
    N = len(conds)
    Lmax = seq_tokens(sched)
    weights_gib = gib(torch.cuda.memory_allocated())
    print(f"[bench] N={N} scales={len(sched)} tokens/request={Lmax}  resident (model+VAE) = {weights_gib:.1f} GiB")

    rows, images = [], {}

    # ------------------------------------------------------------------ ORIGINAL, static batching
    max_ok = 0
    for B in [int(b) for b in args.orig_batches.split(",") if b]:
        B = min(B, N)
        oom, res = False, None
        try:
            runs = []
            for _ in range(max(1, args.reps)):
                runs.append(run_original(model, vae, sched, conds, B, args))
            secs = sorted(r[0] for r in runs)
            res = (secs[len(secs) // 2], runs[0][1])             # median seconds, first image
            if len(runs) > 1:
                print(f"[original B={B}] reps (s, sorted): " + " ".join(f"{x:.2f}" for x in secs))
        except Exception as e:                                   # noqa: BLE001
            if not is_oom(e):
                raise
            oom = True
        if oom:                                                  # cleanup AFTER the except block so the traceback frames are gone
            cleanup(model)                                       # also drops the original's leaked KV caches
            rows.append(dict(system="original", config=f"B={B}", sec=None, img_s=None, peak_gib=None, status="OOM"))
            print(f"[original B={B:<2}] OOM -> stop the sweep (max working batch = {max_ok})")
            break
        sec, first = res
        peak = gib(torch.cuda.max_memory_allocated())
        rows.append(dict(system="original", config=f"B={B}", sec=sec, img_s=N / sec, peak_gib=peak, status="ok"))
        images[f"orig_B{B}"] = first
        max_ok = B
        print(f"[original B={B:<2}] {sec:7.2f}s  {N / sec:6.3f} img/s  peak {peak:.1f} GiB")
        cleanup(model)
    cleanup(model)

    # ------------------------------------------------------------------ ENGINE
    kv_req = MixedScaleEngine.kv_bytes_per_request(model, Lmax)
    free = torch.cuda.mem_get_info()[0]
    print(f"[engine] free DRAM before pool: {gib(free):.1f} GiB (resident model+VAE was {weights_gib:.1f} GiB)")
    auto_slots = max(1, int((free - args.reserve_gib * 2 ** 30) // kv_req))
    slots = min(N, args.slots or auto_slots)
    print(f"[engine] KV/request={gib(kv_req):.2f} GiB  free={gib(free):.1f} GiB  reserve={args.reserve_gib} GiB -> slots={slots}")

    for spec in [x for x in args.policies.split(",") if x]:
        s = slots
        done = False
        while s >= 1 and not done:
            eng, oom = None, False
            try:
                eng = MixedScaleEngine(model, vae, slots=s, max_seq_tokens=Lmax, attn_backend=args.attn_backend,
                                       norm_backend=args.norm_backend)
                warm = make_requests(conds[:min(2, N)], sched, args)            # warm-up (not timed)
                eng.run(warm, make_policy("lockstep", len(sched), s), log_steps=False)
                sync()
                secs = []
                for _ in range(max(1, args.ereps)):
                    reqs = make_requests(conds, sched, args)
                    torch.cuda.reset_peak_memory_stats()
                    t0 = time.perf_counter()
                    log = eng.run(reqs, make_policy(spec, len(sched), s))
                    sync()
                    secs.append(time.perf_counter() - t0)
                secs.sort()
                sec = secs[len(secs) // 2]
                if len(secs) > 1:
                    print(f"[engine {spec}] reps (s, sorted): " + " ".join(f"{x:.2f}" for x in secs))
                peak = gib(torch.cuda.max_memory_allocated())
                rows_m = [sum(2 * x[2] for x in st) for st in log]
                pol = make_policy(spec, len(sched), s).name
                rows.append(dict(system="engine", config=f"{pol} slots={s}", sec=sec, img_s=N / sec, peak_gib=peak,
                                 status="ok", steps=len(log), mean_rows=sum(rows_m) / len(rows_m), attn=eng.attn_backend))
                images[f"engine_{spec.replace(':', '')}"] = reqs[0].image
                print(f"[engine {spec:10s} slots={s}] {sec:7.2f}s  {N / sec:6.3f} img/s  steps={len(log)} "
                      f"mean M={sum(rows_m) / len(rows_m):.0f} rows  peak {peak:.1f} GiB  attn={eng.attn_backend}")
                done = True
            except Exception as e:                               # noqa: BLE001
                if not is_oom(e):
                    raise
                oom = True
            if oom:
                print(f"[engine {spec} slots={s}] OOM -> retry with slots={s - 1}")
                eng = None
                cleanup()
                s -= 1
        if not done:
            rows.append(dict(system="engine", config=spec, sec=None, img_s=None, peak_gib=None, status="OOM"))
        eng = None
        cleanup()

    # ------------------------------------------------------------------ report
    ok_orig = [r for r in rows if r["system"] == "original" and r["status"] == "ok"]
    base = ok_orig[-1] if ok_orig else None                       # original at its max working batch
    best_orig = max(ok_orig, key=lambda r: r["img_s"]) if ok_orig else None
    lines = [f"# Throughput: {dev}, N={N} requests (all waiting at t=0), {len(sched)} scales, 1024x1024, T5 excluded",
             "",
             "| system | config | total s | img/s | speedup vs original max batch | peak GiB | status |",
             "|---|---|---:|---:|---:|---:|---|"]
    for r in rows:
        sp = f"{r['img_s'] / base['img_s']:.2f}x" if (base and r["img_s"]) else "-"
        lines.append(f"| {r['system']} | {r['config']} | {r['sec']:.2f} | {r['img_s']:.3f} | {sp} | {r['peak_gib']:.1f} | {r['status']} |"
                     if r["sec"] else f"| {r['system']} | {r['config']} | - | - | - | - | {r['status']} |")
    if base:
        lines += ["", f"baseline = original at its max working batch ({base['config']}); best original = {best_orig['config']}"]
    md = "\n".join(lines)
    print("\n" + md)
    with open(os.path.join(out, "results.md"), "w") as f:
        f.write(md + "\n")
    json.dump(dict(gpu=dev, n_req=N, rows=rows, args={k: str(v) for k, v in vars(args).items()}),
              open(os.path.join(out, "results.json"), "w"), indent=1)
    if args.save_images:
        for k, v in images.items():
            if v is not None:
                save_img(v, os.path.join(out, f"{k}.jpg"))
        print(f"[bench] wrote {out}/results.md, results.json, sample images")


if __name__ == "__main__":
    main()
