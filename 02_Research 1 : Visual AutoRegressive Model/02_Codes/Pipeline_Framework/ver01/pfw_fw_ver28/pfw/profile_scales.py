"""Where does the time go?  (cause analysis for the throughput table; ~5 min on the GPU)

  1. ORIGINAL per-scale wall time at B=1 and B=3 (forward pre-hook on model.head, which the original calls
     once per scale; the original code is NOT modified).
  2. ENGINE per-step time, solo (1 request, 1 slot) -> directly comparable per scale with (1).
  3. ENGINE per-step time in a mixed run (stagger / lockstep) -> time per row as a function of rows per step M.
     If ms/row stays flat as M grows, the GPU is compute-bound and packing cannot help; if ms/row falls
     with M, packing helps exactly where it does.

    cd <Infinity root> && python -m pfw.profile_scales <original Infinity args> --n_req 12 --slots 5
"""
import json
import os
import statistics

import torch

from .bench import make_requests, sync
from .common import (batch_conds, build_parser, cleanup, encode_one, finalize_args, load_all, orig_infer,
                     read_prompts, seq_tokens)
from .engine import MixedScaleEngine
from .policy import make_policy


def _ev():
    e = torch.cuda.Event(enable_timing=True)
    e.record()
    return e


@torch.no_grad()
def orig_scale_ms(model, vae, sched, conds, B, args, reps=3):
    """ms per scale of the original autoregressive_infer_cfg (median over reps).
    interval i = [head call i-1 .. head call i] = (head+sampling of scale i-1) + transformer blocks of scale i;
    interval 0 = [start .. head call 0]; the last scale additionally gets the tail [head call 12 .. end] (head + sampling + VAE decode)."""
    evs = []
    hook = model.head.register_forward_pre_hook(lambda _m, _i: evs.append(_ev()))
    n = len(sched)
    try:
        cond = batch_conds(conds[:B])
        orig_infer(model, vae, sched, cond, B, 0, args)          # warm-up (compile / autotune), not timed
        sync()
        runs = []
        for r in range(reps):
            evs.clear()
            t0 = _ev()
            orig_infer(model, vae, sched, cond, B, 100 + r, args)
            t1 = _ev()
            sync()
            assert len(evs) == n, f"expected {n} head calls per image, got {len(evs)}"
            pts = [t0] + evs + [t1]
            iv = [pts[i].elapsed_time(pts[i + 1]) for i in range(len(pts) - 1)]      # n+1 intervals
            runs.append(iv[:n - 1] + [iv[n - 1] + iv[n]])
    finally:
        hook.remove()
    return [statistics.median(c) for c in zip(*runs)]


@torch.no_grad()
def engine_steps(model, vae, sched, conds, args, slots, spec, norm_backend="torch", n_req=None):
    """Run the engine and time every step. Returns [(ms, [(rid, scale_idx, tokens), ...]), ...]."""
    Lmax = seq_tokens(sched)
    eng = MixedScaleEngine(model, vae, slots=slots, max_seq_tokens=Lmax, attn_backend=args.attn_backend,
                           norm_backend=norm_backend)
    pairs, real_step = [], eng.step

    def timed(items, advance=True):
        a = _ev()
        out = real_step(items, advance)
        pairs.append((a, _ev()))
        return out

    eng.run(make_requests(conds[:min(2, len(conds))], sched, args), make_policy("lockstep", len(sched), slots),
            log_steps=False)                                       # warm-up, not timed
    sync()
    eng.step = timed
    reqs = make_requests(conds[:n_req or len(conds)], sched, args)
    log = eng.run(reqs, make_policy(spec, len(sched), slots))
    sync()
    assert len(log) == len(pairs), "step log and timing out of sync"
    return [(a.elapsed_time(b), items) for (a, b), items in zip(pairs, log)]


def solo_scale_ms(steps, n_scales):
    """steps from a slots=1 lockstep run: each step holds exactly one item -> ms per scale, median over requests."""
    per = [[] for _ in range(n_scales)]
    for ms, items in steps:
        assert len(items) == 1
        per[items[0][1]].append(ms)
    return [statistics.median(p) for p in per]


def m_buckets(steps, edges=(1000, 3000, 6000, 10000)):
    """group mixed-run steps by rows-per-step M (= 2*tokens summed over items): (label, n_steps, total_ms, ms_per_1k_rows)."""
    names = [f"M<={edges[0]}"] + [f"{a}<M<={b}" for a, b in zip(edges, edges[1:])] + [f"M>{edges[-1]}"]
    acc = [[0, 0.0, 0] for _ in names]
    for ms, items in steps:
        M = sum(2 * t for _, _, t in items)
        k = sum(M > e for e in edges)
        acc[k][0] += 1
        acc[k][1] += ms
        acc[k][2] += M
    return [(nm, n, tot, (1000 * tot / rows if rows else float("nan"))) for nm, (n, tot, rows) in zip(names, acc) if n]


def scale_table(title, ms_list, tokens, lines, imgs=1):
    tot = sum(ms_list)
    lines += [f"### {title}  (total {tot / 1000:.3f} s)", "",
              "| scale | tokens | ms | % of total | ms per 1k rows |", "|---:|---:|---:|---:|---:|"]
    for i, (t, ms) in enumerate(zip(tokens, ms_list)):
        lines.append(f"| {i} | {t} | {ms:.1f} | {100 * ms / tot:.1f} | {1000 * ms / (2 * t * imgs):.1f} |")
    head = sum(ms_list[:9])
    lines += ["", f"scales 0-8 = {100 * head / tot:.1f} % of the time, scales 9-12 = {100 * (tot - head) / tot:.1f} %", ""]


def main():
    p = build_parser()
    args = finalize_args(p.parse_args())
    out = os.path.join(args.out_dir, "profile")
    os.makedirs(out, exist_ok=True)
    tok, enc, vae, model, sched = load_all(args)
    conds = [encode_one(tok, enc, pr) for pr in read_prompts(args)]
    del enc, tok
    cleanup()
    n = len(sched)
    tokens = [h * w for _, h, w in sched]
    lines = [f"# Time profile: {torch.cuda.get_device_name(0)}, 1024x1024, {n} scales (rows = 2 CFG streams x tokens)", ""]
    res = {}

    for B in (1, 3):
        try:
            ms = orig_scale_ms(model, vae, sched, conds, B, args)
            res[f"original_B{B}"] = ms
            scale_table(f"original B={B}, time of one wave of {B} image(s)", ms, tokens, lines, imgs=B)
        except Exception as e:                                       # noqa: BLE001
            lines.append(f"original B={B}: FAILED {type(e).__name__}: {e}\n")
        cleanup(model)

    slots = min(len(conds), args.slots or 5)
    for nb in ["torch"] + (["triton"] if args.norm_backend == "triton" else []):
        try:
            solo = engine_steps(model, vae, sched, conds, args, 1, "lockstep", nb, n_req=3)
            ms = solo_scale_ms(solo, n)
            res[f"engine_solo_{nb}"] = ms
            scale_table(f"engine SOLO (1 request/step), norm={nb}", ms, tokens, lines)
        except Exception as e:                                       # noqa: BLE001
            lines.append(f"engine solo norm={nb}: FAILED {type(e).__name__}: {e}\n")
        cleanup()

    for spec in ("lockstep", "stagger"):
        try:
            st = engine_steps(model, vae, sched, conds, args, slots, spec)
            res[f"engine_mixed_{spec}"] = [(ms, sum(2 * t for _, _, t in it)) for ms, it in st]
            tot = sum(ms for ms, _ in st)
            lines += [f"### engine {spec}, slots={slots}, {len(conds)} requests: {len(st)} steps, {tot / 1000:.2f} s", "",
                      "| rows per step M | steps | total ms | ms per 1k rows |", "|---|---:|---:|---:|"]
            lines += [f"| {nm} | {k} | {t:.0f} | {c:.1f} |" for nm, k, t, c in m_buckets(st)] + [""]
        except Exception as e:                                       # noqa: BLE001
            lines.append(f"engine {spec}: FAILED {type(e).__name__}: {e}\n")
        cleanup()

    md = "\n".join(lines)
    print("\n" + md)
    open(os.path.join(out, "profile.md"), "w").write(md + "\n")
    json.dump(res, open(os.path.join(out, "profile.json"), "w"), indent=1)
    print(f"[profile] wrote {out}/profile.md, profile.json")


if __name__ == "__main__":
    main()
