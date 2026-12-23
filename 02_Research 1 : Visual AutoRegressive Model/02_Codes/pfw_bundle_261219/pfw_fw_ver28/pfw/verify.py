"""Does the engine compute the same thing as the original?  (run BEFORE trusting any throughput number)

WHY LOGITS, NOT SAMPLED BITS:  bf16 GPU kernels differ in the last bits when the batch layout differs.  A tiny logit
change flips a few of the ~hundreds of sampled bits at scale 1-2 with decent probability, and every later scale
then differs (chaotic sampling) -> bit/PSNR comparison cannot tell a bug from harmless numerical noise.

So we TEACHER-FORCE:  the original (B=1) runs once and we record, per scale, (a) the logits and (b) the bits it
sampled.  The engine then replays the SAME bits (no sampling), so every scale sees the same input, and we compare
the logits scale by scale.
    bug         -> relative logit error O(0.1 - 1) from some scale on, or sign agreement far below 100 %
    bf16 noise  -> relative error ~1e-2 or below, sign agreement ~99.9 %
We run it for the engine SOLO, and MIXED (several requests, different scales per step).

    cd <Infinity root> && python -m pfw.verify <original Infinity args> --n_req 3
"""
import os

import torch

from .common import (build_parser, cleanup, encode_one, finalize_args, load_all, orig_infer, read_prompts, save_img,
                     seq_tokens)
from .engine import MixedScaleEngine, Request
from .metrics import REL_TOL, SIGN_TOL, prob_tv, scale_metrics
from .policy import make_policy

def orig_record(model, vae, sched, cond, seed, args):
    """original B=1 once: returns (bits per scale, logits per scale [2,L,V], image)"""
    bits, logits = [], []
    real_codes, real_gl = vae.quantizer.lfq.indices_to_codes, model.get_logits

    def spy(idx, label_type="int_label", project_out=True):
        bits.append(idx.clone())
        return real_codes(idx, label_type)

    def gl(h, c):
        out = real_gl(h, c)
        logits.append(out.float().clone())
        return out
    vae.quantizer.lfq.indices_to_codes, model.get_logits = spy, gl
    try:
        img = orig_infer(model, vae, sched, cond, 1, seed, args)
    finally:
        del vae.quantizer.lfq.indices_to_codes
        del model.get_logits
    return bits, logits, img


def compare(name, ref, reqs):
    print(f"--- {name}")
    worst_rel, worst_sign, worst_tv = 0.0, 1.0, 0.0
    for i, r in enumerate(reqs):
        rel, sg = [], []
        for a, b in zip(ref[i][1], r.logits):
            x, y = scale_metrics(a, b)
            rel.append(x)
            sg.append(y)
        worst_rel, worst_sign = max(worst_rel, max(rel)), min(worst_sign, min(sg))
        print(f"  req{i}: rel err per scale = " + " ".join(f"{x:.0e}" for x in rel))
        print(f"        sign agreement min = {min(sg) * 100:.3f} %   (scale {sg.index(min(sg))})")
        tv = [prob_tv(a, b) for a, b in zip(ref[i][1], r.logits)]
        worst_tv = max(worst_tv, max(tv))
        print(f"        mean |dP(bit)| worst = {max(tv):.1e}   (scale {tv.index(max(tv))})")
    ok = worst_rel < REL_TOL and worst_sign > SIGN_TOL
    print(f"  => worst rel err {worst_rel:.1e} (tol {REL_TOL:.0e}), worst sign agreement {worst_sign * 100:.3f} % "
          f"(tol {SIGN_TOL * 100:.1f} %)  {'PASS' if ok else 'FAIL'}   | worst mean |dP(bit)| {worst_tv:.1e} (informational)")
    return ok


def main():
    args = finalize_args(build_parser().parse_args())
    tok, enc, vae, model, sched = load_all(args)
    K = args.n_req
    conds = [encode_one(tok, enc, p) for p in read_prompts(args)]
    del enc, tok
    cleanup(model)
    seeds = [args.seed + i for i in range(K)]
    ref = [orig_record(model, vae, sched, conds[i], seeds[i], args) for i in range(K)]
    ref2 = [orig_record(model, vae, sched, conds[i], seeds[i], args) for i in range(K)]
    same = all(all(torch.equal(a, b) for a, b in zip(r[0], s[0])) for r, s in zip(ref, ref2))
    print(f"original vs original (determinism of the reference): {'identical' if same else 'NOT identical'}")
    os.makedirs(args.out_dir, exist_ok=True)
    save_img(ref[0][2], os.path.join(args.out_dir, "verify_original_req0.jpg"))
    cleanup(model)

    Lmax = seq_tokens(sched)
    slots = min(K, 3)

    def reqs():
        return [Request(rid=i, text_cond=conds[i], scale_schedule=sched, cfg=args.cfg, tau=args.tau, seed=seeds[i],
                        top_k=args.top_k, top_p=args.top_p, force_bits=ref[i][0]) for i in range(K)]

    eng = MixedScaleEngine(model, vae, slots=slots, max_seq_tokens=Lmax, attn_backend=args.attn_backend,
                           norm_backend=args.norm_backend, record_bits=True, record_logits=True)
    print(f"attn backend = {eng.attn_backend}, norm backend = {eng.norm_backend}, slots = {slots}")
    oks = []
    rs = reqs()
    for r in rs:
        eng.run([r], make_policy("lockstep", len(sched), 1), log_steps=False)
    oks.append(compare("engine SOLO, teacher-forced (one request at a time)", ref, rs))
    save_img(rs[0].image, os.path.join(args.out_dir, "verify_engine_solo_req0_forced.jpg"))

    for spec in ["lockstep", "stagger:1"]:
        rs = reqs()
        log = eng.run(rs, make_policy(spec, len(sched), slots))
        distinct = max(len({x[1] for x in st}) for st in log)
        oks.append(compare(f"engine MIXED policy={spec} teacher-forced (max {distinct} different scales in one step)", ref, rs))

    # free-running (own sampling), informational only: expect divergence at some scale (see header)
    eng.record_logits = False
    rs = [Request(rid=i, text_cond=conds[i], scale_schedule=sched, cfg=args.cfg, tau=args.tau, seed=seeds[i],
                  top_k=args.top_k, top_p=args.top_p) for i in range(K)]
    for r in rs:
        eng.run([r], make_policy("lockstep", len(sched), 1), log_steps=False)
    print("--- (info) engine SOLO free-running vs original: first scale whose sampled bits differ "
          "(-1 = identical; early divergence alone is NOT a bug in bf16)")
    for i, r in enumerate(rs):
        first = next((s for s, (a, b) in enumerate(zip(ref[i][0], r.bits)) if not torch.equal(a, b)), -1)
        print(f"  req{i}: first_divergent_scale={first}")
    save_img(rs[0].image, os.path.join(args.out_dir, "verify_engine_solo_req0_free.jpg"))
    print("\nVERDICT:", "PASS - engine logits match the original within bf16 noise" if all(oks)
          else "FAIL - see the per-scale errors above (the first bad scale shows where the bug is)")


if __name__ == "__main__":
    main()
