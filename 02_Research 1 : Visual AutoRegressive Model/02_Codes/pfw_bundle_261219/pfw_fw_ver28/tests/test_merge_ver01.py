"""ver28 CPU test: group_attn "merged" vs the old per-group loop.  No GPU needed.
Same tiny random Infinity as test_cpu.py.  For several KV layouts and policies the engine runs the same N requests twice:
group_attn="loop" (ver27 behaviour) and group_attn="merged".  PASS = in every case every sampled bit and every image is the same,
and over all cases the merged path was really used (a layout where every step has only one small group merges nothing).
usage: python tests/test_merge_ver01.py <path-to-Infinity-repo> <path-to-this-framework-root>"""
import os, sys
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_cpu.py")).read()
src = src.replace("N = 4\n", "N = 6\n")
exec(src[:src.index("ref2 = [orig(i)")])

from pfw.policy import LutPct                                                          # noqa: E402
S = len(sched); toks = [h * w for _, h, w in sched]
fake = dict(fit_alone={str(s): 10.0 + toks[s] for s in range(S)},
            fit_marg={f"{p},{s}": (1.0 if toks[s] <= 16 else toks[s] * 2.0) for p in range(S) for s in range(p + 1)})

def gen(group_attn, n_big, n_small, last, pol, kmax):
    eng = MixedScaleEngine(model, vae, slots=n_big, max_seq_tokens=Lmax, attn_backend="sdpa", kv_dtype=torch.float32,
                           record_bits=True, small_slots=n_small, small_tokens=sum(toks[:last + 1]) if n_small else 0,
                           group_attn=group_attn, merge_kmax=kmax)
    used = [0]
    real = eng._build_merged
    def spy(*a, **k):
        r = real(*a, **k); used[0] += len(r); return r
    eng._build_merged = spy
    reqs = [Request(rid=i, text_cond=conds[i], scale_schedule=sched, cfg=3.0, tau=1.0, seed=100 + i) for i in range(N)]
    pol_o = LutPct(fake, float(pol.split(":")[1])) if pol.startswith("lutpct") else make_policy(pol, S, n_big)
    eng.run(reqs, pol_o)
    return reqs, used[0]

ok_all, used_all = True, 0
for n_big, n_small, last in [(1, 3, 3), (1, 5, S - 2), (2, 2, 2), (3, 0, 0)]:
    kmax = sum(toks[:last + 1]) if n_small else sum(toks[:S - 2])
    for pol in ["cap:100000", "cap:200", "stagger:1", "lutpct:300"]:
        a, _ = gen("loop", n_big, n_small, last, pol, kmax)
        b, used = gen("merged", n_big, n_small, last, pol, kmax)
        bits = all(torch.equal(x, y) for ra, rb in zip(a, b) for x, y in zip(ra.bits, rb.bits))
        img = all(torch.equal(ra.image, rb.image) for ra, rb in zip(a, b))
        ok = bits and img
        used_all += used
        ok_all &= ok
        print(f"big={n_big} small={n_small} last={last} {pol:11s} merged_calls={used:3d} bits_equal={bits} images_equal={img}  {'PASS' if ok else 'FAIL'}")
print(f"merged calls over all cases: {used_all}")
print("ALL PASS" if ok_all and used_all > 0 else "SOME FAILED")
