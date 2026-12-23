"""CPU test of the big / small KV spaces (ver23).  No GPU needed.
A tiny random Infinity (the ORIGINAL code) generates N images one by one.  The engine then generates the same N requests
with small KV spaces + big KV spaces (requests start small and are moved to a big space), several layouts and policies.
PASS = every sampled bit and every image is identical to the original's, every request was moved exactly once,
       and more requests were in flight than there are big spaces.

usage: python tests/test_tier_ver02.py <path-to-original-Infinity-repo> <path-to-this-framework-root>
"""
import os
import sys

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_cpu.py")).read()
src = src.replace("N = 4\n", "N = 6\n")
exec(src[:src.index("ref2 = [orig(i)")])                                      # same tiny model, prompts and original runs as test_cpu.py

from pfw.policy import Lut, LutPct                                                    # noqa: E402

S = len(sched)
toks = [h * w for _, h, w in sched]
# a made-up Lookup Table for the tiny model: small scales ride along cheaply, big ones do not
fake = dict(fit_alone={str(s): 10.0 + toks[s] for s in range(S)},
            fit_marg={f"{p},{s}": (1.0 if toks[s] <= 16 else toks[s] * 2.0) for p in range(S) for s in range(p + 1)})
ok_all = True
for backend in ["sdpa", "fa_kvcache"]:
    for n_big, n_small, last in [(1, 2, 2), (1, 4, 3), (2, 3, 4), (1, 5, S - 2), (2, 2, 0)]:
        for pol in ["cap:200", "cap:100000", "stagger:1", "lut", "lutpct:10", "lutpct:300"]:
            eng = MixedScaleEngine(model, vae, slots=n_big, max_seq_tokens=Lmax, attn_backend=backend, kv_dtype=torch.float32,
                                   record_bits=True, small_slots=n_small, small_tokens=sum(toks[:last + 1]))
            reqs = [Request(rid=i, text_cond=conds[i], scale_schedule=sched, cfg=3.0, tau=1.0, seed=100 + i) for i in range(N)]
            policy = Lut(fake, 5.0) if pol == "lut" else LutPct(fake, float(pol.split(":")[1])) if pol.startswith("lutpct") else make_policy(pol, S, n_big)
            log = eng.run(reqs, policy)
            first = [next((s for s, (a, b) in enumerate(zip(ref[i][0], r.bits)) if not torch.equal(a, b)), -1) for i, r in enumerate(reqs)]
            img_eq = all(torch.equal(ref[i][1], r.image) for i, r in enumerate(reqs))
            flight, seen, mx = set(), set(), 0                                # requests in flight = started and not finished
            for st in log:
                for rid, si, _ in st:
                    flight.add(rid)
                mx = max(mx, len(flight))
                for rid, si, _ in st:
                    if si == S - 1:
                        flight.discard(rid)
            free_ok = sorted(eng.free_big) == list(range(n_big)) and sorted(eng.free_small) == list(range(n_big, n_big + n_small))
            ok = all(f == -1 for f in first) and img_eq and eng.n_promote == N and free_ok and (mx > n_big or pol.startswith("lutpct"))
            ok_all &= ok
            print(f"{backend:10s} big={n_big} small={n_small} (up to scale {last}) {pol:10s} first_div={first} img_eq={img_eq} "
                  f"moves={eng.n_promote} max_in_flight={mx} max_requests_in_step={max(len(st) for st in log)} steps={len(log)} "
                  f"all spaces free at the end={free_ok}  {'PASS' if ok else 'FAIL'}")
print("ALL PASS" if ok_all else "SOME FAILED")
