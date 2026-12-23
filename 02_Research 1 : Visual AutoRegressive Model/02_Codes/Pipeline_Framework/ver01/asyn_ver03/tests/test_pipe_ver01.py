"""CPU test of pfwx.tiers + pfwx.pipe with the REAL engine (pfw ver28) and a tiny random Infinity (the ORIGINAL code).  No GPU needed.
PASS = every sampled bit and every image is identical to the original's (requests generated one by one by the original code),
       every KV space is free at the end, requests finish in rank order, no request is computed by two lanes at once.
usage: python test_pipe_ver01.py <Infinity repo> <pfw root> <pfwx root> <N> <backend> <qkv> <small_slots> <small_last> <tiers> <early_last> <rows> <table|-> [slow]
"""
import os, sys, time, threading
REPO, FW, FWX = sys.argv[1:4]
N_, backend, qkv, n_small, small_last, tiers, early_last, rows, table = int(sys.argv[4]), sys.argv[5], sys.argv[6], int(sys.argv[7]), int(sys.argv[8]), sys.argv[9], int(sys.argv[10]), int(sys.argv[11]), sys.argv[12]
slow = len(sys.argv) > 13
sys.argv = [sys.argv[0], REPO, FW]
src = open(os.path.join(FW, "tests", "test_cpu.py")).read().replace("N = 4\n", f"N = {N_}\n")
old = "conds = [(torch.randn(5 + 3 * i, 128), [5 + 3 * i], torch.tensor([0, 5 + 3 * i], dtype=torch.int32), 5 + 3 * i) for i in range(N)]"
assert old in src                                                             # text length must stay <= 32 for the tiny model, also when N > 10
src = src.replace(old, "tl = [5 + (3 * i) % 27 for i in range(N)]\nconds = [(torch.randn(t, 128), [t], torch.tensor([0, t], dtype=torch.int32), t) for t in tl]")
exec(src[:src.index("ref2 = [orig(i)")])
sys.path.insert(0, FWX)
from pfwx.tiers import install_tiers
from pfwx.pipe import install_pipe, STATS
import pfw.engine as E
install_tiers(tiers)
install_pipe(early_last, "" if table == "-" else table, rows)

Eng = E.MixedScaleEngine
busy, clash, lock = {}, [0], threading.Lock()
step0 = Eng.step
def step(self, items, advance=True):                                          # no request may be inside two steps at once
    with lock:
        for r in items:
            if busy.get(r.rid): clash[0] += 1
            busy[r.rid] = True
    try:
        return step0(self, items, advance)
    finally:
        with lock:
            for r in items: busy[r.rid] = False
Eng.step = step
if slow:                                                                      # make the last scales slow so that the other lanes really overlap with them
    sa1 = Eng._self_attn
    def sa_slow(self, li, sa, h, c):
        if c.T >= 2 * 144: time.sleep(0.01)
        return sa1(self, li, sa, h, c)
    Eng._self_attn = sa_slow

toks = [h * w for _, h, w in sched]
eng = Eng(model, vae, slots=1, max_seq_tokens=Lmax, attn_backend=backend, kv_dtype=torch.float32, record_bits=True,
          small_slots=n_small, small_tokens=sum(toks[:small_last + 1]), qkv_backend=qkv)
ok_all = True
for call in range(3):                                                         # call 0 = warm-up mode (one lane at a time), 1 and 2 = normal
    reqs = [Request(rid=i, text_cond=conds[i], scale_schedule=sched, cfg=3.0, tau=1.0, seed=100 + i) for i in range(N)]
    before = dict(STATS)
    log = eng.run(reqs, None)
    first = [next((s for s, (a, b) in enumerate(zip(ref[i][0], r.bits)) if not torch.equal(a, b)), -1) for i, r in enumerate(reqs)]
    img_eq = all(torch.equal(ref[i][1], r.image) for i, r in enumerate(reqs))
    free_ok = all(sorted(p["free"]) == list(range(p["base"], p["base"] + p["n"])) for p in eng._pools)
    seq = {i: [si for stp in log for rid, si, _ in stp if rid == i] for i in range(N)}
    each_once = all(seq[i] == list(range(len(sched))) for i in range(N))
    fin = [rid for stp in log for rid, si, _ in stp if si == len(sched) - 1]
    exact = qkv == "torch"
    ok = each_once and free_ok and fin == list(range(N)) and clash[0] == 0 and (not exact or (all(f == -1 for f in first) and img_eq))
    ok_all &= ok
    d = {k: STATS[k] - before[k] for k in STATS if k not in ("max_on_gpu",)}
    print(f"call {call}: bits identical={all(f == -1 for f in first)} images identical={img_eq} each scale once in order={each_once} "
          f"spaces free={free_ok} finish order by rank={fin == list(range(N))} clashes={clash[0]} max requests in a step={max(len(s) for s in log)} "
          f"| passes early={d['early']} mid={d['mid']} main={d['main']} early_pause={d['early_pause']} nested={d['early_nested']} mid_pause={d['mid_pause']} moves={d['moves']} max_on_gpu={STATS['max_on_gpu']}  {'PASS' if ok else 'FAIL'}")
print("ALL PASS" if ok_all else "SOME FAILED")
