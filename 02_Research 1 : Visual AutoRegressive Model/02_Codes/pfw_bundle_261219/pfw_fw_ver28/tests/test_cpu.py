"""CPU equivalence test (no GPU needed).
Tiny random Infinity (original code) vs our engine: original B=1  ==  engine solo / lockstep / stagger / cap.

usage: python tests/test_cpu.py <path-to-original-Infinity-repo> <path-to-this-framework-root>
Only timm / pytz (not installable-needed on CPU) are stubbed; flash_attn is the SDPA shim from shim/.
"""
import os, sys, types
os.environ["TORCHDYNAMO_DISABLE"] = "1"
import torch, torch.nn as nn
torch.manual_seed(0)

REPO, FW = sys.argv[1], sys.argv[2]
timm = types.ModuleType("timm"); tm = types.ModuleType("timm.models"); tml = types.ModuleType("timm.models.layers")
tm.register_model = lambda f: f
class DropPath(nn.Identity):
    def __init__(self, *a, **k): super().__init__()
tml.DropPath, tml.drop_path = DropPath, (lambda x, *a, **k: x)
tl_ = types.ModuleType("timm.loss"); tl_.SoftTargetCrossEntropy = type("SoftTargetCrossEntropy", (nn.Module,), {})
timm.__path__ = []
sys.modules.update({"timm.loss": tl_, "timm": timm, "timm.models": tm, "timm.models.layers": tml, "pytz": types.ModuleType("pytz")})
sys.path[:0] = [REPO, FW, os.path.join(FW, "shim")]

from infinity.models.infinity import Infinity
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w
from pfw.engine import MixedScaleEngine, Request
from pfw.policy import make_policy
from pfw.metrics import scale_metrics, REL_TOL, SIGN_TOL

d = 8
class LFQ:
    mask = 2 ** torch.arange(d)
    def indices_to_codes(self, idx, label_type="int_label", project_out=True):
        return (idx.float() * 2 - 1).squeeze(1).permute(0, 3, 1, 2).unsqueeze(2)
class Q: lfq = LFQ(); z_interplote_up = "trilinear"
class VAE(nn.Module):
    embed_dim = d; quantizer = Q()
    def decode(self, z): return torch.tanh(z[:, :3])
vae = VAE()

model = Infinity(vae_local=vae, text_channels=128, text_maxlen=32, embed_dim=256, depth=4, num_heads=2, mlp_ratio=4,
                 block_chunks=2, shared_aln=True, raw_scale_schedule=None, checkpointing='full-block',
                 customized_flash_attn=False, fused_norm=True, pad_to_multiplier=128, use_flex_attn=False,
                 add_lvl_embeding_only_first_block=1, use_bit_label=1, rope2d_each_sa_layer=1,
                 rope2d_normalized_by_hw=2, pn="0.06M", apply_spatial_patchify=0, inference_mode=True,
                 train_h_div_w_list=[1.0], cross_attn_layer_scale=0.5).eval()
with torch.no_grad():
    for b in model.unregistered_blocks: b.ada_gss.mul_(5)
    model.head.weight.mul_(4)
model.rng = torch.Generator(device="cpu")

sched = [(1, h, w) for (_, h, w) in dynamic_resolution_h_w[1.0]["0.06M"]["scales"]]
Lmax = sum(h * w for _, h, w in sched)
N = 4
conds = [(torch.randn(5 + 3 * i, 128), [5 + 3 * i], torch.tensor([0, 5 + 3 * i], dtype=torch.int32), 5 + 3 * i) for i in range(N)]
print("schedule", sched, "Lmax", Lmax)


def orig(i):
    rec, real = [], vae.quantizer.lfq.indices_to_codes
    def spy(idx, label_type="int_label", project_out=True): rec.append(idx.clone()); return real(idx, label_type)
    vae.quantizer.lfq.indices_to_codes = spy
    with torch.no_grad():
        _, _, img = model.autoregressive_infer_cfg(vae=vae, scale_schedule=sched, label_B_or_BLT=conds[i], g_seed=100 + i, B=1,
            cfg_list=[3.0] * len(sched), tau_list=[1.0] * len(sched), top_k=900, top_p=0.97, returns_vemb=1,
            cfg_insertion_layer=[0], vae_type=32, ret_img=True, gt_leak=0, inference_mode=True)
    del vae.quantizer.lfq.indices_to_codes
    return rec, img

ref = [orig(i) for i in range(N)]
ref2 = [orig(i) for i in range(N)]
print("original deterministic:", all(all(torch.equal(a, b) for a, b in zip(r[0], s[0])) for r, s in zip(ref, ref2)))

real_gl, ref_logits = model.get_logits, {}
for i in range(N):
    rec = []
    model.get_logits = lambda h, c, rec=rec: (rec.append(real_gl(h, c)), rec[-1])[1]
    orig(i); ref_logits[i] = rec
model.get_logits = real_gl


def engine(backend, pol, slots, solo=False):
    eng = MixedScaleEngine(model, vae, slots=slots, max_seq_tokens=Lmax, attn_backend=backend,
                           kv_dtype=torch.float32, record_bits=True)
    got = {i: [] for i in range(N)}
    real_adv = eng._advance
    def adv(r, lg, real_adv=real_adv): got[r.rid].append(lg.view(2, -1, lg.shape[-1]).clone()); real_adv(r, lg)
    eng._advance = adv
    reqs = [Request(rid=i, text_cond=conds[i], scale_schedule=sched, cfg=3.0, tau=1.0, seed=100 + i) for i in range(N)]
    if solo:
        for r in reqs: eng.run([r], make_policy("lockstep", len(sched), 1))
        log = []
    else:
        log = eng.run(reqs, make_policy(pol, len(sched), slots))
    return reqs, got, log


ok_all = True
for backend in ["sdpa", "fa_kvcache"]:
    for pol, slots, solo in [("lockstep", 1, True), ("lockstep", N, False), ("stagger:1", N, False),
                             ("stagger", 2, False), ("cap:200", N, False)]:
        reqs, got, log = engine(backend, pol, slots, solo)
        first = [next((s for s, (a, b) in enumerate(zip(ref[i][0], r.bits)) if not torch.equal(a, b)), -1) for i, r in enumerate(reqs)]
        img_eq = [torch.equal(ref[i][1], r.image) for i, r in enumerate(reqs)]
        md = max((a - b).abs().max().item() for i in range(N) for a, b in zip(ref_logits[i], got[i]))
        mag = max(a.abs().mean().item() for i in range(N) for a in ref_logits[i])
        rel = md / mag
        mixed = max((len({x[1] for x in st}) for st in log), default=1)
        ok = all(f == -1 for f in first) and all(img_eq) and rel < 2e-3
        ok_all &= ok
        print(f"{backend:10s} {pol:10s} slots={slots} solo={solo!s:5s} first_div={first} img_eq={all(img_eq)} "
              f"max|dlogit|={md:.2e} rel={rel:.1e} steps={len(log) or '-'} max_distinct_scales_in_step={mixed}  {'PASS' if ok else 'FAIL'}")

# teacher forcing (what verify.py does): replay the ORIGINAL's bits, compare logits with the metrics used on the server
for pol, slots in [("lockstep", 1), ("stagger:1", N)]:
    eng = MixedScaleEngine(model, vae, slots=slots, max_seq_tokens=Lmax, attn_backend="sdpa", kv_dtype=torch.float32,
                           record_bits=True, record_logits=True)
    rs = [Request(rid=i, text_cond=conds[i], scale_schedule=sched, seed=555 + i, force_bits=ref[i][0]) for i in range(N)]
    if pol == "lockstep":
        for r in rs: eng.run([r], make_policy(pol, len(sched), 1), log_steps=False)
    else:
        eng.run(rs, make_policy(pol, len(sched), slots))
    m = [scale_metrics(a, b) for i, r in enumerate(rs) for a, b in zip(ref_logits[i], r.logits)]
    ok = max(x for x, _ in m) < REL_TOL and min(y for _, y in m) > SIGN_TOL and all(torch.equal(ref[i][1], r.image) for i, r in enumerate(rs))
    ok_all &= ok
    print(f"teacher-forced {pol:10s} worst rel={max(x for x,_ in m):.1e} min sign agreement={min(y for _,y in m):.4f} images equal -> {'PASS' if ok else 'FAIL'}")

# row-keep timing mode (keep=None path is covered above): keep=1.0 list == normal; keep<1 runs, shrinks rows and KV growth
def keep_run(keep, pol="stagger:1", slots=N):
    eng = MixedScaleEngine(model, vae, slots=slots, max_seq_tokens=Lmax, attn_backend="sdpa", kv_dtype=torch.float32, record_bits=True)
    rs = [Request(rid=i, text_cond=conds[i], scale_schedule=sched, seed=100 + i, keep=keep) for i in range(N)]
    log = eng.run(rs, make_policy(pol, len(sched), slots))
    return rs, log
rs1, _ = keep_run([1.0] * len(sched))
same = all(all(torch.equal(a, b) for a, b in zip(ref[i][0], r.bits)) and torch.equal(ref[i][1], r.image) for i, r in enumerate(rs1))
print("keep=1.0 list identical to the original:", same)
ok_all &= same
kp = [1.0] * 3 + [0.5] * (len(sched) - 3)
rsk, logk = keep_run(kp)
exp_len = sum(max(1, int(round(h * w * kp[i]))) if kp[i] < 1.0 else h * w for i, (_, h, w) in enumerate(sched))
rows_ok = all(r.cur_len == exp_len and r.image is not None for r in rsk)
tok_ok = all(t == max(1, int(round(sched[si][1] * sched[si][2] * kp[si]))) if kp[si] < 1.0 else t == sched[si][1] * sched[si][2]
             for st in logk for (_, si, t) in st)
print(f"keep={kp[-1]} from S3: cur_len == {exp_len}: {rows_ok}, step rows follow keep: {tok_ok}")
ok_all &= rows_ok and tok_ok

# ver04: rows-only / KV-only reduction (timing modes).  Checks the cache length bookkeeping and that the run completes.
def split_run(keep, kv_keep, backend):
    eng = MixedScaleEngine(model, vae, slots=N, max_seq_tokens=Lmax, attn_backend=backend, kv_dtype=torch.float32)
    for t in eng.k_cache + eng.v_cache: t.zero_()
    rs = [Request(rid=i, text_cond=conds[i], scale_schedule=sched, seed=100 + i, keep=keep, kv_keep=kv_keep) for i in range(N)]
    seen = []
    real_adv = eng._advance
    def adv(r, lg, real_adv=real_adv): real_adv(r, lg); seen.append((r.rid, r.si, r.cur_len))
    eng._advance = adv
    eng.run(rs, make_policy("stagger:1", len(sched), N))
    return rs, seen
half = [1.0] * 3 + [0.5] * (len(sched) - 3)
ones = [1.0] * len(sched)
for backend in ["sdpa", "fa_kvcache"]:
    rs, _ = split_run(half, ones, backend)                       # rows only: cache ends at the full length
    ok_r = all(r.image is not None and torch.isfinite(r.image.float()).all() for r in rs)
    _, seen = split_run(half, ones, backend)
    ok_r &= all(cl == sum(h * w for _, h, w in sched[:si]) for (_, si, cl) in seen)
    rs, seen = split_run(None, half, backend)                    # KV only: all rows computed, cache shorter
    exp = [sum(max(1, int(round(h * w * half[j]))) for j, (_, h, w) in enumerate(sched[:si])) for si in range(len(sched) + 1)]
    ok_k = all(cl == exp[si] for (_, si, cl) in seen) and all(r.image is not None for r in rs)
    rs, _ = split_run(None, ones, backend)                       # kv_keep = 1 everywhere == normal run
    ok_1 = all(torch.equal(ref[i][1], r.image) for i, r in enumerate(rs))
    print(f"{backend:10s} rows-only cache full: {ok_r}   kv-only cache short: {ok_k}   kv_keep=1.0 identical to original: {ok_1}")
    ok_all &= ok_r and ok_k and ok_1

# ver05: REAL token pruning.
def prune_run(prune, fill, backend="sdpa", sel="local"):
    eng = MixedScaleEngine(model, vae, slots=N, max_seq_tokens=Lmax, attn_backend=backend, kv_dtype=torch.float32, record_bits=True)
    rs = [Request(rid=i, text_cond=conds[i], scale_schedule=sched, seed=100 + i, prune=prune, prune_fill=fill, prune_sel=sel) for i in range(N)]
    idxs = []
    real_adv = eng._advance
    def adv(r, lg, real_adv=real_adv):
        if r.keep_idx is not None: idxs.append((r.si, r.keep_idx.clone()))
        real_adv(r, lg)
    eng._advance = adv
    eng.run(rs, make_policy("stagger:1", len(sched), N))
    return rs, idxs
almost = [1.0 - 1e-9] * len(sched)       # pruning code path (select + gather + scatter) with ALL tokens kept -> must equal the original
for backend in ["sdpa", "fa_kvcache"]:
    for fill in ["prev", "zero"]:
        rs_m, _ = prune_run([1.0] * 3 + [0.5] * (len(sched) - 3), fill, backend, sel="mean")
        ok_all &= all(r.image is not None for r in rs_m)
        rs, idxs = prune_run(almost, fill, backend)
        same = all(all(torch.equal(a, b) for a, b in zip(ref[i][0], r.bits)) and torch.equal(ref[i][1], r.image) for i, r in enumerate(rs))
        full_idx = all(torch.equal(ix.cpu(), torch.arange(sched[si][1] * sched[si][2])) for si, ix in idxs) and len(idxs) == N * len(sched)
        pr = [1.0] * 3 + [0.5] * (len(sched) - 3)
        rp, idp = prune_run(pr, fill, backend)
        exp_len = sum(max(1, int(round(h * w * pr[i]))) if pr[i] < 1.0 else h * w for i, (_, h, w) in enumerate(sched))
        okp = all(r.cur_len == exp_len and r.image is not None for r in rp)
        okp &= all(len(ix) == max(1, int(round(sched[si][1] * sched[si][2] * 0.5))) and len(set(ix.tolist())) == len(ix)
                   and torch.equal(ix, ix.sort().values) for si, ix in idp)
        early = all(all(torch.equal(a, b) for a, b in zip(ref[i][0][:3], r.bits[:3])) for i, r in enumerate(rp))   # scales before pruning untouched
        changed = any(not torch.equal(ref[i][1], r.image) for i, r in enumerate(rp))
        diff = sum((ref[i][1].float() - r.image.float()).abs().mean().item() for i, r in enumerate(rp)) / N
        print(f"{backend:10s} prune fill={fill:4s}: all-kept == original: {same and full_idx}   keep 0.5: bookkeeping {okp}, "
              f"early scales identical {early}, image changed {changed} (mean |diff| {diff:.1f}/255)")
        ok_all &= same and full_idx and okp and early and changed

# ver06: REAL KV compression (select + compact).
def kvsel_run(kv_keep, backend):
    eng = MixedScaleEngine(model, vae, slots=N, max_seq_tokens=Lmax, attn_backend=backend, kv_dtype=torch.float32, record_bits=True)
    rs = [Request(rid=i, text_cond=conds[i], scale_schedule=sched, seed=100 + i, kv_keep=kv_keep, kv_sel="local") for i in range(N)]
    eng.run(rs, make_policy("stagger:1", len(sched), N))
    return rs
for backend in ["sdpa", "fa_kvcache"]:
    rs = kvsel_run([1.0 - 1e-9] * len(sched), backend)             # compaction path with every token kept -> must equal the original
    same = all(all(torch.equal(a, b) for a, b in zip(ref[i][0], r.bits)) and torch.equal(ref[i][1], r.image) for i, r in enumerate(rs))
    kk = [1.0] * 3 + [0.5] * (len(sched) - 3)
    rs = kvsel_run(kk, backend)
    exp_len = sum(max(1, int(round(h * w * kk[j]))) for j, (_, h, w) in enumerate(sched))
    okk = all(r.cur_len == exp_len and r.image is not None for r in rs)
    early = all(all(torch.equal(a, b) for a, b in zip(ref[i][0][:4], r.bits[:4])) for i, r in enumerate(rs))   # S0..S3 see an uncompressed cache
    changed = any(not torch.equal(ref[i][1], r.image) for i, r in enumerate(rs))
    diff = sum((ref[i][1].float() - r.image.float()).abs().mean().item() for i, r in enumerate(rs)) / N
    print(f"{backend:10s} KV compression: all-kept == original: {same}   keep 0.5: bookkeeping {okk}, early scales identical {early}, "
          f"image changed {changed} (mean |diff| {diff:.1f}/255)")
    ok_all &= same and okk and early and changed

# ver07: pruning + KV compression together
def pk_run(pr, kv, backend):
    eng = MixedScaleEngine(model, vae, slots=N, max_seq_tokens=Lmax, attn_backend=backend, kv_dtype=torch.float32, record_bits=True)
    rs = [Request(rid=i, text_cond=conds[i], scale_schedule=sched, seed=100 + i, prune=pr, prune_fill="zero", prune_sel="local",
                  kv_keep=kv, kv_sel="local") for i in range(N)]
    eng.run(rs, make_policy("stagger:1", len(sched), N))
    return rs
for backend in ["sdpa", "fa_kvcache"]:
    one = [1.0 - 1e-9] * len(sched)
    rs = pk_run(one, one, backend)
    same = all(all(torch.equal(a, b) for a, b in zip(ref[i][0], r.bits)) and torch.equal(ref[i][1], r.image) for i, r in enumerate(rs))
    pr = [1.0] * 3 + [0.5] * (len(sched) - 3)
    for kvf in (0.5, 0.25):
        rs = pk_run(pr, [kvf] * len(sched), backend)
        exp_len = sum(min(max(1, int(round(h * w * pr[j]))) if pr[j] < 1 else h * w, max(1, int(round(h * w * kvf)))) for j, (_, h, w) in enumerate(sched))
        okp = all(r.cur_len == exp_len and r.image is not None for r in rs)
        print(f"{backend:10s} prune 0.5 + KV {kvf}: all-kept == original: {same}   bookkeeping {okp} (cache {exp_len} of {Lmax})")
        ok_all &= same and okp
# the metric must flag a wrong conditioning (request i fed with another prompt's text)
eng = MixedScaleEngine(model, vae, slots=1, max_seq_tokens=Lmax, attn_backend="sdpa", kv_dtype=torch.float32, record_logits=True)
r = Request(rid=0, text_cond=conds[1], scale_schedule=sched, seed=1, force_bits=ref[0][0])
eng.run([r], make_policy("lockstep", len(sched), 1), log_steps=False)
bad = max(scale_metrics(a, b)[0] for a, b in zip(ref_logits[0], r.logits))
print(f"negative control for the logit metric (wrong text condition): worst rel err = {bad:.2e} (must be > {REL_TOL})")
assert bad > REL_TOL, "logit metric cannot detect a wrong computation"

# negative control: wrong seed must differ (test can fail)
eng = MixedScaleEngine(model, vae, slots=1, max_seq_tokens=Lmax, attn_backend="sdpa", kv_dtype=torch.float32, record_bits=True)
r = Request(rid=0, text_cond=conds[0], scale_schedule=sched, seed=999)
eng.run([r], make_policy("lockstep", len(sched), 1))
diff = [round((a != b).float().mean().item(), 2) for a, b in zip(ref[0][0], r.bits)]
print("negative control (wrong seed) bit-diff fraction per scale:", diff)
assert max(diff) > 0.1, "test cannot detect differences"
print("ALL PASS" if ok_all else "SOME FAILED")
sys.exit(0 if ok_all else 1)
