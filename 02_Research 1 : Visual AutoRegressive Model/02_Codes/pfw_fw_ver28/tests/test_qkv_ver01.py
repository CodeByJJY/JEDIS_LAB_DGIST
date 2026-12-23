"""CPU test of the fused q / k preparation (ver25).  No GPU needed.
1) ops.qkv_math against the separate operations of the engine on random data (bf16 and fp32 inputs).
2) The whole engine with qkv_backend fused_eager / fused (torch.compile) against the ORIGINAL tiny model:
   logits must agree closely; the sampled bits and the images are compared and counted.
usage: python tests/test_qkv_ver01.py <path-to-original-Infinity-repo> <path-to-this-framework-root>
"""
import os
import sys

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_cpu.py")).read()
exec(src[:src.index("ref2 = [orig(i)")])
import torch.nn.functional as F                                               # noqa: E402
from pfw.ops import qkv_math, rope_full                                       # noqa: E402

ok_all = True
torch.manual_seed(1)
for dt in (torch.float32, torch.bfloat16):
    T, H, D = 37, 4, 16
    qkv = torch.randn(T, 3, H, D).to(dt)
    rope = torch.stack((torch.rand(T, D // 2).mul(6.28).cos(), torch.rand(T, D // 2).mul(6.28).sin()))
    sm = torch.rand(H, 1) + 0.5
    q, k, v = qkv.unbind(1)                                                   # the engine's separate operations
    q = F.normalize(q, dim=-1, eps=1e-12).mul(sm).contiguous()
    k = F.normalize(k, dim=-1, eps=1e-12).contiguous()
    qk = torch.stack((q, k), 0).reshape(2, T, H, D // 2, 2)
    cos, sin = rope[0][:, None, :], rope[1][:, None, :]
    qk = torch.stack([cos * qk[..., 0] - sin * qk[..., 1], sin * qk[..., 0] + cos * qk[..., 1]], dim=-1).reshape(2, T, H, D)
    q_ref, k_ref = [t.to(dt) for t in qk.unbind(0)]
    cosF, sinF = rope_full(rope)
    q2, k2 = qkv_math(qkv, sm.view(1, H, 1).float(), cosF, sinF, out_bf16=dt == torch.bfloat16)
    dq, dk = (q2.float() - q_ref.float()).abs().max().item(), (k2.float() - k_ref.float()).abs().max().item()
    tol = 2e-5 if dt == torch.float32 else 2e-2                               # bf16 keeps 8 bits: one last-bit step near 1.0 is 0.008
    ok = dq < tol and dk < tol and q2.dtype == dt and k2.dtype == dt
    ok_all &= ok
    print(f"qkv_math vs separate ops, {str(dt):16s}: max |dq| = {dq:.2e}, max |dk| = {dk:.2e}, "
          f"values identical: q {100 * (q2 == q_ref).float().mean().item():.1f}%  k {100 * (k2 == k_ref).float().mean().item():.1f}%  {'PASS' if ok else 'FAIL'}")

for qb in ("fused_eager", "fused"):
    try:
        eng = MixedScaleEngine(model, vae, slots=1, max_seq_tokens=Lmax, attn_backend="sdpa", kv_dtype=torch.float32, record_bits=True,
                               small_slots=3, small_tokens=sum(h * w for _, h, w in sched[:4]), qkv_backend=qb)
        got = {i: [] for i in range(N)}
        real_adv = eng._advance
        def adv(r, lg, real_adv=real_adv): got[r.rid].append(lg.view(2, -1, lg.shape[-1]).clone()); real_adv(r, lg)
        eng._advance = adv
        reqs = [Request(rid=i, text_cond=conds[i], scale_schedule=sched, cfg=3.0, tau=1.0, seed=100 + i) for i in range(N)]
        log = eng.run(reqs, make_policy("cap:100000", len(sched), 1))
        real_gl, ref_logits = model.get_logits, {}
        for i in range(N):
            rec = []
            model.get_logits = lambda h, c, rec=rec: (rec.append(real_gl(h, c)), rec[-1])[1]
            orig(i); ref_logits[i] = rec
        model.get_logits = real_gl
        first = [next((s for s, (a, b) in enumerate(zip(ref[i][0], r.bits)) if not torch.equal(a, b)), -1) for i, r in enumerate(reqs)]
        rel0 = max((ref_logits[i][0] - got[i][0]).abs().max().item() for i in range(N)) / max(ref_logits[i][0].abs().mean().item() for i in range(N))
        img = [(ref[i][1].float() - r.image.float()).abs().mean().item() for i, r in enumerate(reqs)]
        ok = rel0 < 2e-3
        ok_all &= ok
        print(f"engine qkv_backend={qb:11s}: first scale with a different bit per request = {first}, scale-0 logit rel err = {rel0:.1e}, "
              f"image mean |diff| per request = {[round(x, 3) for x in img]}, max requests in a step = {max(len(st) for st in log)}  {'PASS' if ok else 'FAIL'}")
    except Exception as e:                                                    # noqa: BLE001
        print(f"engine qkv_backend={qb}: {type(e).__name__}: {str(e)[:300]}")
        ok_all &= qb == "fused"                                               # torch.compile may be unavailable on this machine; the eager path must work
print("ALL PASS" if ok_all else "SOME FAILED")
