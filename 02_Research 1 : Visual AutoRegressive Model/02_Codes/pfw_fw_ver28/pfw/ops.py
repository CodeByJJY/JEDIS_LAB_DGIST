"""Segmented (per-stream) AdaLN / gated-residual ops for a packed token tensor [T, C].

seg[T] = stream id of each token; scale/shift/gamma are [S, C], one row per stream.
  backend "orig"   : AdaLN through the ORIGINAL's own compiled function (infinity/models/fused_op.py, torch.compile), called
                     with the original's tensor layout [n, L, C] -> the same generated kernel, bit-identical numerics.
                     The official loader (tools/run_infinity.py) builds the model with fused_norm=True, so THIS is what the
                     original executes; the eager ops below differ from it in the last fp32 bit, which bf16 then amplifies.
  backend "torch"  : index_select + eager PyTorch ops (same formula as the original, last-bit differences from "orig")
  backend "triton" : fused kernels (fewer memory passes, tiny fp32 reduction-order differences)
"""
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:  # pragma: no cover
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _seg_adaln_kernel(X, SEG, SCALE, SHIFT, Y, C, eps, stride_x, stride_s,
                          BLOCK: tl.constexpr, RMS: tl.constexpr, OUT_BF16: tl.constexpr = False):
        row = tl.program_id(0)                       # one program = one token row
        cols = tl.arange(0, BLOCK)
        mask = cols < C
        x = tl.load(X + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        if RMS:
            var = tl.sum(x * x, axis=0) / C
            xn = x * tl.rsqrt(var + eps)
        else:
            mean = tl.sum(x, axis=0) / C
            d = tl.where(mask, x - mean, 0.0)
            var = tl.sum(d * d, axis=0) / C
            xn = d * tl.rsqrt(var + eps)
        s = tl.load(SEG + row)
        sc = tl.load(SCALE + s * stride_s + cols, mask=mask, other=0.0).to(tl.float32)
        sh = tl.load(SHIFT + s * stride_s + cols, mask=mask, other=0.0).to(tl.float32)
        y = xn * (sc + 1.0) + sh
        if OUT_BF16:                                 # ver27: write bf16 directly (the next Linear would cast it anyway)
            y = y.to(tl.bfloat16)
        tl.store(Y + row * C + cols, y, mask=mask)

    @triton.jit
    def _seg_gated_res_kernel(X, Yb, SEG, G, OUT, C, stride_x, stride_y, stride_g,
                              BLOCK: tl.constexpr, ROUND_BF16: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < C
        x = tl.load(X + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        y = tl.load(Yb + row * stride_y + cols, mask=mask, other=0.0).to(tl.float32)
        s = tl.load(SEG + row)
        g = tl.load(G + s * stride_g + cols, mask=mask, other=0.0).to(tl.float32)
        t = y * g
        if ROUND_BF16:                               # mimic original `bf16_tensor.mul_(fp32)`
            t = t.to(tl.bfloat16).to(tl.float32)
        tl.store(OUT + row * stride_x + cols, x + t, mask=mask)


_RUNS = {"seg": None, "runs": None}


def _stream_runs(seg):
    """[(first stream id, number of streams n, tokens per stream L, first token)]: consecutive streams with the same length
    form one group, so a request's (cond, uncond) pair becomes x[n=2, L, C] exactly like the original's batch.
    The same seg tensor is used for every block of a step -> computed once per step (one host sync), then cached."""
    if _RUNS["seg"] is seg:
        return _RUNS["runs"]
    ids, cnt = torch.unique_consecutive(seg, return_counts=True)
    ids, cnt = ids.tolist(), cnt.tolist()
    runs, tok, i = [], 0, 0
    while i < len(ids):
        j = i
        while j + 1 < len(ids) and cnt[j + 1] == cnt[i] and ids[j + 1] == ids[j] + 1:
            j += 1
        n = j - i + 1
        runs.append((ids[i], n, cnt[i], tok))
        tok += n * cnt[i]
        i = j + 1
    _RUNS["seg"], _RUNS["runs"] = seg, runs
    return runs


def _adaln_orig(x, seg, scale, shift, eps, rms):
    from infinity.models.fused_op import fused_ada_layer_norm, fused_ada_rms_norm
    f = fused_ada_rms_norm if rms else fused_ada_layer_norm
    T, C = x.shape
    runs = _stream_runs(seg)
    if len(runs) == 1:                                                    # one request (or same-scale requests): no copy
        s0, n, L, _ = runs[0]
        return f(C=C, eps=eps, x=x.view(n, L, C), scale=scale[s0:s0 + n].unsqueeze(1), shift=shift[s0:s0 + n].unsqueeze(1)).view(T, C)
    y = torch.empty((T, C), device=x.device, dtype=torch.float32)
    for s0, n, L, t0 in runs:
        y[t0:t0 + n * L] = f(C=C, eps=eps, x=x[t0:t0 + n * L].view(n, L, C), scale=scale[s0:s0 + n].unsqueeze(1),
                             shift=shift[s0:s0 + n].unsqueeze(1)).view(n * L, C)
    return y


def seg_adaln(x, seg, scale, shift, eps, rms=False, backend="torch", out_bf16=False):
    """y[t] = Norm(x[t]) * (1 + scale[seg[t]]) + shift[seg[t]]   (fp32 out). x: [T,C].
    ver27, out_bf16 (triton backend only): the kernel writes bf16.  The Linear that reads y under autocast casts fp32 to
    bf16 as its first step, with the same rounding, so the values the Linear sees are the same; one cast kernel less."""
    T, C = x.shape
    if backend == "orig":
        return _adaln_orig(x, seg, scale, shift, eps, rms)
    if backend == "triton" and HAS_TRITON and x.is_cuda:
        x = x.contiguous()
        y = torch.empty((T, C), device=x.device, dtype=torch.bfloat16 if out_bf16 else torch.float32)
        assert scale.stride(-1) == 1 and shift.stride(-1) == 1 and scale.stride(0) == shift.stride(0)
        _seg_adaln_kernel[(T,)](x, seg, scale, shift, y, C, eps, x.stride(0), scale.stride(0),
                                BLOCK=triton.next_power_of_2(C), RMS=rms, OUT_BF16=bool(out_bf16), num_warps=8)
        return y
    sc = scale.index_select(0, seg)
    sh = shift.index_select(0, seg)
    xf = x.float()
    if rms:   # same op sequence as infinity/models/fused_op.py
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True).add_(eps))
    else:
        xf = F.layer_norm(xf, (C,), weight=None, bias=None, eps=eps)
    return xf.mul(sc.add(1)).add_(sh)


def seg_gated_residual_(x, y, seg, gamma, round_bf16, backend="torch"):
    """x[t] += y[t] * gamma[seg[t]]  in place on x (fp32).

    round_bf16=True  reproduces the original `x + y.mul_(gamma)` with y bf16 (product rounded to bf16).
    round_bf16=False reproduces `x + y.mul(gamma)` (fp32 promotion, no rounding).
    """
    T, C = x.shape
    if backend == "orig":
        # exactly the original's statement and tensor layout, one request group at a time:
        #     x = x + y.mul_(gamma)      with y [n, L, C] (bf16) and gamma [n, 1, C] (fp32, BROADCAST over the L tokens)
        # With norm "orig" the engine matched the original bit for bit at scale 0 (L = 1) but not at scale 1 (L = 4):
        # the first differing value was this residual.  The only difference was that the engine multiplied by a
        # gathered gamma [T, C] instead of the broadcast gamma [n, 1, C] (trace_divergence_ver03).
        for s0, n, L, t0 in _stream_runs(seg):
            yv, g = y[t0:t0 + n * L].view(n, L, C), gamma[s0:s0 + n].unsqueeze(1)
            t = yv.mul_(g) if round_bf16 else yv.mul(g)
            xv = x[t0:t0 + n * L].view(n, L, C)
            xv.copy_(xv + t)
        return x
    if backend == "triton" and HAS_TRITON and x.is_cuda:
        assert x.is_contiguous() and y.stride(-1) == 1 and gamma.stride(-1) == 1
        _seg_gated_res_kernel[(T,)](x, y, seg, gamma, x, C, x.stride(0), y.stride(0), gamma.stride(0),
                                    BLOCK=triton.next_power_of_2(C), ROUND_BF16=round_bf16, num_warps=8)
        return x
    g = gamma.index_select(0, seg)
    t = y.mul_(g) if round_bf16 else y.mul(g)
    x.add_(t)
    return x


# ---------------------------------------------------------------------------------------------------------------------
# ver25: q / k preparation of the self-attention as ONE compiled function ("QKV glue").
#
# What the block does after the qkv Linear, as separate PyTorch operations (each one is its own GPU kernel and its own pass
# over the data):   normalize q, normalize k, scale q, stack q and k, 4 multiplications + 1 subtraction + 1 addition for
# the rotation (RoPE), stack again, 3 dtype casts, 2 copies.  The kernel profile of the engine (2026-12-06) shows these
# small operations take about a quarter of the GPU time at the late scales.
#
# qkv_math computes the same result with plain elementwise operations and no stack, so torch.compile can generate one
# fused kernel for it (the original Infinity does the same thing for its AdaLN: infinity/models/fused_op.py).
#   rotation without stack:  out = cosF * x + sinF * swap(x)
#       swap(x) exchanges the two members of every pair (x0, x1) -> (x1, x0)
#       cosF = (cos, cos) per pair,  sinF = (-sin, +sin) per pair
#       -> out0 = cos*x0 - sin*x1,  out1 = cos*x1 + sin*x0     (the same formula as the separate operations)
# The intermediate rounding of the separate operations is kept (normalized values are rounded to bf16 before the scale and
# the rotation), so the result differs from them only in the last bits; it is NOT bit-identical.
_QKV_COMPILED = None


def qkv_math(qkv, scale_mul, cosF, sinF, out_bf16: bool = True):
    """qkv [T,3,H,D] (bf16 or fp32) -> q [T,H,D], k [T,H,D] (bf16, or fp32 when out_bf16 is False).
    scale_mul [1,H,1], cosF / sinF [T,1,D] (fp32)."""
    T, _, H, D = qkv.shape
    x = qkv[:, :2].float()                                                    # q and k together: [T,2,H,D]
    n = x.pow(2).sum(-1, keepdim=True).sqrt().clamp_min(1e-12)
    x = (x / n).to(qkv.dtype).float()                                         # F.normalize, rounded like the separate ops
    q = x[:, 0] * scale_mul
    k = x[:, 1]

    def rot(a):
        sw = a.reshape(T, H, D // 2, 2).flip(-1).reshape(T, H, D)
        return cosF * a + sinF * sw
    q, k = rot(q), rot(k)
    return (q.to(torch.bfloat16), k.to(torch.bfloat16)) if out_bf16 else (q, k)


def qkv_prep(qkv, scale_mul, cosF, sinF, compiled=True, out_bf16=True):
    global _QKV_COMPILED
    if not compiled:
        return qkv_math(qkv, scale_mul, cosF, sinF, out_bf16)
    if _QKV_COMPILED is None:
        _QKV_COMPILED = torch.compile(qkv_math, dynamic=True)                 # dynamic: the number of rows T changes every step
    return _QKV_COMPILED(qkv, scale_mul, cosF, sinF, out_bf16)


def rope_full(rope):
    """rope [2, T, D/2] (cos, sin) -> cosF, sinF [T, 1, D] for qkv_math.  Built once per step."""
    cos, sin = rope[0], rope[1]
    cosF = torch.stack((cos, cos), -1).reshape(cos.shape[0], 1, -1)
    sinF = torch.stack((-sin, sin), -1).reshape(sin.shape[0], 1, -1)
    return cosF.float().contiguous(), sinF.float().contiguous()
