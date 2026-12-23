"""Minimal SDPA stand-in for `flash_attn`, ONLY for machines where the real flash-attn cannot be built
(RTX PRO 6000 Blackwell = sm_120). Put `shim/` on PYTHONPATH *only if* `import flash_attn` fails.

The original Infinity code is NOT modified: it just imports these names at module load.
  - flash_attn_func                   (used by SelfAttention only when customized_flash_attn=True; we never use it)
  - flash_attn_varlen_kvpacked_func   (cross-attention with the T5 text tokens; used by the original and by us)
  - flash_attn_with_kvcache           (reference semantics of the real API; our engine does not use it in shim mode)
"""
import torch
import torch.nn.functional as F

__is_shim__ = True


def flash_attn_func(q, k, v, dropout_p=0, softmax_scale=None, causal=False, **kw):
    return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                          scale=softmax_scale, is_causal=causal).transpose(1, 2)


def flash_attn_varlen_kvpacked_func(q, kv, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                                    dropout_p=0, softmax_scale=None, **kw):
    """q [Nq,H,D] (every sequence has the same length max_seqlen_q), kv [Nk,2,H,D] (variable lengths).
    One batched SDPA with a padding mask; no host<->device sync (no .tolist() on GPU tensors)."""
    n, L = cu_seqlens_q.shape[0] - 1, max_seqlen_q
    Nq, H, D = q.shape
    if Nq != n * L:                              # non-uniform q lengths: slow generic path (not used by Infinity)
        out = torch.empty_like(q)
        cq, ck = cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
        for i in range(n):
            a, b, c, d = cq[i], cq[i + 1], ck[i], ck[i + 1]
            o = F.scaled_dot_product_attention(q[a:b].transpose(0, 1)[None], kv[c:d, 0].transpose(0, 1)[None],
                                               kv[c:d, 1].transpose(0, 1)[None], scale=softmax_scale)
            out[a:b] = o[0].transpose(0, 1)
        return out
    lens = cu_seqlens_k[1:] - cu_seqlens_k[:-1]                                  # [n]
    ar = torch.arange(max_seqlen_k, device=q.device)
    rows = (cu_seqlens_k[:-1, None].long() + ar[None]).clamp_(max=kv.shape[0] - 1)   # [n, mk]
    mask = (ar[None] < lens[:, None])[:, None, None, :]                          # [n,1,1,mk] True = attend
    kvp = kv[rows]                                                               # [n, mk, 2, H, D]
    o = F.scaled_dot_product_attention(q.view(n, L, H, D).transpose(1, 2), kvp[:, :, 0].transpose(1, 2),
                                       kvp[:, :, 1].transpose(1, 2), attn_mask=mask, scale=softmax_scale)
    return o.transpose(1, 2).reshape(Nq, H, D)


def flash_attn_with_kvcache(q, k_cache, v_cache, k=None, v=None, cache_seqlens=None, cache_batch_idx=None,
                            softmax_scale=None, causal=False, **kw):
    """Reference semantics: append k,v at cache_seqlens in slot cache_batch_idx, attend to [0, cur+L)."""
    n, L = q.shape[:2]
    out = torch.empty_like(q)
    for j in range(n):
        ci, cur = int(cache_batch_idx[j]), int(cache_seqlens[j])
        k_cache[ci, cur:cur + L] = k[j]
        v_cache[ci, cur:cur + L] = v[j]
        o = F.scaled_dot_product_attention(q[j].transpose(0, 1)[None], k_cache[ci, :cur + L].transpose(0, 1)[None],
                                           v_cache[ci, :cur + L].transpose(0, 1)[None], scale=softmax_scale)
        out[j] = o[0].transpose(0, 1)
    return out
