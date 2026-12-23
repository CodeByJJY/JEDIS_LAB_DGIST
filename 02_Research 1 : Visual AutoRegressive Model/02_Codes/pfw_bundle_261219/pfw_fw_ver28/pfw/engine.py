"""Packed mixed-scale engine for Infinity (text-to-image, bit labels, CFG on logits).

One step = one transformer forward over a set of work items.  An item = (request, its next scale);
each item has 2 streams (CFG cond / uncond).  Tokens of all streams are concatenated: x [T, C].

  shared across the step : every GEMM (qkv, proj, cross-attn q/kv/proj, FFN, head) is ONE call over T rows
                           -> block weights are read from DRAM once per step, not once per request
  per stream             : AdaLN params (gathered by `seg`), RoPE slice, KV-cache slot, text KV, RNG

The math per request is the original B=1 `autoregressive_infer_cfg(cfg_insertion_layer=[0])`;
only the execution is batched across requests/scales.  The original code is never modified or patched.
"""
import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from infinity.models.infinity import sample_with_top_k_top_p_also_inplace_modifying_logits_ as _sample

from . import usagelog
from .ops import qkv_prep, rope_full, seg_adaln, seg_gated_residual_

try:
    import flash_attn as _fa
    from flash_attn import flash_attn_varlen_kvpacked_func
    HAS_FA_KVCACHE = hasattr(_fa, "flash_attn_with_kvcache")
    FA_IS_SHIM = bool(getattr(_fa, "__is_shim__", False))
except Exception:  # pragma: no cover
    flash_attn_varlen_kvpacked_func, HAS_FA_KVCACHE, FA_IS_SHIM = None, False, False
if HAS_FA_KVCACHE:
    from flash_attn import flash_attn_with_kvcache


def _tok(pn):
    return int(pn[0] * pn[1] * pn[2])


@dataclass
class Request:
    rid: int
    text_cond: tuple                       # (kv_compact, lens, cu_seqlens_k, max_seqlen_k), B=1 (encode_prompt format)
    scale_schedule: list                   # [(1,h,w), ...]
    cfg: float = 3.0
    tau: float = 1.0
    seed: int = 0
    top_k: int = 900
    top_p: float = 0.97
    # runtime
    slot: int = -1
    si: int = 0
    cur_len: int = 0
    next_input: Optional[torch.Tensor] = None
    gss: Optional[torch.Tensor] = None
    head_ss: Optional[torch.Tensor] = None
    ca_kv: Optional[torch.Tensor] = None
    ca_lens: List[int] = field(default_factory=list)
    rng: Optional[torch.Generator] = None
    summed_codes: Optional[torch.Tensor] = None
    image: Optional[torch.Tensor] = None
    bits: List[torch.Tensor] = field(default_factory=list)
    force_bits: Optional[list] = None      # verify only: per-scale idx tensors to use instead of sampling
    keep: Optional[list] = None            # timing experiment only: kept fraction of the tokens per scale (None = all)
    kv_keep: Optional[list] = None         # timing experiment only: fraction of this scale's tokens that STAY in the KV cache
                                           #   (None = the rows that were computed).  keep<1 & kv_keep=1 -> rows only;  keep=None & kv_keep<1 -> KV only
    logits: List[torch.Tensor] = field(default_factory=list)   # verify only (engine.record_logits)
    # ---- REAL token pruning (ver05): images stay meaningful
    prune: Optional[list] = None           # kept fraction of the tokens per scale (None / 1.0 = no pruning at that scale)
    prune_fill: str = "prev"               # what the pruned tokens get:  "prev" = logits of the previous scale, upsampled
                                           #                              "zero" = no refinement at this scale (zero residual code)
    prune_sel: str = "local"               # which tokens are computed: "local" = strongest local detail, "mean" = farthest from the mean token (ver05)
    keep_idx: Optional[torch.Tensor] = None      # runtime: token indices (sorted) computed at the current scale
    # ---- REAL KV-cache compression (ver06): all tokens of a scale are computed; afterwards only the kv_keep[si] most
    #      important ones stay in the cache for the later scales (kv_sel = "local" | "mean"; None = timing-only prefix mode)
    kv_sel: Optional[str] = None
    kv_idx: Optional[torch.Tensor] = None        # runtime: tokens of the current scale that stay in the cache
    prev_logits: Optional[torch.Tensor] = None   # runtime: [2,h,w,V] logits of the previous scale (prune_fill="prev")

    @property
    def n_scales(self):
        return len(self.scale_schedule)

    @property
    def done(self):
        return self.si >= self.n_scales

    def full_tokens(self):
        return _tok(self.scale_schedule[self.si])

    def next_tokens(self):
        """Rows (per stream) that the NEXT step really computes.  = all tokens unless `keep` shrinks this scale
        (go/no-go timing experiment: only the first ceil(keep*L) tokens go through the 40 blocks)."""
        L = self.full_tokens()
        if self.prune is not None and self.prune[self.si] < 1.0:
            return max(1, int(round(L * self.prune[self.si])))
        if self.keep is None or self.keep[self.si] >= 1.0:
            return L
        return max(1, int(round(L * self.keep[self.si])))

    def pruning_now(self):
        return self.prune is not None and self.prune[self.si] < 1.0


class _Ctx:
    pass


class MixedScaleEngine:
    def __init__(self, model, vae, slots: int, max_seq_tokens: int, attn_backend: str = "auto",
                 norm_backend: str = "torch", kv_dtype: torch.dtype = torch.bfloat16, record_bits: bool = False,
                 record_logits: bool = False, small_slots: int = 0, small_tokens: int = 0, qkv_backend: str = "torch",
                 vae_backend: str = "eager", group_attn: str = "loop", merge_kmax: int = 0):
        """slots: KV slots = requests in flight.  attn_backend: auto | fa_kvcache | sdpa.
        ver23, two sizes of KV space (small_slots > 0):
          slots        = number of BIG spaces  (max_seq_tokens tokens each: a request can run all its scales there)
          small_slots  = number of SMALL spaces (small_tokens tokens each: enough for the early scales only)
          A request is admitted into a SMALL space.  When its next scale no longer fits there, promote() copies its K/V
          into a free BIG space and frees the small one.  small_slots = 0 -> the old behaviour (everything in big spaces)."""
        m = model
        assert m.t2i and m.use_bit_label, "only the text-to-image bit-label Infinity path is supported"
        self.m, self.vae = m, vae
        self.blocks = list(m.unregistered_blocks)
        b0 = self.blocks[0]
        assert hasattr(b0, "sa") and b0.sa.cos_attn and not b0.sa.using_flash
        self.C, self.H, self.D = m.C, b0.sa.num_heads, b0.sa.head_dim
        self.rms = not isinstance(b0.ln_wo_grad, nn.LayerNorm)
        self.eps, self.head_eps = b0.norm_eps, m.head_nm.norm_eps
        self.only_first_lvl = bool(m.add_lvl_embeding_only_first_block)
        self.per_chunk = m.num_blocks_in_a_chunk
        self.patchify = bool(m.apply_spatial_patchify)
        self.rope_grid = getattr(m, "rope2d_freqs_grid", None)
        self.dev = next(m.parameters()).device
        self.is_cuda = self.dev.type == "cuda"
        if attn_backend == "auto":
            attn_backend = "fa_kvcache" if (HAS_FA_KVCACHE and not FA_IS_SHIM) else "sdpa"
        if attn_backend == "fa_kvcache":
            assert HAS_FA_KVCACHE, "flash_attn_with_kvcache not available"
        # ver12.  norm_backend "exact" = the original's norm ("orig") AND every request is computed ALONE inside a step.
        # Reason (check_batch_ver01): the ORIGINAL FFN / qkv linear give different last bits when more rows go into one
        # matrix multiply (original B=1 vs B=2 already differ).  Computing each request with its own rows keeps the
        # matrix shapes of the original B=1 run, so the result is bit-identical; scheduling and KV slots are unchanged.
        self.per_request = norm_backend == "exact"
        norm_backend = "orig" if self.per_request else norm_backend
        self.attn_backend, self.norm_backend, self.record_bits = attn_backend, norm_backend, record_bits
        self.record_logits = record_logits
        # ver25.  qkv_backend "fused" = the q / k preparation of the self-attention runs as one compiled function
        # (ops.qkv_prep), K / V are written into the cache with a plain slice copy when the streams are adjacent, and the
        # attention output of a single group is used without an extra copy.  "fused_eager" = the same math, not compiled.
        # ver27.  "fused2" = "fused" + the AdaLN kernel writes bf16 directly (norm_backend triton only; one cast less per use).
        #         vae_backend "compiled" = the VAE decode runs through torch.compile (its GroupNorm / activation small
        #         operations get fused).  The VAE runs after all tokens are sampled, so it cannot change which tokens are drawn.
        assert qkv_backend in ("torch", "fused", "fused2", "fused_eager")
        self.qkv_backend = qkv_backend
        self.adaln_bf16 = qkv_backend == "fused2" and norm_backend == "triton" and kv_dtype == torch.bfloat16
        self._vae_c = torch.compile(vae.decode) if vae_backend == "compiled" else None
        # ver28.  group_attn "merged": in one step, the self-attention / KV write / cross-attention of ALL requests that sit
        #   whose keys fit in merge_kmax tokens (cur + L <= merge_kmax; default = the small space size, = up to S8) run as
        #   ONE padded, masked SDPA call per KV tensor pool (small spaces / big spaces), instead of one call per
        #   (scale, cur) group.  Reason (LUT 12/5): at S0~S5 the step time is the time Python needs to issue the kernels,
        #   and every extra group adds its own kernels in all 40 blocks (+21 ms per extra scale).  Larger groups (S9~S12)
        #   keep the old per-group loop: their padding would be large and those steps are GPU-bound anyway.
        #   Same math; padded keys are masked out, so only the order of some sums can change (last bits).
        assert group_attn in ("loop", "merged")
        self.group_attn = group_attn
        self.merge_kmax = int(merge_kmax) if merge_kmax else int(small_tokens)
        # cross-attention with the text tokens: real flash varlen if present (or the shim when explicitly testing)
        self.use_fa_ca = flash_attn_varlen_kvpacked_func is not None and (not FA_IS_SHIM or attn_backend == "fa_kvcache")
        self.adt = kv_dtype
        self.slots, self.Lmax = slots, max_seq_tokens
        shape = (2 * slots, max_seq_tokens, self.H, self.D)
        balloc = torch.zeros if group_attn == "merged" else torch.empty   # ver28: padded keys are read (then masked) -> must be finite
        self.k_cache = [balloc(shape, device=self.dev, dtype=kv_dtype) for _ in self.blocks]
        self.v_cache = [balloc(shape, device=self.dev, dtype=kv_dtype) for _ in self.blocks]
        # ver23: slot ids 0..slots-1 = big spaces, slots..slots+small_slots-1 = small spaces
        self.n_big, self.n_small, self.Lsmall = slots, int(small_slots), int(small_tokens)
        assert self.n_small == 0 or 0 < self.Lsmall <= max_seq_tokens, "small_slots needs small_tokens (tokens that fit in a small space)"
        sshape = (2 * self.n_small, self.Lsmall, self.H, self.D)
        alloc = torch.zeros if group_attn == "merged" else torch.empty    # ver28: padded keys are read (then masked) -> must be finite
        self.k_small = [alloc(sshape, device=self.dev, dtype=kv_dtype) for _ in self.blocks] if self.n_small else []
        self.v_small = [alloc(sshape, device=self.dev, dtype=kv_dtype) for _ in self.blocks] if self.n_small else []
        self.free_big = list(range(slots))
        self.free_small = list(range(slots, slots + self.n_small))
        self.free_slots = self.free_small if self.n_small else self.free_big   # where NEW requests go (the run loop counts this list)
        self.n_promote = 0
        self._rope = {}

    # ---------------------------------------------------------------- ver23: big / small KV spaces
    def in_small(self, r):
        return r.slot >= self.n_big

    def needs_big(self, r):
        """True when r sits in a small space and the K/V its next step writes (cache[cur : cur+L]) do not fit there."""
        return self.in_small(r) and r.cur_len + r.next_tokens() > self.Lsmall

    def runnable(self, active):
        """Requests that can run in the next step.  A request that needs a big space but finds none free must wait.
        Big spaces are handed out to the most advanced requests first."""
        if not self.n_small:
            return list(active)
        free, out = len(self.free_big), []
        for r in sorted(active, key=lambda r: (-r.si, r.rid)):
            if self.needs_big(r):
                if free == 0:
                    continue
                free -= 1
            out.append(r)
        return out

    @torch.no_grad()
    def promote(self, r):
        """Move r from its small space into a free big space: copy the K/V written so far (both CFG streams, every
        block), then free the small space.  A plain copy: the values, and so the results, do not change."""
        assert self.in_small(r) and self.free_big, "promote: no free big KV space"
        new, old = self.free_big.pop(0), r.slot
        a, b, cur = 2 * (old - self.n_big), 2 * new, r.cur_len
        if cur:
            for src, dst in zip(self.k_small + self.v_small, self.k_cache + self.v_cache):
                dst[b:b + 2, :cur].copy_(src[a:a + 2, :cur])
        self.free_small.append(old)
        r.slot = new
        self.n_promote += 1

    def _stream0(self, r):
        """(k tensors, v tensors, index of r's first CFG stream inside them)"""
        if self.in_small(r):
            return self.k_small, self.v_small, 2 * (r.slot - self.n_big)
        return self.k_cache, self.v_cache, 2 * r.slot

    @staticmethod
    def kv_bytes_per_request(model, max_seq_tokens, kv_bytes=2):
        """2 CFG streams x Lmax x C x (K,V) x bytes x depth  (8B/1M: 11.24 GiB)"""
        return 2 * max_seq_tokens * model.C * 2 * kv_bytes * len(model.unregistered_blocks)

    def _ac(self):
        return torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=self.is_cuda)

    # ---------------------------------------------------------------- admission (= original preamble, B=1)
    @torch.no_grad()
    def admit(self, r: Request):
        with self._ac():
            self._admit(r)

    def _admit(self, r):
        assert self.free_slots, "no free KV slot"
        m = self.m
        r.slot = self.free_slots.pop(0)
        kv, lens, cu, mx = r.text_cond
        kv_un = kv.clone()
        tot = 0
        for le in lens:
            kv_un[tot:tot + le] = m.cfg_uncond[:le]
            tot += le
        kv = torch.cat((kv, kv_un), 0)
        cu = torch.cat((cu, cu[1:] + cu[-1]), 0)
        r.ca_lens = [int(lens[0]), int(lens[0])]
        kv = m.text_norm(kv)
        sos = cond = m.text_proj_for_sos((kv, cu, mx))                                   # [2, D]
        r.ca_kv = m.text_proj_for_ca(kv)                                                 # [Nk, C]
        r.next_input = sos.unsqueeze(1).expand(2, 1, -1) + m.pos_start.expand(2, 1, -1)  # [2,1,C]
        with torch.amp.autocast(self.dev.type, enabled=False):
            r.gss = m.shared_ada_lin(cond.float()).float().contiguous()                  # [2,1,6,C]
            r.head_ss = m.head_nm.ada_lin(cond.float()).view(-1, 2, self.C).contiguous() # [2,2,C]
        r.rng = torch.Generator(device=self.dev)
        r.rng.manual_seed(r.seed)
        r.si, r.cur_len, r.summed_codes, r.image, r.bits, r.logits = 0, 0, None, None, [], []
        r.keep_idx = r.prev_logits = r.kv_idx = None

    def release(self, r):
        (self.free_small if self.in_small(r) else self.free_big).append(r.slot)     # ver23
        r.slot = -1
        r.next_input = r.ca_kv = r.gss = r.head_ss = None
        r.keep_idx = r.prev_logits = r.kv_idx = None

    # ---------------------------------------------------------------- helpers
    def _h2d(self, arr, dtype=torch.int32):
        t = torch.as_tensor(np.asarray(arr), dtype=dtype)
        return t.pin_memory().to(self.dev, non_blocking=True) if self.is_cuda else t

    def _rope_slice(self, sched, si):
        key = (tuple(sched), si)
        t = self._rope.get(key)
        if t is None:
            grid = self.rope_grid[str(tuple(sched))].to(self.dev)           # [2,1,1,1,Lpad,half]
            start = sum(_tok(p) for p in sched[:si])
            t = grid[:, 0, 0, 0, start:start + _tok(sched[si])].contiguous()   # [2,L,half]
            self._rope[key] = t
        return t

    # ---------------------------------------------------------------- token pruning: which tokens are computed
    @staticmethod
    def _select_tokens(r, n_keep, sel=None):
        """Which tokens of this scale are computed.  The input of a scale is the up-sampled sum of all earlier scales,
        i.e. the current estimate of the image at this scale's resolution.
          "local": score = |token - average of its 3x3 neighbourhood|  (a high-pass filter on the token grid).
                   Textured / edge regions score high and are computed; flat regions (sky, blur) are skipped.
          "mean" : score = |token - mean of ALL tokens|  (ver05).  This prefers regions that differ from the global
                   average (e.g. a bright object), and can skip a textured region whose average is close to the mean.
        Returns n_keep token indices in raster order.  The two CFG streams share the choice."""
        return MixedScaleEngine._token_scores(r, sel).topk(n_keep).indices.sort().values

    @staticmethod
    def _token_scores(r, sel=None):
        x0 = r.next_input[0].float()                                          # [L, C]  (cond stream; uncond input is identical)
        if (sel or r.prune_sel) == "local":
            _, h, w = r.scale_schedule[r.si]
            g = x0.view(h, w, -1).permute(2, 0, 1).unsqueeze(0)               # [1, C, h, w]
            score = (g - F.avg_pool2d(g, 3, stride=1, padding=1, count_include_pad=False)).norm(dim=1).flatten()
        else:
            score = (x0 - x0.mean(0, keepdim=True)).norm(dim=-1)
        return score

    # ---------------------------------------------------------------- build the packed step (once per step)
    def _build(self, items):
        m, c = self.m, _Ctx()
        items = sorted(items, key=lambda r: (r.next_tokens(), r.cur_len, int(self.in_small(r)), r.rid))   # ver23: same space kind adjacent
        c.items = items
        xs, seg_len, sidx, scur, spool = [], [], [], [], []
        c.bf16_rows, row0 = [], 0                                              # ver11: row ranges whose step input is bf16
        for r in items:
            L = r.next_tokens()
            r.keep_idx = self._select_tokens(r, L) if r.pruning_now() else None
            r.kv_idx = None
            if r.kv_sel and r.kv_keep is not None and r.kv_keep[r.si] < 1.0 and r.si < r.n_scales - 1:   # last scale's K/V are never read again
                n_kv = max(1, int(round(r.full_tokens() * r.kv_keep[r.si])))
                if r.keep_idx is None:                                         # KV compression only
                    r.kv_idx = self._select_tokens(r, n_kv, sel=r.kv_sel)
                elif n_kv < L:                                                 # pruning + KV compression: keep the best of the COMPUTED tokens
                    sc = self._token_scores(r, r.kv_sel)[r.keep_idx]           #   (positions inside the rows this step writes)
                    r.kv_idx = sc.topk(n_kv).indices.sort().values
            inp = m.add_lvl_embeding(r.next_input, r.si, r.scale_schedule)    # in place, input dtype (as original)
            sel = inp[:, :L] if r.keep_idx is None else inp[:, r.keep_idx]     # [:, :L] = all tokens unless r.keep shrinks it
            xs.append(sel.reshape(2 * L, self.C).float())
            if sel.dtype == torch.bfloat16:                                    # ver11: scale >= 1 input (word_embed under autocast)
                c.bf16_rows.append((row0, row0 + 2 * L))
            row0 += 2 * L
            seg_len += [L, L]
            assert not self.needs_big(r), "this request must be promoted to a big KV space before the step"
            s0 = self._stream0(r)[2]                                           # ver23: index inside its own (big or small) tensors
            sidx += [s0, s0 + 1]
            spool += [int(self.in_small(r))] * 2
            scur += [r.cur_len, r.cur_len]
        c.x = torch.cat(xs, 0).contiguous()
        c.T, c.S = c.x.shape[0], len(seg_len)
        c.seg = self._h2d(np.repeat(np.arange(c.S), seg_len))
        c.gss = torch.cat([r.gss for r in items], 0)                          # [S,1,6,C]
        hs = torch.cat([r.head_ss for r in items], 0)                         # [S,2,C]
        c.head_scale, c.head_shift = hs[:, 0], hs[:, 1]
        def rope_of(r):                                                       # positions of the tokens that are really computed
            t = self._rope_slice(r.scale_schedule, r.si)
            return t[:, :r.next_tokens()] if r.keep_idx is None else t[:, r.keep_idx]
        c.rope = torch.cat([rope_of(r) for r in items for _ in (0, 1)], 1) if self.rope_grid is not None else None
        c.ropeF = None                                                        # ver25: built on first use by _self_attn_fused
        if not self.only_first_lvl:
            c.lvl_emb = m.lvl_embed(self._h2d(np.repeat([r.si for r in items for _ in (0, 1)], seg_len), torch.long))
        # cross-attention (flash varlen path)
        k_lens = [l for r in items for l in r.ca_lens]
        c.cu_q = self._h2d(np.concatenate([[0], np.cumsum(seg_len)]))
        c.cu_k = self._h2d(np.concatenate([[0], np.cumsum(k_lens)]))
        c.max_q, c.max_k = max(seg_len), max(k_lens)
        c.ca_kv = torch.cat([r.ca_kv for r in items], 0)
        k_off = np.concatenate([[0], np.cumsum(k_lens)])
        # self-attention groups: contiguous streams with the same (L, cur)
        c.groups, tok0, j = [], 0, 0
        while j < c.S:
            L, cur, n = seg_len[j], scur[j], 1
            while j + n < c.S and seg_len[j + n] == L and scur[j + n] == cur and spool[j + n] == spool[j]:
                n += 1
            idx = sidx[j:j + n]
            g = dict(tok0=tok0, L=L, n=n, cur=cur, idx_list=idx, small=spool[j],
                     idx=self._h2d(idx), cur_t=self._h2d([cur] * n),
                     contiguous=(idx == list(range(idx[0], idx[0] + n))))
            if not self.use_fa_ca:               # padded text-kv gather + mask for the SDPA cross-attn fallback
                ks = [k_lens[j + t] for t in range(n)]
                mk = max(ks)
                rows = np.zeros((n, mk), dtype=np.int64)
                msk = np.zeros((n, 1, 1, mk), dtype=bool)
                for t in range(n):
                    rows[t, :ks[t]] = np.arange(k_off[j + t], k_off[j + t] + ks[t])
                    msk[t, 0, 0, :ks[t]] = True
                g["ca_rows"] = self._h2d(rows, torch.long)
                g["ca_mask"] = torch.as_tensor(msk).to(self.dev)
            c.groups.append(g)
            tok0 += n * L
            j += n
        c.mg = self._build_merged(c, seg_len, sidx, scur, spool, k_off, k_lens)   # ver28 (empty list = old behaviour)
        return c

    def _build_merged(self, c, seg_len, sidx, scur, spool, k_off, k_lens):
        """ver28: for each KV pool (small spaces, big spaces), the groups whose keys fit in merge_kmax tokens are merged
        into ONE padded call, if there are 2 or more such groups (with 1 group nothing is saved).  Index tensors:
          rows        : step rows (tokens) of the merged streams, stream by stream
          srow / prow : for each such row, its stream number (0..Sm-1) and its position inside the stream
          kslot / kpos: where its K/V go in the pool's cache  (slot of the stream, cur + position)
          gslot       : [Sm] cache slot of each stream;  kmask : [Sm,1,1,Kmax] key j is valid if j < cur + L
          ca_rows / ca_mask : padded text tokens of each stream for the cross-attention (SDPA fallback)
        The merged groups get g["merged"] = True and are skipped by the per-group loops."""
        out = []
        if not (self.group_attn == "merged" and self.attn_backend == "sdpa" and self.qkv_backend == "torch"):
            return out
        row0 = np.concatenate([[0], np.cumsum(seg_len)])
        for pool in (1, 0):
            gs = [g for g in c.groups if g["small"] == pool and g["cur"] + g["L"] <= self.merge_kmax]
            if len(gs) < 2:
                continue
            for g in gs:
                g["merged"] = True
            js = [j for j in range(c.S) if spool[j] == pool and scur[j] + seg_len[j] <= self.merge_kmax]
            Lmax, Kmax = max(seg_len[j] for j in js), max(scur[j] + seg_len[j] for j in js)
            rows, srow, prow, kslot, kpos = [], [], [], [], []
            kmask = np.zeros((len(js), 1, 1, Kmax), dtype=bool)
            for s, j in enumerate(js):
                L = seg_len[j]
                rows.append(np.arange(row0[j], row0[j] + L)); srow.append(np.full(L, s)); prow.append(np.arange(L))
                kslot.append(np.full(L, sidx[j])); kpos.append(scur[j] + np.arange(L))
                kmask[s, 0, 0, :scur[j] + L] = True
            cat = lambda a: self._h2d(np.concatenate(a), torch.long)
            mg = dict(small=pool, Sm=len(js), Lmax=Lmax, Kmax=Kmax, rows=cat(rows), srow=cat(srow), prow=cat(prow),
                      kslot=cat(kslot), kpos=cat(kpos), gslot=self._h2d([sidx[j] for j in js], torch.long),
                      kmask=torch.as_tensor(kmask).to(self.dev))
            if not self.use_fa_ca:
                mk = max(k_lens[j] for j in js)
                car = np.zeros((len(js), mk), dtype=np.int64)
                cam = np.zeros((len(js), 1, 1, mk), dtype=bool)
                for s, j in enumerate(js):
                    car[s, :k_lens[j]] = np.arange(k_off[j], k_off[j] + k_lens[j])
                    cam[s, 0, 0, :k_lens[j]] = True
                mg["ca_rows"], mg["ca_mask"] = self._h2d(car, torch.long), torch.as_tensor(cam).to(self.dev)
            out.append(mg)
        return out

    # ---------------------------------------------------------------- attention
    def _self_attn(self, li, sa, h, c):
        T, H, D = c.T, self.H, self.D
        qkv = F.linear(h, sa.mat_qkv.weight, bias=torch.cat((sa.q_bias, sa.zero_k_bias, sa.v_bias))).view(T, 3, H, D)
        if self.qkv_backend != "torch" and c.rope is not None and self.attn_backend == "sdpa":
            return self._self_attn_fused(li, sa, qkv, c)                      # ver25
        q, k, v = qkv.unbind(1)
        scale_mul = sa.scale_mul_1H11.clamp_max(sa.max_scale_mul).exp().view(H, 1)
        q = F.normalize(q, dim=-1, eps=1e-12).mul(scale_mul).contiguous()
        k = F.normalize(k, dim=-1, eps=1e-12).contiguous()
        v = v.contiguous()
        if c.rope is not None:
            with torch.autocast(self.dev.type, enabled=False):
                qk = torch.stack((q, k), 0).reshape(2, T, H, D // 2, 2)
                cos, sin = c.rope[0][:, None, :], c.rope[1][:, None, :]
                qk = torch.stack([cos * qk[..., 0] - sin * qk[..., 1],
                                  sin * qk[..., 0] + cos * qk[..., 1]], dim=-1).reshape(2, T, H, D)
                q, k = qk.unbind(0)
        q, k, v = q.to(self.adt), k.to(self.adt), v.to(self.adt)
        out = torch.empty((T, H, D), device=h.device, dtype=self.adt)
        for mg in c.mg:                                                       # ver28: merged groups, ONE call per pool
            ks, vs = (self.k_small[li], self.v_small[li]) if mg["small"] else (self.k_cache[li], self.v_cache[li])
            ks.index_put_((mg["kslot"], mg["kpos"]), k[mg["rows"]])
            vs.index_put_((mg["kslot"], mg["kpos"]), v[mg["rows"]])
            qp = q.new_zeros((mg["Sm"], mg["Lmax"], H, D))
            qp.index_put_((mg["srow"], mg["prow"]), q[mg["rows"]])
            kk, vv = ks[mg["gslot"], :mg["Kmax"]], vs[mg["gslot"], :mg["Kmax"]]
            o = F.scaled_dot_product_attention(qp.transpose(1, 2), kk.transpose(1, 2), vv.transpose(1, 2),
                                               attn_mask=mg["kmask"], scale=sa.scale)
            out[mg["rows"]] = o.transpose(1, 2)[mg["srow"], mg["prow"]]
        for g in c.groups:
            if g.get("merged"):
                continue
            a, L, n, cur = g["tok0"], g["L"], g["n"], g["cur"]
            kc, vc = (self.k_small[li], self.v_small[li]) if g["small"] else (self.k_cache[li], self.v_cache[li])   # ver23
            sl = slice(a, a + n * L)
            if self.attn_backend == "fa_kvcache":
                o = flash_attn_with_kvcache(q[sl].view(n, L, H, D), kc, vc, k=k[sl].view(n, L, H, D),
                                            v=v[sl].view(n, L, H, D), cache_seqlens=g["cur_t"],
                                            cache_batch_idx=g["idx"], softmax_scale=sa.scale, causal=False)
                out[sl] = o.reshape(n * L, H, D)
            else:    # SDPA: all n streams of the group share (L, cur) -> ONE batched call
                ix = g["idx"].long()
                kc[ix, cur:cur + L] = k[sl].view(n, L, H, D)
                vc[ix, cur:cur + L] = v[sl].view(n, L, H, D)
                if g["contiguous"]:                                   # zero-copy view when slots are adjacent
                    i0 = g["idx_list"][0]
                    kk, vv = kc[i0:i0 + n, :cur + L], vc[i0:i0 + n, :cur + L]
                else:
                    kk, vv = kc[ix, :cur + L], vc[ix, :cur + L]
                o = F.scaled_dot_product_attention(q[sl].view(n, L, H, D).transpose(1, 2), kk.transpose(1, 2),
                                                   vv.transpose(1, 2), scale=sa.scale)
                out[sl] = o.transpose(1, 2).reshape(n * L, H, D)
        return sa.proj(out.view(T, self.C))

    def _self_attn_fused(self, li, sa, qkv, c):
        """ver25: same result as the rest of _self_attn up to the last bits, with fewer GPU kernels."""
        T, H, D = c.T, self.H, self.D
        if c.ropeF is None:
            c.ropeF = rope_full(c.rope)                                       # once per step, shared by the 40 blocks
        scale_mul = sa.scale_mul_1H11.clamp_max(sa.max_scale_mul).exp().view(1, H, 1).float()
        with torch.autocast(self.dev.type, enabled=False):
            q, k = qkv_prep(qkv, scale_mul, c.ropeF[0], c.ropeF[1], compiled=self.qkv_backend in ("fused", "fused2"),
                            out_bf16=self.adt == torch.bfloat16)
        v = qkv[:, 2]
        out = None
        for g in c.groups:
            a, L, n, cur = g["tok0"], g["L"], g["n"], g["cur"]
            kc, vc = (self.k_small[li], self.v_small[li]) if g["small"] else (self.k_cache[li], self.v_cache[li])
            sl = slice(a, a + n * L)
            if g["contiguous"]:                                               # adjacent streams: one slice copy, then a view
                i0 = g["idx_list"][0]
                kc[i0:i0 + n, cur:cur + L].copy_(k[sl].view(n, L, H, D))
                vc[i0:i0 + n, cur:cur + L].copy_(v[sl].view(n, L, H, D))
                kk, vv = kc[i0:i0 + n, :cur + L], vc[i0:i0 + n, :cur + L]
            else:
                ix = g["idx"].long()
                kc[ix, cur:cur + L] = k[sl].view(n, L, H, D).to(kc.dtype)
                vc[ix, cur:cur + L] = v[sl].view(n, L, H, D).to(vc.dtype)
                kk, vv = kc[ix, :cur + L], vc[ix, :cur + L]
            o = F.scaled_dot_product_attention(q[sl].view(n, L, H, D).transpose(1, 2), kk.transpose(1, 2),
                                               vv.transpose(1, 2), scale=sa.scale)
            if len(c.groups) == 1:
                return sa.proj(o.transpose(1, 2).reshape(T, self.C))
            if out is None:
                out = torch.empty((T, H, D), device=qkv.device, dtype=o.dtype)
            out[sl] = o.transpose(1, 2).reshape(n * L, H, D)
        return sa.proj(out.view(T, self.C))

    def _cross_attn(self, ca, qn, c):
        T, H, D = c.T, self.H, self.D
        Nk = c.ca_kv.shape[0]
        kv = F.linear(c.ca_kv, weight=ca.mat_kv.weight,
                      bias=torch.cat((ca.zero_k_bias, ca.v_bias))).view(Nk, 2, H, D).contiguous()
        q = ca.mat_q(qn).view(T, H, D).contiguous()
        if self.use_fa_ca:
            qq, kk = (q.to(torch.bfloat16), kv.to(torch.bfloat16)) if q.dtype == torch.float32 else (q, kv)
            o = flash_attn_varlen_kvpacked_func(q=qq, kv=kk, cu_seqlens_q=c.cu_q, cu_seqlens_k=c.cu_k,
                                                max_seqlen_q=c.max_q, max_seqlen_k=c.max_k, dropout_p=0,
                                                softmax_scale=ca.scale).reshape(T, -1)
            o = o.float() if q.dtype == torch.float32 else o
            return ca.proj(o)
        f32 = q.dtype == torch.float32          # original: fp32 q is cast to bf16 for the attention, result back to fp32
        if f32:
            q, kv = q.to(torch.bfloat16), kv.to(torch.bfloat16)
        out = torch.empty((T, H, D), device=q.device, dtype=q.dtype)
        for mg in c.mg:                                                       # ver28: merged groups, ONE call per pool
            qp = q.new_zeros((mg["Sm"], mg["Lmax"], H, D))
            qp.index_put_((mg["srow"], mg["prow"]), q[mg["rows"]])
            kvp = kv[mg["ca_rows"]]                                           # [Sm, mk, 2, H, D]
            o = F.scaled_dot_product_attention(qp.transpose(1, 2), kvp[:, :, 0].transpose(1, 2), kvp[:, :, 1].transpose(1, 2),
                                               attn_mask=mg["ca_mask"], scale=ca.scale)
            out[mg["rows"]] = o.transpose(1, 2)[mg["srow"], mg["prow"]]
        for g in c.groups:
            if g.get("merged"):
                continue
            a, L, n = g["tok0"], g["L"], g["n"]
            sl = slice(a, a + n * L)
            kvp = kv[g["ca_rows"]]                                     # [n, mk, 2, H, D]
            o = F.scaled_dot_product_attention(q[sl].view(n, L, H, D).transpose(1, 2), kvp[:, :, 0].transpose(1, 2),
                                               kvp[:, :, 1].transpose(1, 2), attn_mask=g["ca_mask"], scale=ca.scale)
            out[sl] = o.transpose(1, 2).reshape(n * L, H, D)
        return ca.proj(out.view(T, -1).float() if f32 else out.view(T, -1))

    # ---------------------------------------------------------------- packed forward
    def _forward(self, c):
        x, seg, nb = c.x, c.seg, self.norm_backend
        for li, b in enumerate(self.blocks):
            if (not self.only_first_lvl) and li > 0 and li % self.per_chunk == 0:
                x.add_(c.lvl_emb)
            with torch.amp.autocast(self.dev.type, enabled=False):
                g1, g2, s1, s2, sh1, sh2 = [t.squeeze(1) for t in (b.ada_gss + c.gss).unbind(2)]   # [S,C]
            h = seg_adaln(x, seg, s1, sh1, self.eps, self.rms, nb, out_bf16=self.adaln_bf16)
            seg_gated_residual_(x, self._self_attn(li, b.sa, h, c), seg, g1, round_bf16=True, backend=nb)
            if li == 0:
                # ver11.  In the original, the input of a step with scale >= 1 is bf16, so the FIRST residual of the step
                # is a bf16 + bf16 addition whose result is rounded to bf16 (x becomes fp32 only at the cross-attn line
                # right below).  The engine keeps x in fp32, so it must round these rows once here.
                # fp32 add then round-to-bf16 is exactly how a bf16 add is computed, so this is bit-identical.
                for t0, t1 in c.bf16_rows:
                    x[t0:t1].copy_(x[t0:t1].to(torch.bfloat16))
            x.add_(self._cross_attn(b.ca, b.ca_norm(x), c).float().mul_(b.ca_gamma))
            h = seg_adaln(x, seg, s2, sh2, self.eps, self.rms, nb, out_bf16=self.adaln_bf16)
            seg_gated_residual_(x, b.ffn(h), seg, g2, round_bf16=False, backend=nb)
        with torch.amp.autocast(self.dev.type, enabled=False):
            return self.m.head(seg_adaln(x, seg, c.head_scale, c.head_shift, self.head_eps, self.rms, nb))

    def _decode(self, z):
        """ver27: VAE decode, compiled if asked.  If the compiled function fails, fall back to the normal one for good."""
        if self._vae_c is not None:
            try:
                return self._vae_c(z)
            except Exception as e:                                            # noqa: BLE001
                print(f"[engine] compiled VAE decode failed ({type(e).__name__}: {str(e)[:200]}) -> normal VAE decode", flush=True)
                self._vae_c = None
        return self.vae.decode(z)

    # ---------------------------------------------------------------- per-request tail (= original per-scale tail, B=1)
    def _advance(self, r, logits_2L):
        m, vae = self.m, self.vae
        si, pn = r.si, r.scale_schedule[r.si]
        L = _tok(pn)
        L_kept = r.next_tokens()
        kidx = r.keep_idx
        V = logits_2L.shape[-1]
        if L_kept != L:                          # some tokens were not computed
            if kidx is not None and r.prune_fill == "prev" and r.prev_logits is not None:
                # pruned tokens reuse the prediction of the previous scale at the same image position
                full = F.interpolate(r.prev_logits.permute(0, 3, 1, 2), size=(pn[1], pn[2]), mode="bilinear",
                                     align_corners=False).permute(0, 2, 3, 1).reshape(2, L, V).to(logits_2L.dtype)
            else:                                # "zero" fill (masked below) / timing experiment
                full = logits_2L.new_zeros(2, L, V)
            if kidx is None:
                full[:, :L_kept] = logits_2L.view(2, L_kept, V)
            else:
                full[:, kidx] = logits_2L.view(2, L_kept, V)
            logits_2L = full.reshape(2 * L, V)
        if r.prune is not None and r.prune_fill == "prev":
            nxt_pruned = si + 1 < r.n_scales and r.prune[si + 1] < 1.0
            r.prev_logits = logits_2L.view(2, pn[1], pn[2], V).float() if nxt_pruned else None
        last = r.n_scales - 1
        vsched = [(p, 2 * h, 2 * w) for p, h, w in r.scale_schedule] if self.patchify else r.scale_schedule
        if self.record_logits:
            r.logits.append(logits_2L.view(2, L, -1).float().clone())
        if r.force_bits is not None:            # teacher forcing: exactly the tensor the original gave to indices_to_codes
            idx = r.force_bits[si]
        else:
            lg = logits_2L.view(2, L, -1).mul(1 / r.tau)
            lg = r.cfg * lg[:1] + (1 - r.cfg) * lg[1:]
            lg = lg.reshape(1, -1, 2)
            idx = _sample(lg, rng=r.rng, top_k=r.top_k or m.top_k, top_p=r.top_p or m.top_p, num_samples=1)[:, :, 0]
            idx = idx.reshape(1, L, -1).reshape(1, pn[1], pn[2], -1)
            if self.patchify:
                idx = F.pixel_shuffle(idx.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)
            idx = idx.unsqueeze(1)
        if self.record_bits:
            r.bits.append(idx)
        codes = vae.quantizer.lfq.indices_to_codes(idx, label_type="bit_label")
        if kidx is not None and L_kept != L and r.prune_fill == "zero":   # pruned tokens add nothing at this scale
            mk = codes.new_zeros(L)
            mk[kidx] = 1
            mk = F.interpolate(mk.view(1, 1, pn[1], pn[2]), size=codes.shape[-2:], mode="nearest")
            codes = codes * mk.view(*([1] * (codes.dim() - 2)), *codes.shape[-2:])
        up = vae.quantizer.z_interplote_up
        if si != last:
            add = F.interpolate(codes, size=vsched[-1], mode=up)
            r.summed_codes = add if r.summed_codes is None else r.summed_codes + add
            nxt = F.interpolate(r.summed_codes, size=vsched[si + 1], mode=up).squeeze(-3)
            if self.patchify:
                nxt = F.pixel_unshuffle(nxt, 2)
            nxt = nxt.reshape(*nxt.shape[:2], -1).permute(0, 2, 1)
            r.next_input = m.word_embed(m.norm0_ve(nxt)).repeat(2, 1, 1)           # [2, L_next, C]
        else:
            r.summed_codes = codes if r.summed_codes is None else r.summed_codes + codes
            img = self._decode(r.summed_codes.squeeze(-3))
            r.image = ((img + 1) / 2).permute(0, 2, 3, 1).mul_(255).to(torch.uint8).flip(dims=(3,))
        # KV growth: normally the rows just computed.  kv_keep overrides it (timing experiment):
        #   kv_keep=1.0 with keep<1 -> the cache still grows by the FULL L (rows-only reduction; the uncomputed tail keeps old finite values)
        #   kv_keep<1  with keep=None -> all L rows were computed and attended now, but only the first part stays for LATER scales (KV-only reduction)
        grow = L_kept if r.kv_keep is None else max(1, int(round(L * r.kv_keep[si])))
        if kidx is not None:                     # real pruning: the cache cannot keep more tokens than were computed
            grow = min(grow, L_kept)
        r.cur_len += grow
        r.si += 1

    # ---------------------------------------------------------------- KV-cache compression
    def _compact_kv(self, r):
        """The step just wrote the K/V of ALL L tokens of this scale at cache[cur : cur+L] (both CFG streams, 40 blocks).
        Keep only the chosen tokens: move them to the front, cache[cur : cur+n].  _advance then grows cur_len by n,
        so later scales attend to a shorter cache."""
        ks, vs, s0 = self._stream0(r)                                          # ver23
        cur, n = r.cur_len, r.kv_idx.numel()
        src = (r.kv_idx + cur).long()
        for t in ks + vs:
            t[s0:s0 + 2, cur:cur + n] = t[s0:s0 + 2].index_select(1, src)

    # ---------------------------------------------------------------- public
    @torch.no_grad()
    def step(self, items, advance: bool = True):
        assert len({r.rid for r in items}) == len(items)
        if self.per_request and len(items) > 1:                                # ver12: one forward per request, same step
            items = sorted(items, key=lambda r: (r.next_tokens(), r.cur_len, r.rid))
            return torch.cat([self.step([r], advance) for r in items], 0)
        with self._ac():
            c = self._build(items)
            logits = self._forward(c)
            if advance:
                for r in c.items:
                    if r.kv_idx is not None:
                        self._compact_kv(r)
                off = 0
                for r in c.items:
                    n2 = 2 * r.next_tokens()
                    self._advance(r, logits[off:off + n2])
                    off += n2
        return logits

    @torch.no_grad()
    def run(self, requests, policy, log_steps=True, keep_images=True):
        """keep_images=False: drop every finished image right after its VAE decode (throughput runs with very many
        requests: 1024 images of 1024x1024 would otherwise sit on the GPU, 3 MiB each)."""
        from collections import deque
        waiting, active, step, log = deque(requests), [], 0, []
        ulog = usagelog.enabled()                                             # ver22
        while waiting or active:
            for _ in range(policy.n_admit(step, active, waiting, len(self.free_slots))):
                r = waiting.popleft()
                self.admit(r)
                active.append(r)
            run = policy.select(step, self.runnable(active))                  # ver23: only requests that have (or can get) the space they need
            assert run, f"policy {policy} selected nothing at step {step}"
            for r in run:
                if self.needs_big(r):
                    self.promote(r)
            if log_steps:
                log.append([(r.rid, r.si, r.next_tokens()) for r in run])
            if ulog:                                                          # ver22: usage runs only (PFW_USAGE_LOG set)
                label = "+".join(f"S{si}" for si in sorted((r.si for r in run), reverse=True))
                torch.cuda.synchronize()
                t_step = time.perf_counter()
            self.step(run)
            if ulog:
                torch.cuda.synchronize()
                usagelog.mark_step(t_step, time.perf_counter(), label)
            for r in [r for r in active if r.done]:
                self.release(r)
                if not keep_images:
                    r.image = None
            active = [r for r in active if not r.done]
            step += 1
        return log
