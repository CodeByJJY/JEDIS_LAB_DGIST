"""vLLM 0.34.0 위에서 원본 Infinity-8B 를 돌리는 모델 파일 (vllmkv_ver03).

ver03: vLLM 이 시작할 때 하는 측정용 forward (가짜 입력) 에서도 실제와 같은 크기의 계산을 한다
       (40 층 전부 + logits + VAE 복원 1 장).  ver01 은 이때 아무 계산도 하지 않아 vLLM 이 중간 계산 메모리를 0.36 GiB 로 재고
       KV 를 크게 잡았다 -> N=2 의 VAE 복원에서 OOM.  이제 KV 크기는 vLLM 이 잰 값으로 vLLM 이 정한다.

- vLLM 소스, 원본 Infinity 코드 파일은 고치지 않는다.  원본 모듈과 원본 가중치를 그대로 불러 쓴다.
- self-attention 의 K/V 는 vLLM 이 관리한다 (PagedAttention KV block, prefix caching, continuous batching).
- vLLM 이 보는 요청 1개 = 이미지 1장의 한 줄(cond 또는 uncond) 의 scale 1개.  입력 token 수 = 앞 scale 까지 누적 + n_si.
  한 줄의 token 번호는 모두 같은 값(BASE + 2*uid + 줄) 이라 prefix cache 가 다른 이미지·줄과 섞이지 않고, 모델은 token 번호로 이미지를 찾는다.
- 같은 scale 안 token 끼리 서로 다 보게: vLLM 의 PrefixLM(bidirectional 구간) 기능.  Triton attention backend 의
  attn_metadata.mm_prefix_range_tensor 에 scale 13 개의 [시작, 끝] 위치를 넣는다 (triton_attention_helpers.py: (causal) OR (query 와 key 가 같은 구간)).
  vLLM 이 multimodal 입력에서 채우는 값과 같은 칸을 모델 파일이 forward 시작에서 채운다.  = 원본 Infinity 의 block-causal 계산.
- vLLM 의 KV block 은 16 token 단위라 prefix cache 는 16 의 배수까지만 재사용된다.  앞 scale 의 끝 token 이 다시 계산되어도
  위 mask 덕분에 값이 같고, 모델은 scale 마다의 입력을 보관해 둔다.
- CFG 는 원본 실행 인자대로 logits 에서 섞는다 (--cfg_insertion_layer 0).
"""
import os
import shlex
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE_ID, DUMMY_ID = 16, 3
_G = {}          # 원본 객체 (nn.Module 에 등록하지 않는다: vLLM 의 dummy 초기화가 원본 가중치를 덮지 않게)
_IMGS = {}       # uid -> _Img
INFO = {}        # uid -> (kind, pidx).  요청을 넣는 쪽(같은 프로세스)이 채운다


def _run_infinity():
    """원본 tools/run_infinity.py 를 파일 경로로 읽는다 (다른 'tools' 패키지와 섞이지 않게).  작업 폴더 = 원본 Infinity 폴더."""
    import importlib.util, sys as _s
    if "run_infinity" in _s.modules:
        return _s.modules["run_infinity"]
    spec = importlib.util.spec_from_file_location("run_infinity", os.path.join(os.getcwd(), "tools", "run_infinity.py"))
    mod = importlib.util.module_from_spec(spec); _s.modules["run_infinity"] = mod; spec.loader.exec_module(mod)
    return mod

def _load_original():
    """원본 tools/run_infinity.py 의 함수로, A 와 같은 인자(INF_ARGS)로 원본 모델을 읽는다."""
    ri = _run_infinity()
    add_common_arguments, load_tokenizer, load_visual_tokenizer, load_transformer, encode_prompt = (
        ri.add_common_arguments, ri.load_tokenizer, ri.load_visual_tokenizer, ri.load_transformer, ri.encode_prompt)
    from infinity.utils.dynamic_resolution import dynamic_resolution_h_w
    p = argparse.ArgumentParser()
    add_common_arguments(p)
    args = p.parse_args(shlex.split(os.environ["INF_ARGS"]))
    cfg = list(map(float, args.cfg.split(',')))
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)          # SGLang 은 기본 dtype 을 bf16 으로 바꿔 둔다. 원본 스크립트와 같게 fp32 로 만든다
    try:
        with torch.device("cpu"):                   # 원본 스크립트처럼 CPU 에서 만들고, 원본 함수가 직접 cuda 로 옮긴다
            tok, enc = load_tokenizer(t5_path=args.text_encoder_ckpt)
            vae = load_visual_tokenizer(args)
            inf = load_transformer(vae, args)
    finally:
        torch.set_default_dtype(old)
    assert int(args.add_lvl_embeding_only_first_block) == 1 and int(args.use_bit_label) == 1 and int(args.vae_type) != 0
    assert int(args.cfg_insertion_layer) == 0, "CFG 를 logits 에서 섞는 경우만 cond/uncond 를 다른 요청으로 나눌 수 있다"
    assert not inf.use_flex_attn and not inf.unregistered_blocks[0].sa.using_flash and inf.unregistered_blocks[0].sa.cos_attn
    sched = dynamic_resolution_h_w[args.h_div_w_template][args.pn]['scales']
    sched = [(1, h, w) for (_, h, w) in sched]
    cum = [0]
    for pt, ph, pw in sched:
        cum.append(cum[-1] + pt * ph * pw)
    _G.update(args=args, tok=tok, enc=enc, vae=vae, inf=inf, encode_prompt=encode_prompt, sched=sched, cum=cum,
              vae_sched=[(pt, 2 * ph, 2 * pw) for pt, ph, pw in sched] if inf.apply_spatial_patchify else sched,
              cfg=cfg if len(cfg) > 1 else [cfg[0]] * len(sched), tau=[float(args.tau)] * len(sched),
              seed=int(os.environ.get("INF_SEED", args.seed)), top_k=900, top_p=0.97,       # gen_one_img 의 기본값
              out=os.environ.get("INF_OUT", "."),
              tp_prompts=[l.strip() for l in open(os.environ["INF_TP_PROMPTS"]) if l.strip()],
              acc_prompts=_read_acc_prompts(os.environ["INF_PROMPTS"]))
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)          # 인코딩도 원본 스크립트와 같은 기본 dtype(fp32) 에서
    try:
        _G["tp_text"] = [_encode_one(tok, enc, s) for s in _G["tp_prompts"]]
        _G["acc_text"] = [_encode_one(tok, enc, s) for s in _G["acc_prompts"]]
    finally:
        torch.set_default_dtype(old)


@torch.no_grad()
def _encode_one(tok, enc, prompt):
    """12/6 pfw common.encode_one 과 같은 식 (= 원본 encode_prompt, B=1, print 없음).  autocast 밖에서 부른다."""
    t = tok(text=[prompt], max_length=512, padding="max_length", truncation=True, return_tensors="pt")
    ids, mask = t.input_ids.cuda(non_blocking=True), t.attention_mask.cuda(non_blocking=True)
    feats = enc(input_ids=ids, attention_mask=mask)["last_hidden_state"].float()
    lens = mask.sum(dim=-1).tolist()
    cu = F.pad(mask.sum(dim=-1).to(dtype=torch.int32).cumsum_(0), (1, 0))
    kv = torch.cat([f[:l] for l, f in zip(lens, feats.unbind(0))], 0)
    return kv, lens, cu, max(lens)


def _read_acc_prompts(path):
    import json
    d = json.load(open(path))
    if isinstance(d, dict):
        d = list(d.values())
    out = []
    for x in d:
        if isinstance(x, str):
            out.append(x)
        else:
            for k in ("prompt", "text", "caption"):
                if k in x:
                    out.append(x[k]); break
            else:
                raise ValueError(f"프롬프트 항목에서 prompt 를 찾지 못함: {x}")
    return out


class _Img:
    """이미지 1장 (cond 줄 0, uncond 줄 1) 의 상태.  원본 autoregressive_infer_cfg 의 지역 변수를 옮겨 놓은 것."""
    def __init__(self, text, kind, pidx):
        g, inf = _G, _G["inf"]
        self.kind, self.pidx = kind, pidx                          # text = 미리 인코딩한 (kv_compact, lens, cu_seqlens_k, max_seqlen_k)
        with torch.autocast("cuda", dtype=torch.bfloat16):                                         # 원본: gen_one_img 의 autocast 안
            kv_compact, lens, cu_seqlens_k, max_seqlen_k = text
            kv_compact_un = kv_compact.clone()
            total = 0
            for le in lens:
                kv_compact_un[total:total + le] = inf.cfg_uncond[:le]
                total += le
            kv_compact = torch.cat((kv_compact, kv_compact_un), dim=0)
            cu_seqlens_k = torch.cat((cu_seqlens_k, cu_seqlens_k[1:] + cu_seqlens_k[-1]), dim=0)
            kv_compact = inf.text_norm(kv_compact)
            sos = cond_BD = inf.text_proj_for_sos((kv_compact, cu_seqlens_k, max_seqlen_k))
            kv_compact = inf.text_proj_for_ca(kv_compact)
            last_stage = sos.unsqueeze(1).expand(2, 1, -1) + inf.pos_start.expand(2, 1, -1)
            with torch.autocast("cuda", enabled=False):
                gss = inf.shared_ada_lin(cond_BD.float()).float().contiguous()
        cu = cu_seqlens_k.tolist()
        self.cond_BD = cond_BD                                     # [2, D]
        self.gss = gss                                             # [2, 1, 6, C]
        self.ca_kv = [kv_compact[cu[r]:cu[r + 1]] for r in range(2)]
        self.s0_x = last_stage                                     # [2, 1, C]
        self.feats = {}                                            # scale -> 그 scale 의 입력 (word_embed 전), [1, hw, d]
        self.logits = [dict(), dict()]
        self.summed_codes = 0
        self.rng = torch.Generator(device="cuda")
        self.rng.manual_seed(_G["seed"])                           # 원본: g_seed=args.seed 로 이미지마다 다시 seed

    def x_slice(self, r, s, a, b):
        """scale s 입력의 a~b 번째 token.  원본: S0 는 sos+pos_start (줄마다 다름), 그 뒤는 word_embed(norm0_ve(..)) 를 두 줄에 복사.
        word_embed, norm0_ve 는 token 마다 따로 계산되므로 잘라서 계산해도 값이 같다.  lvl embedding 은 scale 전체에 같은 값."""
        inf = _G["inf"]
        if s == 0:
            x = self.s0_x[r:r + 1].clone()
        else:
            x = inf.word_embed(inf.norm0_ve(self.feats[s][:, a:b]))
        x[:, :] += inf.lvl_embed(s * torch.ones((1, x.shape[1]), dtype=torch.int).to(x.device))   # 원본 add_lvl_embeding 과 같은 식
        return x


def _sample_scale(img, si):
    """원본 autoregressive_infer_cfg 의 sampling 부분 (vae_type != 0, use_bit_label=1, CFG on logits)."""
    from infinity.models.infinity import sample_with_top_k_top_p_also_inplace_modifying_logits_
    g, inf, vae = _G, _G["inf"], _G["vae"]
    B, cfg, pn = 1, g["cfg"][si], g["sched"][si]
    lc, lu = img.logits[0].pop(si), img.logits[1].pop(si)
    logits_BlV = cfg * lc + (1 - cfg) * lu
    tmp_bs, tmp_seq_len = logits_BlV.shape[:2]
    logits_BlV = logits_BlV.reshape(tmp_bs, -1, 2)
    idx_Bld = sample_with_top_k_top_p_also_inplace_modifying_logits_(logits_BlV, rng=img.rng, top_k=g["top_k"] or inf.top_k,
                                                                     top_p=g["top_p"] or inf.top_p, num_samples=1)[:, :, 0]
    idx_Bld = idx_Bld.reshape(tmp_bs, tmp_seq_len, -1)
    idx_Bld = idx_Bld.reshape(B, pn[1], pn[2], -1)
    if inf.apply_spatial_patchify:
        idx_Bld = idx_Bld.permute(0, 3, 1, 2)
        idx_Bld = torch.nn.functional.pixel_shuffle(idx_Bld, 2)
        idx_Bld = idx_Bld.permute(0, 2, 3, 1)
    idx_Bld = idx_Bld.unsqueeze(1)
    codes = vae.quantizer.lfq.indices_to_codes(idx_Bld, label_type='bit_label')
    last = len(g["sched"]) - 1
    if si != last:
        img.summed_codes += F.interpolate(codes, size=g["vae_sched"][-1], mode=vae.quantizer.z_interplote_up)
        ls = F.interpolate(img.summed_codes, size=g["vae_sched"][si + 1], mode=vae.quantizer.z_interplote_up)
        ls = ls.squeeze(-3)
        if inf.apply_spatial_patchify:
            ls = torch.nn.functional.pixel_unshuffle(ls, 2)
        ls = ls.reshape(*ls.shape[:2], -1)
        img.feats[si + 1] = torch.permute(ls, [0, 2, 1])
        return None
    img.summed_codes += codes
    im = vae.decode(img.summed_codes.squeeze(-3))
    im = (im + 1) / 2
    im = im.permute(0, 2, 3, 1).mul_(255).to(torch.uint8).flip(dims=(3,))
    return im[0]


class InfinityKVForCausalLM(nn.Module):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__()
        from vllm.model_executor.layers.attention.attention import Attention
        config = vllm_config.model_config.hf_config
        self.config = config
        self.vocab_size = int(config.vocab_size)
        self.hidden = int(config.hidden_size)
        self.anchor = nn.Parameter(torch.zeros(1), requires_grad=False)
        H, hd = int(config.num_attention_heads), int(config.hidden_size) // int(config.num_attention_heads)
        self.H, self.hd = H, hd
        # 원본 SelfAttention 은 cos_attn: q 에 scale_mul 을 이미 곱하고 softmax scale 은 1
        self.attn = nn.ModuleList([Attention(num_heads=H, head_size=hd, scale=1.0, num_kv_heads=H,
                                             cache_config=vllm_config.cache_config, prefix=f"{prefix}layers.{i}.attn")
                                   for i in range(int(config.num_hidden_layers))])
        self.layer_names = [f"{prefix}layers.{i}.attn" for i in range(int(config.num_hidden_layers))]
        _load_original()      # 여기서 읽어야 vLLM 이 원본 가중치가 쓴 메모리를 빼고 KV 크기를 정한다
        assert len(_G["inf"].unregistered_blocks) == len(self.attn)
        assert _G["inf"].unregistered_blocks[0].fused_norm_func is not None, "fused_norm 경로만 지원 (원본 load_infinity 기본값)"
        cum = _G["cum"]
        # scale 13 개의 bidirectional 구간 [시작, 끝] (끝 포함, triton_attention_helpers.py 의 규칙)
        self.ranges = torch.tensor([[cum[s], cum[s + 1] - 1] for s in range(len(cum) - 1)], dtype=torch.int32)
        self.scale_of = np.searchsorted(np.array(cum), np.arange(cum[-1]), side="right") - 1        # 위치 -> scale

    def embed_input_ids(self, input_ids):
        return torch.zeros(input_ids.shape[0], self.hidden, dtype=torch.bfloat16, device=input_ids.device)

    def compute_logits(self, hidden_states):
        lg = torch.full((hidden_states.shape[0], self.vocab_size), -1e4, dtype=torch.float32, device=hidden_states.device)
        lg[:, DUMMY_ID] = 1e4
        return lg

    def load_weights(self, weights):
        for _ in weights:
            pass
        return {n for n, _ in self.named_parameters()}

    def _layers(self, x, gss, tok_req, kv_all, cu_q, cu_k, max_q, max_k, rope, T):
        """원본 CrossAttnBlock 40 개 (fused_norm 경로).  self-attention 의 K/V 는 vLLM Attention 이 저장·계산."""
        inf = _G["inf"]
        from infinity.models.basic import flash_attn_varlen_kvpacked_func
        H, hd = self.H, self.hd
        for li, m in enumerate(inf.unregistered_blocks):
            with torch.autocast("cuda", enabled=False):
                gamma1, gamma2, scale1, scale2, shift1, shift2 = (m.ada_gss + gss).unbind(2)
            tok = lambda t: t[:, 0][tok_req].unsqueeze(0)
            x_sa = m.fused_norm_func(C=m.C, eps=m.norm_eps, x=x, scale=tok(scale1), shift=tok(shift1))
            sa = m.sa
            qkv = F.linear(input=x_sa, weight=sa.mat_qkv.weight, bias=torch.cat((sa.q_bias, sa.zero_k_bias, sa.v_bias))).view(1, T, 3, H, hd)
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)
            scale_mul = sa.scale_mul_1H11.clamp_max(sa.max_scale_mul).exp()
            q = F.normalize(q, dim=-1, eps=1e-12).mul(scale_mul).contiguous()
            k = F.normalize(k, dim=-1, eps=1e-12).contiguous()
            v = v.contiguous()
            with torch.autocast("cuda", enabled=False):
                qk = torch.stack((q, k), dim=0)
                qk = qk.reshape(*qk.shape[:-1], -1, 2)
                qk = torch.stack([rope[0] * qk[..., 0] - rope[1] * qk[..., 1],
                                  rope[1] * qk[..., 0] + rope[0] * qk[..., 1]], dim=-1)
                qk = qk.reshape(*qk.shape[:-2], -1)
                q, k = qk.unbind(dim=0)
            q_t = q[0].transpose(0, 1).to(torch.bfloat16).reshape(T, H * hd).contiguous()
            k_t = k[0].transpose(0, 1).to(torch.bfloat16).reshape(T, H * hd).contiguous()
            v_t = v[0].transpose(0, 1).to(torch.bfloat16).reshape(T, H * hd).contiguous()
            o = self.attn[li](q_t, k_t, v_t)                                   # vLLM: K/V 저장 + 앞 K/V 와 함께 block-causal
            x = x + sa.proj(o.view(1, T, H * hd)).mul_(tok(gamma1))
            ca = m.ca
            xq = m.ca_norm(x)
            N = kv_all.shape[0]
            kvc = F.linear(kv_all, weight=ca.mat_kv.weight, bias=torch.cat((ca.zero_k_bias, ca.v_bias))).view(N, 2, ca.num_heads, ca.head_dim).contiguous()
            qc = ca.mat_q(xq).view(-1, ca.num_heads, ca.head_dim).contiguous()
            if qc.dtype == torch.float32:
                oc = flash_attn_varlen_kvpacked_func(q=qc.to(dtype=torch.bfloat16), kv=kvc.to(dtype=torch.bfloat16), cu_seqlens_q=cu_q,
                                                     cu_seqlens_k=cu_k, max_seqlen_q=max_q, max_seqlen_k=max_k, dropout_p=0,
                                                     softmax_scale=ca.scale).reshape(1, T, -1).float()
            else:
                oc = flash_attn_varlen_kvpacked_func(q=qc, kv=kvc, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, max_seqlen_q=max_q,
                                                     max_seqlen_k=max_k, dropout_p=0, softmax_scale=ca.scale).reshape(1, T, -1)
            x = x + ca.proj(oc).float().mul_(m.ca_gamma)
            x_ff = m.fused_norm_func(C=m.C, eps=m.norm_eps, x=x, scale=tok(scale2), shift=tok(shift2))
            x = x + m.ffn(x_ff).mul(tok(gamma2))
        return x

    @torch.no_grad()
    def forward(self, input_ids=None, positions=None, intermediate_tensors=None, inputs_embeds=None, **kwargs):
        old = torch.get_default_dtype()
        torch.set_default_dtype(torch.float32)      # 원본 스크립트와 같은 기본 dtype 에서 계산
        try:
            return self._forward(input_ids, positions)
        finally:
            torch.set_default_dtype(old)

    def _profile_forward(self, positions, T):
        """가짜 입력으로 실제와 같은 크기의 계산을 한다: T 개 token 의 40 층, logits, VAE 복원 1 장.
        vLLM 은 이 실행의 최대 메모리를 재서 KV cache 크기를 정한다 (값은 버린다)."""
        g, inf = _G, _G["inf"]
        dev = positions.device
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = torch.zeros(1, T, inf.C, dtype=torch.float32, device=dev)
            gss = torch.zeros(1, 1, 6, inf.C, dtype=torch.float32, device=dev)
            tok_req = torch.zeros(T, dtype=torch.long, device=dev)
            L = 512                                                     # T5 최대 길이 (encode_one 의 max_length)
            kv_all = torch.zeros(L, inf.C, dtype=torch.bfloat16, device=dev)
            cu_q = torch.tensor([0, T], dtype=torch.int32, device=dev)
            cu_k = torch.tensor([0, L], dtype=torch.int32, device=dev)
            key = str(tuple(g["sched"]))
            grid = inf.rope2d_freqs_grid[key] = inf.rope2d_freqs_grid[key].to(dev)
            pidx = torch.arange(T, device=dev) % grid.shape[4]
            rope = grid[:, :, :, :, pidx]
            x = self._layers(x, gss, tok_req, kv_all, cu_q, cu_k, T, L, rope, T)
            n = min(T, g["cum"][-1] - g["cum"][-2])
            inf.get_logits(x[:, T - n:], torch.zeros(1, inf.C, dtype=torch.float32, device=dev))
            del x
            # VAE 복원 1 장: _sample_scale 의 마지막 scale 과 같은 모양으로
            vae, pn = g["vae"], g["sched"][-1]
            idx = torch.zeros(1, pn[1], pn[2], inf.codebook_dim, dtype=torch.long, device=dev)
            if inf.apply_spatial_patchify:
                idx = torch.nn.functional.pixel_shuffle(idx.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)
            codes = vae.quantizer.lfq.indices_to_codes(idx.unsqueeze(1), label_type='bit_label')
            vae.decode(codes.squeeze(-3))

    def _forward(self, input_ids, positions):
        dev = positions.device
        T_all = int(positions.shape[0])
        out = torch.zeros(T_all, self.hidden, dtype=torch.bfloat16, device=dev)
        if T_all == 0 or input_ids is None:
            return out
        from vllm.forward_context import get_forward_context
        md_all = get_forward_context().attn_metadata
        if isinstance(md_all, list):
            md_all = md_all[0]
        ids = input_ids.tolist()
        if (not md_all) or min(ids) < BASE_ID:
            self._profile_forward(positions, T_all)              # vLLM 이 시작할 때 하는 측정용 실행: 실제 크기의 계산
            return out
        md0 = md_all[self.layer_names[0]]
        T = int(md0.num_actual_tokens)
        qsl = md0.query_start_loc.tolist()
        pos = positions[:T].tolist()
        g, inf = _G, _G["inf"]
        cum = g["cum"]
        nreq = len(qsl) - 1

        if "be_ok" not in _G:
            print(f"[infvllmkv] attention metadata={type(md0).__name__}, causal={getattr(md0, 'causal', None)}", flush=True)
            if not hasattr(md0, "mm_prefix_range_tensor"):
                raise RuntimeError("이 attention backend 는 mm_prefix_range_tensor 가 없다 (attention_backend=TRITON_ATTN 필요)")
            _G["be_ok"] = type(md0).__name__
        # 같은 scale 안 token 끼리 서로 다 보게 (요청마다 13 개 구간, 위치는 그 요청 sequence 안의 절대 위치)
        R = self.ranges.to(dev).unsqueeze(0).expand(nreq, -1, -1).contiguous()
        for m in md_all.values():
            m.mm_prefix_range_tensor = R

        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = torch.zeros(1, T, inf.C, dtype=torch.float32, device=dev)
            reqs, gss, kvs, tok_req = [], [], [], []
            for i in range(nreq):
                a, b = qsl[i], qsl[i + 1]
                tid = ids[a]
                uid, r = (tid - BASE_ID) // 2, (tid - BASE_ID) % 2
                p0, p1 = pos[a], pos[b - 1] + 1
                si = int(self.scale_of[p1 - 1])
                if p1 != cum[si + 1]:
                    raise RuntimeError(f"요청이 scale 경계에서 끝나지 않음 (p1={p1}, scale {si}).  chunked prefill 이 켜져 있으면 안 된다")
                if uid not in _IMGS:
                    if si != 0 and p0 != 0:
                        raise RuntimeError(f"uid {uid} 의 상태가 없음 (scale {si})")
                    kind, pidx = INFO[uid]
                    tlist = g["acc_text"] if kind in ("acc", "chk") else g["tp_text"]
                    _IMGS[uid] = _Img(tlist[pidx % len(tlist)], kind, pidx)
                img = _IMGS[uid]
                # 이번에 계산할 위치 p0~p1: 앞 scale 의 끝 일부(prefix cache 가 16 token 단위라) + 이번 scale
                for s in range(int(self.scale_of[p0]), si + 1):
                    lo, hi = max(p0, cum[s]), min(p1, cum[s + 1])
                    x[:, a + lo - p0:a + hi - p0] = img.x_slice(r, s, lo - cum[s], hi - cum[s]).float()
                reqs.append((i, uid, r, si, a, b, p0))
                gss.append(img.gss[r])
                kvs.append(img.ca_kv[r])
                tok_req.append(torch.full((b - a,), i, dtype=torch.long))
            gss = torch.stack(gss, 0)
            tok_req = torch.cat(tok_req).to(dev)
            kv_all = torch.cat(kvs, 0)
            cu_k = torch.tensor([0] + np.cumsum([k.shape[0] for k in kvs]).tolist(), dtype=torch.int32, device=dev)
            cu_q = torch.tensor(qsl, dtype=torch.int32, device=dev)
            max_k, max_q = max(k.shape[0] for k in kvs), max(qsl[i + 1] - qsl[i] for i in range(nreq))

            # RoPE: 원본 apply_rotary_emb 와 같은 식.  token 마다 sequence 안의 절대 위치로 grid 를 고른다
            key = str(tuple(g["sched"]))
            grid = inf.rope2d_freqs_grid[key] = inf.rope2d_freqs_grid[key].to(dev)
            rope = grid[:, :, :, :, positions[:T].long()]                         # [2,1,1,1,T,half]

            x = self._layers(x, gss, tok_req, kv_all, cu_q, cu_k, max_q, max_k, rope, T)

            # logits: 이번 scale 의 token 만 (앞 scale 에서 다시 계산한 token 은 KV 만 다시 쓰고 버린다)
            done = set()
            for (i, uid, r, si, a, b, p0) in reqs:
                img = _IMGS[uid]
                s0 = a + cum[si] - p0
                img.logits[r][si] = inf.get_logits(x[:, s0:b], img.cond_BD[r:r + 1]).mul(1 / g["tau"][si])
                if si in img.logits[0] and si in img.logits[1] and (uid, si) not in done:
                    done.add((uid, si))
                    im = _sample_scale(img, si)
                    if im is not None:
                        if img.kind in ("acc", "chk"):
                            import cv2
                            d = os.path.join(g["out"], img.kind)
                            os.makedirs(d, exist_ok=True)
                            cv2.imwrite(os.path.join(d, f"{img.pidx:04d}.png"), im.cpu().numpy())
                        _IMGS.pop(uid, None)
        return out
