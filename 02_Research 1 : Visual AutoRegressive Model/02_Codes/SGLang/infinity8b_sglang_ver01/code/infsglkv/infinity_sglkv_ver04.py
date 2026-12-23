"""SGLang 1.0.0 위에서 원본 Infinity-8B 를 돌리는 모델 파일 (servkv_ver04).

ver04: 앞 scale 의 K/V 가 radix cache 에서 밀려나면, SGLang 이 그 앞부분을 이번 요청 안에서 다시 계산하게 둔다
       (vLLM 과 같은 방식).  한 요청 안에 여러 scale 이 들어오면 SGLang triton backend 의 custom mask
       (speculative decoding 이 쓰는 기능) 로 "같은 scale 안은 서로 다 보고, 앞 scale 은 보고, 뒤 scale 은 안 본다" 를 준다.
       ver03 은 scale 하나씩 따로 다시 계산해서, N=16 에서 이미지끼리 서로 되돌리며 2 시간 동안 0 장을 끝냈다.

ver03: 앞 scale 의 K/V 가 radix cache 에서 밀려났을 때 이미지를 버리고 처음부터 하지 않는다.
       밀려난 scale 부터 그 줄의 scale 을 하나씩 다시 계산해 K/V 를 다시 채운 뒤 이어 간다 (ver02 는 N=4 에서 이미지끼리
       서로의 K/V 를 밀어내며 처음부터 다시 하기를 끝없이 되풀이).  다시 계산은 scale 1개씩만 해서, 한 요청 안 token 끼리
       서로 다 보는 계산(non-causal)이 원본처럼 같은 scale 안에서만 일어나게 한다.

ver02: 프롬프트의 T5 인코딩을 모델을 읽을 때 미리 해 둔다 (12/6 A 와 같은 정의: Throughput 에 T5 시간 제외, VAE 포함).
       인코딩은 autocast 밖에서 한다 (12/6 pfw common.encode_one 과 같음.  autocast 안에서는 transformers 5.19 의 T5 가 fp16 overflow).

- SGLang 소스, 원본 Infinity 코드 파일은 고치지 않는다.  원본 모듈과 원본 가중치를 그대로 불러 쓴다.
- self-attention 의 K/V 는 SGLang 이 관리한다 (RadixAttention, KV pool, radix cache).  원본의 cached_k / cached_v 는 쓰지 않는다.
- SGLang 이 보는 요청 1개 = 이미지 1장의 한 줄(cond 또는 uncond) 의 scale 1개.
  scale si 요청의 입력 token 수 = 앞 scale 까지의 누적 token 수 + n_si.  앞부분은 radix cache 에서 찾고, 새 n_si 개만 계산한다.
- 같은 scale 안의 token 은 서로 다 본다 (AttentionType.DECODER_BIDIRECTIONAL, triton backend, 서버 옵션
  --disable-cuda-graph --chunked-prefill-size -1).  원본 SelfAttention 이 mask 없이 SDPA 를 부르는 것과 같은 계산.
- CFG 는 원본 실행 인자대로 logits 에서 섞는다 (--cfg_insertion_layer 0).  cond 와 uncond 의 logits 가 둘 다 나온 뒤 sampling.
- 요청은 scale si 의 끝(cum[si+1]) 까지의 token 이다.  SGLang 이 캐시에서 찾은 길이 pre 뒤의 [pre, cum[si+1]) 를 모두 계산한다.
  pre < cum[si] 이면 밀려난 앞 scale 들도 같이 계산하고 (K/V 를 다시 채움), logits 는 scale si 의 token 에서만 만든다.
"""
import os
import shlex
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.radix_attention import RadixAttention, AttentionType

DUMMY_ID = 3
_G = {}          # 원본 객체 (모델 파일의 nn.Module 에 등록하지 않는다: SGLang 의 dummy 초기화가 원본 가중치를 덮지 않게)
_IMGS = {}       # uid -> _Img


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
        self.feats = {}                                            # scale s 의 입력 (word_embed 전), [1, hw, d].  다시 계산할 때도 쓴다
        self.nsamp = 0                                             # sampling 을 마친 scale 수
        self.logits = [dict(), dict()]
        self.summed_codes = 0
        self.rng = torch.Generator(device="cuda")
        self.rng.manual_seed(_G["seed"])                           # 원본: g_seed=args.seed 로 이미지마다 다시 seed

    def x_in(self, r, si):
        """scale si 의 입력.  원본: S0 는 sos+pos_start (줄마다 다름), 그 뒤는 word_embed(norm0_ve(..)) 를 두 줄에 복사."""
        inf = _G["inf"]
        if si == 0:
            x = self.s0_x[r:r + 1].clone()
        else:
            x = inf.word_embed(inf.norm0_ve(self.feats[si]))
        x = inf.add_lvl_embeding(x, si, _G["sched"])              # 원본: 첫 block chunk 앞에서 한 번 (8B 인자 add_lvl_embeding_only_first_block=1)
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
        img.nsamp = si + 1
        return None
    img.summed_codes += codes
    img.nsamp = si + 1
    im = vae.decode(img.summed_codes.squeeze(-3))
    im = (im + 1) / 2
    im = im.permute(0, 2, 3, 1).mul_(255).to(torch.uint8).flip(dims=(3,))
    return im[0]


class InfinityKVForCausalLM(nn.Module):
    def __init__(self, config, quant_config=None, **kwargs):
        super().__init__()
        self.config = config
        self.vocab_size = int(config.vocab_size)
        self.anchor = nn.Parameter(torch.zeros(1), requires_grad=False)
        H, hd = int(config.num_attention_heads), int(config.hidden_size) // int(config.num_attention_heads)
        self.H, self.hd = H, hd
        # 원본 SelfAttention 은 cos_attn: q 에 scale_mul 을 이미 곱하고 softmax scale 은 1 (basic.py SelfAttention.__init__)
        self.attn = nn.ModuleList([RadixAttention(num_heads=H, head_dim=hd, scaling=1.0, num_kv_heads=H, layer_id=i,
                                                  attn_type=AttentionType.DECODER_BIDIRECTIONAL)
                                   for i in range(int(config.num_hidden_layers))])
        _load_original()      # 여기서 읽어야 SGLang 이 원본 가중치가 쓴 메모리를 빼고 KV pool 크기를 정한다
        assert len(_G["inf"].unregistered_blocks) == len(self.attn)
        assert _G["cum"][-1] <= int(config.max_position_embeddings)

    def get_input_embeddings(self):
        return None

    def _out(self, ids, dev):
        lg = torch.full((len(ids), self.vocab_size), -1e4, dtype=torch.float32, device=dev)
        lg[torch.arange(len(ids), device=dev), torch.tensor(ids, device=dev)] = 1e4
        return LogitsProcessorOutput(next_token_logits=lg)

    @torch.no_grad()
    def forward(self, input_ids=None, positions=None, forward_batch=None, input_embeds=None, get_embedding=False,
                pp_proxy_tensors=None, **kwargs):
        old = torch.get_default_dtype()
        torch.set_default_dtype(torch.float32)      # 원본 스크립트와 같은 기본 dtype 에서 계산 (SGLang 이 bf16 으로 바꿔 두었을 수 있음)
        try:
            return self._forward(input_ids, forward_batch)
        finally:
            torch.set_default_dtype(old)

    def _forward(self, input_ids, forward_batch):
        fb = forward_batch
        dev = input_ids.device
        bs = int(fb.batch_size)
        rids = getattr(fb, "rids", None)
        out_ids = [DUMMY_ID] * bs
        if (not rids) or (not fb.forward_mode.is_extend()) or any(not str(r).startswith("ikv|") for r in rids):
            return self._out(out_ids, dev)               # SGLang 이 시작할 때 보내는 연습 호출 등
        g, inf = _G, _G["inf"]
        cum = g["cum"]
        pre = list(fb.extend_prefix_lens_cpu)
        nseq = list(fb.extend_seq_lens_cpu)
        starts = np.cumsum([0] + nseq).tolist()

        # 1) 요청 확인: rid 의 scale si 까지의 token 중 캐시에 없는 [pre, cum[si+1]) 을 계산한다 (pre < cum[si] 이면 밀려난 앞 scale 도)
        reqs = []
        for i, rid in enumerate(rids):
            _, uid, kind, pidx, r, si = str(rid).split("|")
            uid, pidx, r, si = int(uid), int(pidx), int(r), int(si)
            if pre[i] + nseq[i] != cum[si + 1]:
                raise RuntimeError(f"요청 길이가 scale 과 맞지 않음: {rid} pre={pre[i]} n={nseq[i]}")
            if uid not in _IMGS:
                if not (si == 0 and pre[i] == 0):
                    raise RuntimeError(f"모르는 이미지의 요청: {rid}")
                tlist = g["acc_text"] if kind in ("acc", "chk") else g["tp_text"]
                _IMGS[uid] = _Img(tlist[pidx % len(tlist)], kind, pidx)
            img = _IMGS[uid]
            if si != img.nsamp:
                raise RuntimeError(f"요청 scale 이 이미지 상태와 맞지 않음: {rid} (sampling 한 scale 수 {img.nsamp})")
            if pre[i] > cum[si]:
                raise RuntimeError(f"처음 계산하는 scale 인데 캐시에 일부가 있음: {rid} pre={pre[i]}")
            reqs.append((i, uid, r, si, True))
        valid = reqs
        if not valid:
            return self._out(out_ids, dev)
        if "be_ok" not in _G:            # SGLang 이 같은 scale 안 token 끼리 서로 보게(non-causal) 계산하는지 한 번 확인
            import sglang.srt.layers.radix_attention as _ra
            be = _ra.get_attn_backend()
            flag = getattr(be, "allow_bidirectional_attention_in_extend", None)
            print(f"[infsglkv] attention backend={type(be).__name__}, allow_bidirectional_attention_in_extend={flag}", flush=True)
            if flag is False:
                raise RuntimeError("non-causal extend 가 꺼져 있음 (--attention-backend triton --disable-cuda-graph --chunked-prefill-size -1 필요)")
            _G["be_ok"] = type(be).__name__
        ph = valid[0]                                     # 버린 요청의 token 은 이 요청의 조건으로 채워 계산만 하고 결과는 쓰지 않는다
        rowof = {q[0]: q for q in valid}
        T = starts[-1]
        C = inf.C

        with torch.autocast("cuda", dtype=torch.bfloat16):
            # 2) 입력 x [1, T, C] 와 요청마다의 조건
            x = torch.zeros(1, T, C, dtype=torch.float32, device=dev)
            gss, cond, kvs, tok_req, segs = [], [], [], [], []   # segs: (x 안 시작, 위치 a, 위치 b, scale)
            for i in range(bs):
                q = rowof.get(i, ph)
                img = _IMGS[q[1]]
                if i in rowof:                                 # [pre, cum[si+1]) 를 scale 마다 잘라 붙인다 (밀려난 앞 scale 포함)
                    o = starts[i]
                    for s in range(int(np.searchsorted(cum, pre[i], side="right") - 1), q[3] + 1):
                        a, b = max(pre[i], cum[s]), cum[s + 1]
                        x[:, o:o + b - a] = img.x_in(q[2], s)[:, a - cum[s]:].float()
                        segs.append((o, a, b, s)); o += b - a
                else:
                    segs.append((starts[i], 0, nseq[i], -1))
                gss.append(img.gss[q[2]])
                cond.append(img.cond_BD[q[2]])
                kvs.append(img.ca_kv[q[2]])
                tok_req.append(torch.full((nseq[i],), i, dtype=torch.long))
            gss = torch.stack(gss, 0)                                         # [bs, 1, 6, C]
            tok_req = torch.cat(tok_req).to(dev)                              # token -> 요청 번호
            kv_all = torch.cat(kvs, 0)
            cu_k = torch.tensor([0] + np.cumsum([k.shape[0] for k in kvs]).tolist(), dtype=torch.int32, device=dev)
            cu_q = torch.tensor(starts, dtype=torch.int32, device=dev)
            max_k, max_q = max(k.shape[0] for k in kvs), max(nseq)

            # 3) RoPE: 원본 apply_rotary_emb 와 같은 식.  요청마다 그 scale 의 위치 구간을 grid 에서 잘라 token 순서대로 붙인다
            blocks = inf.unregistered_blocks
            fused = blocks[0].fused_norm_func is not None
            key = str(tuple(g["sched"]))
            grid = inf.rope2d_freqs_grid[key] = inf.rope2d_freqs_grid[key].to(dev)
            # 원본 apply_rotary_emb: scale s 의 token j 는 grid 의 cum[s]+j 자리 (fused 경로).  fused_norm_func 가 없는 경로는 start=0 이라 j 자리
            rope = torch.cat([grid[:, :, :, :, (a if (fused or s < 0) else a - cum[s]):(b if (fused or s < 0) else b - cum[s])]
                              for (_, a, b, s) in segs], dim=4)                       # [2,1,1,1,T,half]
            assert rope.shape[4] == T

            # 3-1) 한 요청 안에 scale 이 2 개 이상이면 (밀려난 앞부분을 다시 계산) SGLang custom mask 로 block-causal 을 준다.
            #      triton extend kernel: 요청마다 [extend 길이, pre + extend 길이] bool 행렬을 펴서 이어 붙이고, mask_indptr 로 시작 위치를 준다.
            #      앞부분(prefix, 캐시에 남은 K/V) 열은 kernel 이 mask 를 보지 않고 다 본다 (skip_prefix_custom_mask 기본값 True).
            multi = any(sum(1 for sg in segs if starts[i] <= sg[0] < starts[i + 1] and sg[3] >= 0) > 1 for i in range(bs))
            import sglang.srt.layers.radix_attention as _ra
            be = _ra.get_attn_backend()
            if multi:
                parts, lens = [], []
                for i in range(bs):
                    sc = torch.cat([torch.full((b - a,), s, dtype=torch.int32) for (o, a, b, s) in segs if starts[i] <= o < starts[i + 1]]).to(dev)
                    blk = sc[:, None] >= sc[None, :]                                        # 같은 scale 과 앞 scale 은 보고, 뒤 scale 은 안 본다
                    full = torch.cat([torch.ones(nseq[i], pre[i], dtype=torch.bool, device=dev), blk], dim=1)
                    parts.append(full.reshape(-1)); lens.append(full.numel())
                be.forward_metadata.custom_mask = torch.cat(parts)
                be.forward_metadata.mask_indptr = torch.tensor([0] + np.cumsum(lens).tolist(), dtype=torch.int64, device=dev)
                g["n_multi"] = g.get("n_multi", 0) + 1

            from infinity.models.basic import flash_attn_varlen_kvpacked_func
            H, hd = self.H, self.hd
            for li, m in enumerate(blocks):
                with torch.autocast("cuda", enabled=False):
                    gamma1, gamma2, scale1, scale2, shift1, shift2 = (m.ada_gss + gss).unbind(2)   # 각 [bs, 1, C]
                tok = lambda t: t[:, 0][tok_req].unsqueeze(0)                                     # [1, T, C]
                # --- self-attention (원본 CrossAttnBlock.forward 의 sa 자리) ---
                if fused:
                    x_sa = m.fused_norm_func(C=m.C, eps=m.norm_eps, x=x, scale=tok(scale1), shift=tok(shift1))
                else:
                    x_sa = m.ln_wo_grad(x.float()).mul(tok(scale1).add(1)).add_(tok(shift1))
                sa = m.sa
                qkv = F.linear(input=x_sa, weight=sa.mat_qkv.weight, bias=torch.cat((sa.q_bias, sa.zero_k_bias, sa.v_bias))).view(1, T, 3, H, hd)
                q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)                                  # [1, H, T, hd]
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
                k_t = k[0].transpose(0, 1).to(torch.bfloat16).contiguous()
                v_t = v[0].transpose(0, 1).to(torch.bfloat16).contiguous()
                o = self.attn[li](q_t, k_t, v_t, fb)                                                # SGLang: K/V 저장 + 앞 scale K/V 와 함께 non-causal
                x = x + sa.proj(o.view(1, T, H * hd)).mul_(tok(gamma1))
                # --- cross-attention (원본 CrossAttention.forward 와 같은 식, 요청마다 q 길이가 달라 cu_seqlens_q 만 직접 만든다) ---
                ca = m.ca
                xq = m.ca_norm(x)
                N = kv_all.shape[0]
                kvc = F.linear(kv_all, weight=ca.mat_kv.weight, bias=torch.cat((ca.zero_k_bias, ca.v_bias))).view(N, 2, ca.num_heads, ca.head_dim)
                qc = ca.mat_q(xq).view(-1, ca.num_heads, ca.head_dim).contiguous()
                kvc = kvc.contiguous()
                if qc.dtype == torch.float32:
                    oc = flash_attn_varlen_kvpacked_func(q=qc.to(dtype=torch.bfloat16), kv=kvc.to(dtype=torch.bfloat16), cu_seqlens_q=cu_q,
                                                         cu_seqlens_k=cu_k, max_seqlen_q=max_q, max_seqlen_k=max_k, dropout_p=0,
                                                         softmax_scale=ca.scale).reshape(1, T, -1).float()
                else:
                    oc = flash_attn_varlen_kvpacked_func(q=qc, kv=kvc, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, max_seqlen_q=max_q,
                                                         max_seqlen_k=max_k, dropout_p=0, softmax_scale=ca.scale).reshape(1, T, -1)
                x = x + ca.proj(oc).float().mul_(m.ca_gamma)
                # --- FFN ---
                if fused:
                    x_ff = m.fused_norm_func(C=m.C, eps=m.norm_eps, x=x, scale=tok(scale2), shift=tok(shift2))
                else:
                    x_ff = m.ln_wo_grad(x.float()).mul(tok(scale2).add(1)).add_(tok(shift2))
                x = x + m.ffn(x_ff).mul(tok(gamma2))

            # 4) logits (원본 get_logits, tau) -> cond 와 uncond 가 다 모이면 sampling
            done = set()
            for (i, uid, r, si, new) in valid:
                img = _IMGS[uid]
                n_si = cum[si + 1] - cum[si]
                img.logits[r][si] = inf.get_logits(x[:, starts[i + 1] - n_si:starts[i + 1]], img.cond_BD[r:r + 1]).mul(1 / g["tau"][si])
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
        return self._out(out_ids, dev)


EntryClass = InfinityKVForCausalLM
