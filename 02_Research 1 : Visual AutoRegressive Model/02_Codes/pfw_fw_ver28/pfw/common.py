"""Shared helpers for bench.py / verify.py.  Run from the Infinity repo root (tools/ and infinity/ are imported)."""
import argparse
import gc
import os
import sys
from typing import List

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.getcwd())
from tools.run_infinity import (add_common_arguments, load_tokenizer, load_visual_tokenizer,  # noqa: E402
                                load_transformer)
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w  # noqa: E402

DEFAULT_PROMPTS = [
    "a dog sitting on a red sofa",
    "a futuristic city at night, neon lights, rain",
    "a bowl of ramen on a wooden table, top view",
    "an astronaut riding a horse on mars",
    "a watercolor painting of a lighthouse by the sea",
    "a close-up portrait of an old fisherman, dramatic lighting",
    "a cozy cabin in a snowy forest",
    "a robot reading a book in a library",
]


def build_parser():
    p = argparse.ArgumentParser()
    add_common_arguments(p)                       # the ORIGINAL repo's arguments (model_type, vae_path, ...)
    p.add_argument("--prompts", type=str, default="", help="txt file, one prompt per line")
    p.add_argument("--n_req", type=int, default=12, help="number of requests, all waiting at t=0")
    p.add_argument("--top_k", type=int, default=900)
    p.add_argument("--top_p", type=float, default=0.97)
    p.add_argument("--orig_batches", type=str, default="1,2,3,4,5,6,8", help="original batch sizes to try (stops at OOM)")
    p.add_argument("--policies", type=str, default="lockstep,stagger", help="engine policies (policy.make_policy)")
    p.add_argument("--reps", type=int, default=1, help="repeat each ORIGINAL batch size this many times; report the median")
    p.add_argument("--ereps", type=int, default=1, help="repeat each ENGINE policy this many times; report the median")
    p.add_argument("--slots", type=int, default=0, help="engine KV slots; 0 = as many as DRAM allows (capped by n_req)")
    p.add_argument("--reserve_gib", type=float, default=14.0, help="DRAM kept free for activations + VAE decode")
    p.add_argument("--attn_backend", type=str, default="auto", choices=["auto", "fa_kvcache", "sdpa"])
    p.add_argument("--norm_backend", type=str, default="torch", choices=["torch", "triton", "orig", "exact"],
                   help="AdaLN: orig = the original's own compiled function (bit-identical to the original), "
                        "torch = eager ops, triton = our fused kernel")
    p.add_argument("--small_slots", type=int, default=0, help="ver23: number of SMALL KV spaces (0 = off, -1 = as many as the memory allows, ver24).  New requests start in a small "
                                                                "space and move to one of the --slots big spaces when they outgrow it")
    p.add_argument("--auto_reserve_gib", type=float, default=6.0, help="ver24: with --small_slots -1, GPU memory kept free for the "
                                                                       "activations of a step and the VAE decode (measured 3.7 GiB for one request at the last scale) plus a margin")
    p.add_argument("--auto_small_max", type=int, default=16, help="ver24: upper limit of the automatic number of small KV spaces")
    p.add_argument("--small_last", type=int, default=8, help="ver23: last scale (0-based) whose K/V still fit in a small space")
    p.add_argument("--lut", type=str, default="", help="ver19: lut.json of this GPU and this norm (policy 'lut:MARGIN_MS' reads it)")
    p.add_argument("--qkv_backend", type=str, default="torch", choices=["torch", "fused", "fused2", "fused_eager"],
                   help="ver25: fused = the q / k preparation of the self-attention as one compiled function (fewer GPU kernels)")
    p.add_argument("--vae_backend", type=str, default="eager", choices=["eager", "compiled"],
                   help="ver27: compiled = VAE decode through torch.compile")
    p.add_argument("--group_attn", type=str, default="loop", choices=["loop", "merged"],
                   help="ver28: merged = attention / KV write of the small groups (keys <= --merge_kmax) in ONE call per KV pool")
    p.add_argument("--merge_kmax", type=int, default=0,
                   help="ver28: groups with cur + L <= this many tokens are merged (0 = tokens of scales 0..--small_last)")
    p.add_argument("--late_keep", type=float, default=1.0, help="timing experiment: fraction of the tokens computed at scales >= --late_from (1.0 = all, normal run)")
    p.add_argument("--late_from", type=int, default=9, help="first scale index (0-based) that --late_keep applies to")
    p.add_argument("--save_images", type=int, default=1)
    p.add_argument("--out_dir", type=str, default="pfw_out")
    return p


def finalize_args(args):
    cfg = list(map(float, str(args.cfg).split(",")))
    assert len(cfg) == 1, "per-scale cfg lists are not supported"
    args.cfg = cfg[0]
    assert args.cfg_insertion_layer == 0, "only CFG-on-logits (cfg_insertion_layer=0) is implemented"
    assert args.use_bit_label == 1
    if getattr(args, "lut", ""):                                              # ver19
        from .policy import set_lut
        lut = set_lut(args.lut)
        assert lut.get("norm") in (None, args.norm_backend), (f"--lut was measured with norm '{lut.get('norm')}' but this run "
                                                              f"uses --norm_backend {args.norm_backend}")
    return args


def load_all(args):
    text_tokenizer, text_encoder = load_tokenizer(t5_path=args.text_encoder_ckpt)
    vae = load_visual_tokenizer(args)
    model = load_transformer(vae, args)
    sched = dynamic_resolution_h_w[args.h_div_w_template][args.pn]["scales"]
    sched = [(1, h, w) for (_, h, w) in sched]
    return text_tokenizer, text_encoder, vae, model, sched


def read_prompts(args) -> List[str]:
    ps = [l.strip() for l in open(args.prompts) if l.strip()] if args.prompts else DEFAULT_PROMPTS
    return [ps[i % len(ps)] for i in range(args.n_req)]


@torch.no_grad()
def encode_one(tok, enc, prompt: str):
    """Identical to tools/run_infinity.encode_prompt (B=1) without the prints."""
    t = tok(text=[prompt], max_length=512, padding="max_length", truncation=True, return_tensors="pt")
    ids, mask = t.input_ids.cuda(non_blocking=True), t.attention_mask.cuda(non_blocking=True)
    feats = enc(input_ids=ids, attention_mask=mask)["last_hidden_state"].float()
    lens = mask.sum(dim=-1).tolist()
    cu = F.pad(mask.sum(dim=-1).to(dtype=torch.int32).cumsum_(0), (1, 0))
    kv = torch.cat([f[:l] for l, f in zip(lens, feats.unbind(0))], 0)
    return kv, lens, cu, max(lens)


def batch_conds(conds):
    """list of B=1 text tuples -> one B-sized tuple (what the original expects for B>1)."""
    kv = torch.cat([c[0] for c in conds], 0)
    lens = [l for c in conds for l in c[1]]
    cu = F.pad(torch.tensor(lens, dtype=torch.int32, device=kv.device).cumsum_(0), (1, 0))
    return kv, lens, cu, max(lens)


@torch.no_grad()
def orig_infer(model, vae, sched, cond, B, seed, args):
    """The ORIGINAL autoregressive_infer_cfg, called exactly like tools/run_infinity.gen_one_img does."""
    with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16, cache_enabled=True):
        _, _, img = model.autoregressive_infer_cfg(
            vae=vae, scale_schedule=sched, label_B_or_BLT=cond, g_seed=seed, B=B, negative_label_B_or_BLT=None,
            force_gt_Bhw=None, cfg_sc=3, cfg_list=[args.cfg] * len(sched), tau_list=[args.tau] * len(sched),
            top_k=args.top_k, top_p=args.top_p, returns_vemb=1, ratio_Bl1=None, gumbel=0, norm_cfg=False,
            cfg_exp_k=0.0, cfg_insertion_layer=[args.cfg_insertion_layer], vae_type=args.vae_type,
            softmax_merge_topk=-1, ret_img=True, trunk_scale=1000, gt_leak=0, gt_ls_Bl=None, inference_mode=True,
            sampling_per_bits=args.sampling_per_bits)
    return img


def is_oom(e: BaseException) -> bool:
    return isinstance(e, torch.OutOfMemoryError) or "out of memory" in str(e).lower()


def release_original_caches(model):
    """The original sets kv_caching(False) only at the END of autoregressive_infer_cfg; when it dies of OOM the
    cached K/V of all 40 blocks stay allocated (tens of GiB). Reset them explicitly."""
    for b in model.unregistered_blocks:
        (b.sa if hasattr(b, "sa") else b.attn).kv_caching(False)


def cleanup(model=None):
    if model is not None:
        release_original_caches(model)
    gc.collect()
    torch.cuda.empty_cache()


def gib(x):
    return x / 2 ** 30


def merge_kw(args, sched):
    """ver28: keyword arguments for MixedScaleEngine from --group_attn / --merge_kmax."""
    g = getattr(args, "group_attn", "loop")
    km = int(getattr(args, "merge_kmax", 0) or 0) or seq_tokens(sched[:getattr(args, "small_last", 8) + 1])
    return dict(group_attn=g, merge_kmax=km)


def small_kw(args, sched, model=None, slots=1):
    """ver23: keyword arguments for MixedScaleEngine from --small_slots / --small_last.
    ver24: --small_slots -1 = as many small KV spaces as the GPU memory allows.  Call this AFTER the model is loaded and
    BEFORE the engine is built:
        free memory now  -  big spaces (slots x full KV)  -  --auto_reserve_gib (step activations, VAE decode, safety)
        -------------------------------------------------------------------------------------------------------------
                                  KV of one request up to scale --small_last
    """
    n = int(getattr(args, "small_slots", 0) or 0)
    if n < 0:
        assert model is not None, "--small_slots -1 needs the loaded model"
        per_tok = 2 * model.C * 2 * 2 * len(model.unregistered_blocks)        # bytes of K and V of one token (2 CFG streams, bf16, all blocks)
        small, big = per_tok * seq_tokens(sched[:args.small_last + 1]), per_tok * seq_tokens(sched)
        free = torch.cuda.mem_get_info()[0]
        n = max(1, int((free - slots * big - args.auto_reserve_gib * 2 ** 30) // small))
        n = min(n, args.auto_small_max)
        print(f"[auto] free {free / 2 ** 30:.1f} GiB - big {slots} x {big / 2 ** 30:.2f} GiB - reserve {args.auto_reserve_gib:g} GiB"
              f" -> {n} small KV spaces of {small / 2 ** 30:.2f} GiB (up to scale {args.small_last})", flush=True)
    return dict(small_slots=n, small_tokens=seq_tokens(sched[:args.small_last + 1]) if n else 0)


def seq_tokens(sched):
    return int(sum(t * h * w for t, h, w in sched))


def psnr(a, b):
    mse = (a.float() - b.float()).pow(2).mean().item()
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def save_img(img_1hw3, path):
    import cv2
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    cv2.imwrite(path, img_1hw3[0].cpu().numpy())     # original saves the BGR-flipped tensor with cv2
