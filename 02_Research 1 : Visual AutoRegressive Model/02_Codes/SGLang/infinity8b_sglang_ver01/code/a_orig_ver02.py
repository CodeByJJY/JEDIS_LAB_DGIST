"""A: 원본 Infinity-8B 1장씩 (B=1).  servkv_ver02 와 같은 가상환경, 같은 인자(INF_ARGS).

ver02: 12/6 A (pfw.orig_sweep) 와 같은 방법.  프롬프트를 측정 전에 미리 T5 로 인코딩하고 (autocast 밖, pfw common.encode_one 과 같은 식),
       원본 autoregressive_infer_cfg 를 pfw common.orig_infer 와 같은 인자로 부른다.  Throughput = T5 제외, VAE 포함.

--mode tp : N 장을 차례로 만드는 시간 -> img/s.  --mode acc / chk : 이미지를 저장 (seed 0).
"""
import argparse
import json
import os
import shlex
import time

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--mode", required=True, choices=["chk", "tp", "acc"])
ap.add_argument("--ns", default="1")
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--n_acc", type=int, default=0)
a = ap.parse_args()

import cv2  # noqa: E402
import torch  # noqa: E402
def _run_infinity():
    """원본 tools/run_infinity.py 를 파일 경로로 읽는다 (다른 'tools' 패키지와 섞이지 않게).  작업 폴더 = 원본 Infinity 폴더."""
    import importlib.util, sys as _s
    if "run_infinity" in _s.modules:
        return _s.modules["run_infinity"]
    spec = importlib.util.spec_from_file_location("run_infinity", os.path.join(os.getcwd(), "tools", "run_infinity.py"))
    mod = importlib.util.module_from_spec(spec); _s.modules["run_infinity"] = mod; spec.loader.exec_module(mod)
    return mod

_ri = _run_infinity()
add_common_arguments, load_tokenizer, load_visual_tokenizer, load_transformer = (
    _ri.add_common_arguments, _ri.load_tokenizer, _ri.load_visual_tokenizer, _ri.load_transformer)
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w  # noqa: E402

p = argparse.ArgumentParser()
add_common_arguments(p)
args = p.parse_args(shlex.split(os.environ["INF_ARGS"]))
args.cfg = list(map(float, args.cfg.split(',')))
if len(args.cfg) == 1:
    args.cfg = args.cfg[0]
seed = int(os.environ.get("INF_SEED", args.seed))

text_tokenizer, text_encoder = load_tokenizer(t5_path=args.text_encoder_ckpt)
vae = load_visual_tokenizer(args)
infinity = load_transformer(vae, args)
scale_schedule = dynamic_resolution_h_w[args.h_div_w_template][args.pn]['scales']
scale_schedule = [(1, h, w) for (_, h, w) in scale_schedule]

tp_prompts = [l.strip() for l in open(os.environ["INF_TP_PROMPTS"]) if l.strip()]
d = json.load(open(os.environ["INF_PROMPTS"]))
d = list(d.values()) if isinstance(d, dict) else d
acc_prompts = [x if isinstance(x, str) else next(x[k] for k in ("prompt", "text", "caption") if k in x) for x in d]


import torch.nn.functional as F  # noqa: E402


@torch.no_grad()
def encode_one(prompt):
    """12/6 pfw common.encode_one 과 같은 식 (원본 encode_prompt, B=1, print 없음).  autocast 밖."""
    t = text_tokenizer(text=[prompt], max_length=512, padding="max_length", truncation=True, return_tensors="pt")
    ids, mask = t.input_ids.cuda(non_blocking=True), t.attention_mask.cuda(non_blocking=True)
    feats = text_encoder(input_ids=ids, attention_mask=mask)["last_hidden_state"].float()
    lens = mask.sum(dim=-1).tolist()
    cu = F.pad(mask.sum(dim=-1).to(dtype=torch.int32).cumsum_(0), (1, 0))
    kv = torch.cat([f[:l] for l, f in zip(lens, feats.unbind(0))], 0)
    return kv, lens, cu, max(lens)


tp_text = [encode_one(s) for s in tp_prompts]
acc_text = [encode_one(s) for s in acc_prompts]
CFG = args.cfg if isinstance(args.cfg, float) else args.cfg[0]


@torch.no_grad()
def gen(cond):
    """12/6 pfw common.orig_infer 와 같은 호출 (원본 autoregressive_infer_cfg, 원본 gen_one_img 와 같은 인자)."""
    with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16, cache_enabled=True):
        _, _, img = infinity.autoregressive_infer_cfg(
            vae=vae, scale_schedule=scale_schedule, label_B_or_BLT=cond, g_seed=seed, B=1, negative_label_B_or_BLT=None,
            force_gt_Bhw=None, cfg_sc=3, cfg_list=[CFG] * len(scale_schedule), tau_list=[args.tau] * len(scale_schedule),
            top_k=900, top_p=0.97, returns_vemb=1, ratio_Bl1=None, gumbel=0, norm_cfg=False,
            cfg_exp_k=0.0, cfg_insertion_layer=[args.cfg_insertion_layer], vae_type=args.vae_type,
            softmax_merge_topk=-1, ret_img=True, trunk_scale=1000, gt_leak=0, gt_ls_Bl=None, inference_mode=True,
            sampling_per_bits=args.sampling_per_bits)
    return img[0]


os.makedirs(a.out, exist_ok=True)
t0 = time.perf_counter(); gen(tp_text[0]); torch.cuda.synchronize()
print(f"warm-up 1 image: {time.perf_counter() - t0:.2f} s", flush=True)
res = []
if a.mode in ("chk", "acc"):
    n = 1 if a.mode == "chk" else (a.n_acc or len(acc_prompts))
    os.makedirs(os.path.join(a.out, a.mode), exist_ok=True)
    t0 = time.perf_counter()
    for i in range(n):
        img = gen(acc_text[i])
        cv2.imwrite(os.path.join(a.out, a.mode, f"{i:04d}.png"), img.cpu().numpy())
    res.append(dict(mode=a.mode, N=n, seconds=time.perf_counter() - t0))
else:
    for n in [int(x) for x in a.ns.split(",") if x]:
        for rep in range(a.reps):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            for i in range(n):
                gen(tp_text[i % len(tp_text)])
            torch.cuda.synchronize(); s = time.perf_counter() - t0
            res.append(dict(mode="tp", N=n, rep=rep, seconds=s, img_per_s=n / s))
            print(f"[A] N={n} rep={rep}: {n / s:.4f} img/s ({s:.2f} s)", flush=True)
            json.dump(res, open(os.path.join(a.out, "tp.json"), "w"), indent=1)
json.dump(res, open(os.path.join(a.out, f"{a.mode}.json"), "w"), indent=1)
print(f"peak memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
