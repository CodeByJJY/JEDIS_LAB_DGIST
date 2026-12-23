"""Accuracy of token pruning: how much do the images change, and do they still match the prompt?

Every prompt is generated ONE REQUEST AT A TIME (so nothing but the pruning differs: same prompt, same seed, same
computation up to scale --late_from) for the unpruned reference and for every (fill, keep).  Reported per config:
    PSNR  vs the unpruned image of the same prompt/seed   (dB, higher = closer;  full-vs-full is inf)
    LPIPS vs the unpruned image                           (perceptual distance, lower = closer)      [needs `pip install lpips`]
    CLIP  score = 100 * cos(image, prompt)                (text-image agreement, compare with the "full" row)
    s/img  one request alone on the GPU
These are PROXY metrics (64 own prompts), not GenEval / FID.

    cd <Infinity root> && python -m pfw.prune_quality $ARGS8B --norm_backend triton --n_req 64
"""
import json
import os
import time

import torch
import torch.nn.functional as F

from .bench import sync
from .common import build_parser, cleanup, encode_one, finalize_args, load_all, psnr, read_prompts, seq_tokens
from .engine import MixedScaleEngine
from .policy import make_policy
from .prune_common import PROMPTS64, add_prune_args, configs_of, prune_requests


def to_rgb01(img_hw3_bgr_u8):
    return img_hw3_bgr_u8.flip(-1).permute(2, 0, 1).float().div(255)          # [3,H,W] RGB in [0,1]


class Lpips:
    def __init__(self, dev):
        import lpips
        self.net = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()

    @torch.no_grad()
    def __call__(self, a, b):                                                # uint8 BGR [H,W,3]
        x, y = [to_rgb01(t).unsqueeze(0).cuda() * 2 - 1 for t in (a, b)]
        return self.net(x, y).item()


class Clip:
    def __init__(self, dev, name="openai/clip-vit-large-patch14"):
        from transformers import CLIPModel, CLIPTokenizer
        self.m = CLIPModel.from_pretrained(name).to(dev).eval()
        self.tok = CLIPTokenizer.from_pretrained(name)
        self.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=dev).view(1, 3, 1, 1)
        self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=dev).view(1, 3, 1, 1)
        self.dev = dev
        self.image(torch.zeros(64, 64, 3, dtype=torch.uint8))               # self-test now, so a failure is caught at start-up

    @staticmethod
    def _t(o):                                                               # newer transformers may return an output object
        if torch.is_tensor(o):
            return o
        for k in ("text_embeds", "image_embeds", "pooler_output"):
            if getattr(o, k, None) is not None:
                return getattr(o, k)
        raise TypeError(type(o))

    @torch.no_grad()
    def text(self, prompts):
        t = self.tok(prompts, padding=True, truncation=True, max_length=77, return_tensors="pt").to(self.dev)
        return F.normalize(self._t(self.m.get_text_features(**t)).float(), dim=-1)

    @torch.no_grad()
    def image(self, img):                                                    # uint8 BGR [H,W,3]
        x = F.interpolate(to_rgb01(img).unsqueeze(0).to(self.dev), size=(224, 224), mode="bicubic", antialias=True)
        return F.normalize(self._t(self.m.get_image_features(pixel_values=(x.clamp(0, 1) - self.mean) / self.std)).float(), dim=-1)


def main():
    p = add_prune_args(build_parser())
    p.add_argument("--save_n", type=int, default=8, help="save the first images of every config (for slides)")
    p.set_defaults(out_dir="pfw_out/prune_quality", n_req=64, prompts=PROMPTS64)
    args = finalize_args(p.parse_args())
    os.makedirs(args.out_dir, exist_ok=True)
    cfgs = configs_of(args)
    print(f"[quality] GPU={torch.cuda.get_device_name(0)} prompts={args.n_req} "
          f"configs={[c[0] for c in cfgs]}", flush=True)

    tok, enc, vae, model, sched = load_all(args)
    prompts = read_prompts(args)
    conds = [encode_one(tok, enc, pr) for pr in prompts]
    del enc, tok
    cleanup()
    dev = torch.device("cuda")
    lp = cl = None
    try:
        lp = Lpips(dev)
    except Exception as e:                                                   # noqa: BLE001
        print(f"[quality] LPIPS unavailable ({type(e).__name__}: {e}) -> column skipped", flush=True)
    try:
        cl = Clip(dev)
        txt = cl.text(prompts)
    except Exception as e:                                                   # noqa: BLE001
        print(f"[quality] CLIP unavailable ({type(e).__name__}: {e}) -> column skipped", flush=True)
        cl = None
    eng = MixedScaleEngine(model, vae, slots=1, max_seq_tokens=seq_tokens(sched), attn_backend=args.attn_backend,
                           norm_backend=args.norm_backend)
    pol = lambda: make_policy("lockstep", len(sched), 1)                     # noqa: E731
    eng.run(prune_requests(conds[:1], sched, args, cfgs[0]), pol(), log_steps=False)      # warm-up
    rows, ref = [], None
    import cv2
    for cfg in cfgs:
        name, keep, fill, sel, lf = cfg
        imgs, secs = [], []
        reqs = prune_requests(conds, sched, args, cfg)
        eng.run(prune_requests(conds[:1], sched, args, cfg), pol(), log_steps=False)   # warm-up for the new shapes
        for r in reqs:
            sync()
            t0 = time.perf_counter()
            eng.run([r], pol(), log_steps=False)
            sync()
            secs.append(time.perf_counter() - t0)
            imgs.append(r.image[0].cpu())
            r.image = None
        if ref is None:
            ref = imgs
        ps = [psnr(a, b) for a, b in zip(ref, imgs)]
        finite = [x for x in ps if x != float("inf")]
        row = dict(config=name, keep=keep, fill=fill, sel=sel, late_from=lf, n=len(imgs), sec_img=sum(secs) / len(secs),
                   psnr=(sum(finite) / len(finite)) if finite else float("inf"), identical=len(ps) - len(finite))
        if lp is not None:
            row["lpips"] = sum(lp(a, b) for a, b in zip(ref, imgs)) / len(imgs)
        if cl is not None:
            row["clip"] = 100 * sum((cl.image(im) * txt[i:i + 1]).sum().item() for i, im in enumerate(imgs)) / len(imgs)
        rows.append(row)
        for i in range(min(args.save_n, len(imgs))):
            os.makedirs(os.path.join(args.out_dir, name), exist_ok=True)
            cv2.imwrite(os.path.join(args.out_dir, name, f"{i:03d}.png"), imgs[i].numpy())    # tensor is BGR, as the original saves it
        print(f"{name:10s} {row['sec_img']:.3f} s/img  PSNR {row['psnr']:.2f} dB  "
              + (f"LPIPS {row['lpips']:.4f}  " if 'lpips' in row else "") + (f"CLIP {row['clip']:.2f}  " if 'clip' in row else "")
              + f"identical to full: {row['identical']}/{len(imgs)}", flush=True)
        json.dump(dict(rows=rows, prompts=prompts), open(os.path.join(args.out_dir, "prune_quality.json"), "w"), indent=1)

    print("\n| config | selection | pruned from | kept | s/img (1 request) | PSNR vs full (dB) | LPIPS vs full | CLIP score |")
    print("|---|---|---|---:|---:|---:|---:|---:|")
    for r in rows:
        print(f"| {r['config']} | {r['sel'] if r['keep'] < 1 else '-'} | {('S%d' % r['late_from']) if r['keep'] < 1 else '-'} | {r['keep']} | {r['sec_img']:.3f} | "
              f"{'-' if r['keep'] >= 1 else format(r['psnr'], '.2f')} | "
              f"{'-' if ('lpips' not in r or r['keep'] >= 1) else format(r['lpips'], '.4f')} | "
              f"{format(r['clip'], '.2f') if 'clip' in r else '-'} |")
    print(f"\nimages of the first {args.save_n} prompts per config: {args.out_dir}/<config>/000.png ...")


if __name__ == "__main__":
    main()
