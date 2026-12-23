"""Generate the images of a text-to-image benchmark with the packed engine (primary + backfill), with or without pruning.

Default benchmark = ImageReward (the 100 official benchmark prompts, --n_samples images each; the Infinity repo's
evaluation/image_reward uses the same prompts with 10 samples).  The output layout is the one the repo's scorer reads:
    <out_dir>/<config>/<prompt id>/<k>.jpg      and      <out_dir>/<config>/metadata.jsonl
so the ORIGINAL scoring script can be used unchanged:
    python evaluation/image_reward/cal_imagereward.py --meta_file <out_dir>/<config>/metadata.jsonl
SEED RULE (ver08): the k-th image of every prompt uses seed = --seed + k, in EVERY config including the original.
The original code takes ONE seed per call (one generator for the whole batch), so for the accuracy benchmark it
is run one image per call (--orig_b 1, enforced below).  Its throughput is measured separately by pfw.orig_sweep.

    cd <Infinity root> && python -m pfw.gen_bench $ARGS8B --norm_backend triton --cfgs local:11:0.5 --run full,local-S11-0.5
"""
import json
import os
import time

import torch

from .bench import sync
from .common import batch_conds, build_parser, cleanup, encode_one, finalize_args, load_all, orig_infer, seq_tokens, small_kw, merge_kw
from .engine import MixedScaleEngine
from .policy import make_policy
from .prune_common import add_prune_args, configs_of, prune_requests

IR_PROMPTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "imagereward_benchmark_prompts.json")


def main():
    p = add_prune_args(build_parser())
    p.add_argument("--bench_prompts", type=str, default=IR_PROMPTS, help='json list of {"id":..., "prompt":...}')
    p.add_argument("--n_samples", type=int, default=10)
    p.add_argument("--run", type=str, default="", help="config names to generate here (comma separated); empty = all")
    p.add_argument("--policy", type=str, default="cap:2048")
    p.add_argument("--orig_b", type=int, default=1, help="batch size of the original code (config 'orig'); must be 1 "
                                                         "so that every image gets its own seed")
    p.add_argument("--chunk", type=int, default=32, help="requests handed to the engine at once (images are saved after every chunk)")
    p.set_defaults(out_dir="pfw_out/ir")
    args = finalize_args(p.parse_args())
    import cv2
    want = [x for x in args.run.split(",") if x]
    do_orig = "orig" in want                                                  # "orig" = the ORIGINAL code, one image per call
    assert not do_orig or args.orig_b == 1, ("--orig_b must be 1 here: the original takes one seed per batch, so a "
                                             "batch > 1 cannot give each image the seed the other configs use")
    want = [x for x in want if x != "orig"]
    cfgs = [c for c in configs_of(args) if c[0] in want] if (want or do_orig) else configs_of(args)
    assert len(cfgs) == len(want) or not (want or do_orig), f"--run {want} does not match the configs {[c[0] for c in configs_of(args)]}"
    metas = json.load(open(args.bench_prompts))
    print(f"[gen] GPU={torch.cuda.get_device_name(0)} prompts={len(metas)} samples={args.n_samples} policy={args.policy} "
          f"configs={[c[0] for c in cfgs]}", flush=True)
    tok, enc, vae, model, sched = load_all(args)
    conds = [encode_one(tok, enc, m["prompt"]) for m in metas]
    del enc, tok
    cleanup()
    jobs = [(pi, k) for pi in range(len(metas)) for k in range(args.n_samples)]          # (prompt index, sample index)

    def seed_of(k):                                                           # ONE rule for every config: sample k -> seed + k
        return args.seed + k
    print(f"[gen] seed rule: image k of every prompt uses seed {args.seed}+k  (k = 0..{args.n_samples - 1}), "
          f"same for all configs (orig: batch {args.orig_b})", flush=True)

    def finish(name, root, paths, n_done, t_run, t0_all, extra):
        meta_out = [dict(id=m["id"], prompt=m["prompt"], gen_image_paths=paths[pi]) for pi, m in enumerate(metas)]
        json.dump(meta_out, open(os.path.join(root, "metadata.jsonl"), "w"))
        json.dump(dict(config=name, images=n_done, engine_img_s=n_done / t_run, wall_s=time.perf_counter() - t0_all, **extra),
                  open(os.path.join(root, "gen_stats.json"), "w"))
        print(f"{name:14s} DONE {n_done} images  {n_done / t_run:.4f} img/s  -> {root}/metadata.jsonl", flush=True)

    def save(root, pi, k, img_hw3):
        d = os.path.join(root, str(metas[pi]["id"]))
        os.makedirs(d, exist_ok=True)
        f = os.path.join(d, f"{k}.jpg")
        cv2.imwrite(f, img_hw3.cpu().numpy(), [cv2.IMWRITE_JPEG_QUALITY, 95])            # tensor is BGR, as the original saves it
        return f

    if do_orig:                                                               # BEFORE the engine pool is allocated (the original needs the memory)
        name, B = "orig", args.orig_b
        root = os.path.abspath(os.path.join(args.out_dir, name))
        orig_infer(model, vae, sched, batch_conds(conds[:B]), B, 0, args)     # warm-up
        paths = {pi: [] for pi in range(len(metas))}
        t_run, n_done, t0_all = 0.0, 0, time.perf_counter()
        for a in range(0, len(jobs), B):
            part = jobs[a:a + B]
            sync()
            t0 = time.perf_counter()
            img = orig_infer(model, vae, sched, batch_conds([conds[pi] for pi, _ in part]), len(part),
                             seed_of(part[0][1]), args)                       # B == 1: this image's own seed
            sync()
            t_run += time.perf_counter() - t0
            for j, (pi, k) in enumerate(part):
                paths[pi].append(save(root, pi, k, img[j]))
            n_done += len(part)
            if (a // B) % 10 == 0:
                print(f"[gen] {name:14s} {n_done}/{len(jobs)} images  {n_done / t_run:.3f} img/s", flush=True)
        finish(name, root, paths, n_done, t_run, t0_all, dict(system="original", batch=B, seed_rule="seed+k"))
        cleanup(model)
    if not cfgs:
        return
    Lmax = seq_tokens(sched)
    kv_req = MixedScaleEngine.kv_bytes_per_request(model, Lmax)
    slots = args.slots or max(1, int((torch.cuda.mem_get_info()[0] - args.reserve_gib * 2 ** 30) // kv_req))   # ver19: --slots is honoured here too
    print(f"[gen] slots={slots} (big) small_slots={args.small_slots} (-1 = automatic) policy={args.policy} norm={args.norm_backend}", flush=True)
    eng = MixedScaleEngine(model, vae, slots=slots, max_seq_tokens=Lmax, attn_backend=args.attn_backend,
                           norm_backend=args.norm_backend, qkv_backend=args.qkv_backend, vae_backend=args.vae_backend, **small_kw(args, sched, model, slots), **merge_kw(args, sched))
    for cfg in cfgs:
        name = cfg[0]
        root = os.path.abspath(os.path.join(args.out_dir, name))
        eng.run(prune_requests(conds[:2], sched, args, cfg), make_policy(args.policy, len(sched), slots), log_steps=False)   # warm-up
        paths = {pi: [] for pi in range(len(metas))}
        t_run, n_done, t0_all = 0.0, 0, time.perf_counter()
        for a in range(0, len(jobs), args.chunk):
            part = jobs[a:a + args.chunk]
            reqs = prune_requests([conds[pi] for pi, _ in part], sched, args, cfg)
            for r, (pi, k) in zip(reqs, part):
                r.seed = seed_of(k)                                                      # same rule as the original above
            sync()
            t0 = time.perf_counter()
            eng.run(reqs, make_policy(args.policy, len(sched), slots), log_steps=False)
            sync()
            t_run += time.perf_counter() - t0
            for r, (pi, k) in zip(reqs, part):
                paths[pi].append(save(root, pi, k, r.image[0]))
                r.image = None
            n_done += len(part)
            print(f"[gen] {name:14s} {n_done}/{len(jobs)} images  engine {n_done / t_run:.3f} img/s", flush=True)
        finish(name, root, paths, n_done, t_run, t0_all, dict(system="engine", policy=args.policy, slots=slots, chunk=args.chunk,
                                                           norm=args.norm_backend, lut=args.lut, small_slots=eng.n_small))
        cleanup(model)


if __name__ == "__main__":
    main()
