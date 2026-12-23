"""(ver02: 설치된 엔진 ver24 에 맞춰 엔진 인자를 고름)  N 마다 Accuracy 용 그림을 그린다 (B 비교군 하나, N 여러 개).  Infinity 루트에서:
    python acc_by_n_ver02.py $ARGS8B --norm_backend orig --slots 1 --small_slots -1 --small_last 8 [--lut ...] --policy cap:2048 \
        --ns 1,2,4,8,16,32,64,128 --out_dir <폴더>
N 의 뜻 = 엔진에 한꺼번에 넣는 요청 수 (처음부터 모두 대기).  Throughput 실험의 N 과 같은 조건이다.
  ImageReward 프롬프트 100개(프롬프트마다 1장, seed 0)를 차례로 N개씩 묶어 엔진에 넣는다.
  마지막 묶음이 N개보다 적으면, 모자란 만큼 채움 요청(prompts64.txt 의 프롬프트, 채점하지 않음)을 붙여 늘 N개가 함께 대기하게 한다.
  예: N=128 -> 채점할 요청 100개 + 채움 요청 28개를 한 번에 넣는다.  N=1 -> 요청을 하나씩 넣는다 (B 비교군은 원본 B=1 과 같은 계산).
만드는 것: <out_dir>/N<숫자>/<프롬프트 id>/0.jpg, <out_dir>/N<숫자>/metadata.jsonl (채점 스크립트가 읽는 형식, gen_bench 와 같음)
그림 저장 방식, seed, 텍스트 조건 계산은 pfw.gen_bench (어젯밤 Accuracy) 와 같다.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.getcwd())
import torch  # noqa: E402

from pfw.bench import sync  # noqa: E402
from pfw.common import build_parser, cleanup, encode_one, finalize_args, load_all, seq_tokens, small_kw  # noqa: E402
from pfw.engine import MixedScaleEngine  # noqa: E402
from pfw.gen_bench import IR_PROMPTS  # noqa: E402
from pfw.policy import make_policy  # noqa: E402
from pfw.prune_common import PROMPTS64, add_prune_args, configs_of, prune_requests  # noqa: E402


def main():
    p = add_prune_args(build_parser())
    p.add_argument("--policy", type=str, required=True)
    p.add_argument("--ns", type=str, default="1,2,4,8,16,32,64,128")
    p.set_defaults(cfgs="")
    args = finalize_args(p.parse_args())
    import cv2
    metas = json.load(open(IR_PROMPTS))
    fill_prompts = [l.strip() for l in open(PROMPTS64) if l.strip()]
    tok, enc, vae, model, sched = load_all(args)
    conds = [encode_one(tok, enc, m["prompt"]) for m in metas]
    fills = [encode_one(tok, enc, x) for x in fill_prompts]
    del enc, tok
    cleanup()
    cfg = configs_of(args)[0]                                                 # "full" = 가지치기 없음
    slots = args.slots
    # ver02: 서버에 설치된 엔진(ver24)에는 qkv_backend / vae_backend 가 없다 -> 설치된 엔진과 인자에 있는 것만 넘긴다
    import inspect
    known = inspect.signature(MixedScaleEngine.__init__).parameters
    extra = {k: getattr(args, k) for k in ("qkv_backend", "vae_backend") if k in known and hasattr(args, k)}
    eng = MixedScaleEngine(model, vae, slots=slots, max_seq_tokens=seq_tokens(sched), attn_backend=args.attn_backend,
                           norm_backend=args.norm_backend, **extra, **small_kw(args, sched, model, slots))
    print(f"[accn] GPU={torch.cuda.get_device_name(0)} policy={args.policy} norm={args.norm_backend} slots={slots} "
          f"small_slots={eng.n_small} N={args.ns}", flush=True)
    eng.run(prune_requests(conds[:2], sched, args, cfg), make_policy(args.policy, len(sched), slots), log_steps=False)   # 연습
    for N in [int(x) for x in args.ns.split(",") if x]:
        root = os.path.abspath(os.path.join(args.out_dir, f"N{N:03d}"))
        paths, t0, n_fill = {}, time.perf_counter(), 0
        for a in range(0, len(metas), N):
            idx = list(range(a, min(a + N, len(metas))))
            extra = N - len(idx)                                              # 마지막 묶음을 N개로 채운다
            reqs = prune_requests([conds[i] for i in idx] + [fills[j % len(fills)] for j in range(extra)], sched, args, cfg)
            for r in reqs:
                r.seed = args.seed                                            # 모든 요청 seed 0 (프롬프트마다 1장 = gen_bench 의 seed+0)
            n_fill += extra
            eng.run(reqs, make_policy(args.policy, len(sched), slots), log_steps=False)
            for r, i in zip(reqs, idx):
                d = os.path.join(root, str(metas[i]["id"]))
                os.makedirs(d, exist_ok=True)
                f = os.path.join(d, "0.jpg")
                cv2.imwrite(f, r.image[0].cpu().numpy(), [cv2.IMWRITE_JPEG_QUALITY, 95])
                paths[i] = [f]
            for r in reqs:
                r.image = None
        sync()
        json.dump([dict(id=m["id"], prompt=m["prompt"], gen_image_paths=paths[i]) for i, m in enumerate(metas)],
                  open(os.path.join(root, "metadata.jsonl"), "w"))
        print(f"N={N:<4} DONE {len(paths)} images (채움 요청 {n_fill}개)  {time.perf_counter() - t0:.0f}s  -> {root}", flush=True)
        cleanup(model)


if __name__ == "__main__":
    main()
