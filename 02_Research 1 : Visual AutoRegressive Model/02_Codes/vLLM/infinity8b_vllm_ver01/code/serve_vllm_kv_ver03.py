"""vLLM 0.34.0 엔진을 이 프로세스 안에서 띄우고 원본 Infinity-8B 요청을 넣는다 (vllmkv_ver03).

ver03: KV cache 크기는 vLLM 이 정한다 (vLLM 기본 메모리 비율에서, 시작할 때 잰 중간 계산 메모리를 뺀 나머지).

이미지 1장 = 줄 2개(cond r=0, uncond r=1).  scale si 의 두 줄이 다 끝나면 다음 scale 의 두 줄을 넣는다.
요청 사이의 묶음(continuous batching), KV block, prefix cache 는 vLLM 이 정한다 (LLMEngine.step 을 계속 부르기만 한다).
동시 요청 수 상한은 vLLM 기본값 그대로 둔다.
"""
import argparse
import itertools
import json
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, help="config.json 이 있는 폴더")
ap.add_argument("--out", required=True)
ap.add_argument("--mode", required=True, choices=["chk", "tp", "acc"])
ap.add_argument("--ns", default="1")
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--n_acc", type=int, default=0)
a = ap.parse_args()

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"           # 엔진(모델 포함)을 이 프로세스 안에서 돌린다 (12/6 과 같음)
os.environ["INF_OUT"] = a.out
os.makedirs(a.out, exist_ok=True)

from vllm import LLM, SamplingParams, ModelRegistry  # noqa: E402
from infvllmkv import infinity_vllmkv_ver03 as M  # noqa: E402

ModelRegistry.register_model("InfinityKVForCausalLM", M.InfinityKVForCausalLM)
CUM = json.load(open(os.path.join(a.model, "config.json")))["infinity_cum_tokens"]
SP = SamplingParams(max_tokens=1, temperature=0.0, detokenize=False)
uid_counter = itertools.count()


def run_batch(eng, kind, pidxs):
    """이미지 len(pidxs) 장을 한꺼번에 시작하고, vLLM 의 step 을 끝날 때까지 돌린다."""
    stat = {"requests": 0, "cached_tokens": 0}
    nreq_scale = {}
    t0 = time.perf_counter()

    def add(uid, si):
        for r in range(2):
            tid = M.BASE_ID + 2 * uid + r
            eng.add_request(f"{uid}|{r}|{si}", {"prompt_token_ids": [tid] * CUM[si + 1]}, SP)
            stat["requests"] += 1

    for p in pidxs:
        uid = next(uid_counter)
        M.INFO[uid] = (kind, p)
        add(uid, 0)
    left = len(pidxs)
    while left:
        for o in eng.step():
            if not o.finished:
                continue
            uid, r, si = map(int, o.request_id.split("|"))
            stat["cached_tokens"] += int(getattr(o, "num_cached_tokens", 0) or 0)
            k = (uid, si)
            nreq_scale[k] = nreq_scale.get(k, 0) + 1
            if nreq_scale[k] == 2:
                del nreq_scale[k]
                if si + 1 < len(CUM) - 1:
                    add(uid, si + 1)
                else:
                    left -= 1
                    M.INFO.pop(uid, None)
    stat["seconds"] = time.perf_counter() - t0
    return stat


def main():
    kw = dict(model=a.model, load_format="dummy", skip_tokenizer_init=True, enforce_eager=True, seed=0,
              generation_config="vllm", attention_backend="TRITON_ATTN", enable_prefix_caching=True,
              enable_chunked_prefill=False, max_model_len=CUM[-1] + 8, max_num_batched_tokens=16384)
    print("vLLM 엔진 옵션:", kw, flush=True)
    llm = LLM(**kw)
    eng = llm.llm_engine
    res = []
    try:
        w = run_batch(eng, "warm", [0])
        print(f"warm-up 1 image: {w['seconds']:.2f} s", flush=True)
        if a.mode == "chk":
            s = run_batch(eng, "chk", [0]); s.update(mode="chk", N=1); res.append(s)
        elif a.mode == "tp":
            for n in [int(x) for x in a.ns.split(",") if x]:
                for rep in range(a.reps):
                    llm.reset_prefix_cache()
                    s = run_batch(eng, "tp", list(range(n)))
                    s.update(mode="tp", N=n, rep=rep, img_per_s=n / s["seconds"])
                    print(f"[vLLM-KV] N={n} rep={rep}: {s['img_per_s']:.4f} img/s ({s['seconds']:.2f} s), "
                          f"requests={s['requests']}, cached_tokens={s['cached_tokens']}", flush=True)
                    res.append(s)
                    json.dump(res, open(os.path.join(a.out, "tp.json"), "w"), indent=1)
        else:
            n = a.n_acc or 100
            llm.reset_prefix_cache()
            s = run_batch(eng, "acc", list(range(n))); s.update(mode="acc", N=n)
            print(f"[vLLM-KV] accuracy images {n}: {s['seconds']:.2f} s", flush=True)
            res.append(s)
    finally:
        json.dump(res, open(os.path.join(a.out, f"{a.mode}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
