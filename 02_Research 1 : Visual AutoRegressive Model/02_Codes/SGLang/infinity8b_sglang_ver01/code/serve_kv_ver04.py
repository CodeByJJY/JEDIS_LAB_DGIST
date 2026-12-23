"""SGLang 1.0.0 엔진을 띄우고 원본 Infinity-8B 요청을 넣는다 (servkv_ver04).

이미지 1장 = 줄 2개(cond r=0, uncond r=1).  scale si 마다 두 줄의 요청을 같이 보내고, 둘 다 끝나면 다음 scale 을 보낸다.
요청 사이의 묶음(continuous batching), KV 메모리, radix cache 는 SGLang 이 정한다.  동시 요청 수 상한은 두지 않는다.
ver04: 앞 scale 의 K/V 가 radix cache 에서 밀려나면 SGLang 이 이번 요청 안에서 그 앞부분을 다시 계산한다 (모델 파일이 처리).
       client 는 다시 보내지 않는다.
60 초마다 진행 상황(끝난 이미지 수, 요청 수, 다시 계산한 앞 scale token 수)을 찍는다.
"""
import argparse
import asyncio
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
ap.add_argument("--n_acc", type=int, default=0, help="0 = 전부")
ap.add_argument("--mem_fraction_static", type=float, default=None, help="비우면 SGLang 기본값")
a = ap.parse_args()

here = os.path.dirname(os.path.abspath(__file__))
os.environ["PYTHONPATH"] = here + os.pathsep + os.environ.get("PYTHONPATH", "")
os.environ["SGLANG_EXTERNAL_MODEL_PACKAGE"] = "infsglkv"
os.environ["INF_OUT"] = a.out
os.makedirs(a.out, exist_ok=True)

import sglang as sgl  # noqa: E402

DUMMY_ID, BASE_ID, FILL_ID = 3, 16, 2                       # 줄 첫 token = BASE_ID + 2*uid + r (이미지·줄마다 다름), 나머지 token = FILL_ID
CUM = None
SP = {"max_new_tokens": 1, "temperature": 0.0}
uid_counter = itertools.count()


def cum_tokens():
    cfg = json.load(open(os.path.join(a.model, "config.json")))
    return cfg["infinity_cum_tokens"]


async def one_image(eng, kind, pidx, stat):
    uid = next(uid_counter)
    assert BASE_ID + 2 * uid + 1 < 65536
    seqs = [[BASE_ID + 2 * uid + r] + [FILL_ID] * (CUM[-1] - 1) for r in range(2)]   # 첫 token 으로 이미지·줄을 구분 (radix cache 가 섞지 않게)

    async def req(r, si):
        o = await eng.async_generate(input_ids=seqs[r][:CUM[si + 1]], sampling_params=SP, rid=f"ikv|{uid}|{kind}|{pidx}|{r}|{si}")
        stat["requests"] += 1
        c = int(o["meta_info"].get("cached_tokens", 0))
        stat["cached_tokens"] += c
        if c < CUM[si]:
            stat["recomputed_tokens"] += CUM[si] - c          # 앞 scale 중 캐시에서 밀려나 SGLang 이 다시 계산한 token 수

    for si in range(len(CUM) - 1):                            # scale 마다 cond, uncond 두 줄을 같이 보내고, 둘 다 끝나면 다음 scale
        await asyncio.gather(req(0, si), req(1, si))
    stat["done"] += 1


async def run_batch(eng, kind, pidxs):
    stat = {"requests": 0, "recomputed_tokens": 0, "cached_tokens": 0, "done": 0}
    t0 = time.perf_counter()

    async def beat():                                         # 60 초마다 진행 상황
        while True:
            await asyncio.sleep(60)
            print(f"  [진행 {time.perf_counter() - t0:.0f} s] {kind} 이미지 {stat['done']}/{len(pidxs)} 끝, 요청 {stat['requests']}, "
                  f"다시 계산한 앞 scale token {stat['recomputed_tokens']}", flush=True)
    hb = asyncio.ensure_future(beat())
    try:
        await asyncio.gather(*[one_image(eng, kind, p, stat) for p in pidxs])
    finally:
        hb.cancel()
    stat["seconds"] = time.perf_counter() - t0
    return stat


def main():
    global CUM
    CUM = cum_tokens()
    kw = dict(model_path=a.model, load_format="dummy", skip_tokenizer_init=True, attention_backend="triton",
              disable_cuda_graph=True, chunked_prefill_size=-1, random_seed=0, log_level="warning",
              context_length=CUM[-1] + 8)
    if a.mem_fraction_static is not None:
        kw["mem_fraction_static"] = a.mem_fraction_static
    print("SGLang 엔진 옵션:", kw, flush=True)
    eng = sgl.Engine(**kw)
    loop = eng.loop
    res = []
    try:
        w = loop.run_until_complete(run_batch(eng, "warm", [0]))          # 연습 1장 (torch.compile, 첫 실행 비용).  측정에서 뺀다
        print(f"warm-up 1 image: {w['seconds']:.2f} s", flush=True)
        if a.mode == "chk":
            s = loop.run_until_complete(run_batch(eng, "chk", [0]))
            res.append(dict(mode="chk", N=1, **s))
        elif a.mode == "tp":
            for n in [int(x) for x in a.ns.split(",") if x]:
                for rep in range(a.reps):
                    eng.flush_cache()
                    s = loop.run_until_complete(run_batch(eng, "tp", list(range(n))))
                    s.update(mode="tp", N=n, rep=rep, img_per_s=n / s["seconds"])
                    print(f"[SGLang-KV] N={n} rep={rep}: {s['img_per_s']:.4f} img/s ({s['seconds']:.2f} s), "
                          f"requests={s['requests']}, 다시 계산한 앞 scale token={s['recomputed_tokens']}", flush=True)
                    res.append(s)
                    json.dump(res, open(os.path.join(a.out, "tp.json"), "w"), indent=1)
        else:
            n = a.n_acc or int(os.environ.get("INF_N_ACC", "100"))
            eng.flush_cache()
            s = loop.run_until_complete(run_batch(eng, "acc", list(range(n))))
            s.update(mode="acc", N=n)
            print(f"[SGLang-KV] accuracy images {n}: {s['seconds']:.2f} s, 다시 계산한 앞 scale token={s['recomputed_tokens']}", flush=True)
            res.append(s)
    finally:
        json.dump(res, open(os.path.join(a.out, f"{a.mode}.json"), "w"), indent=1)
        eng.shutdown()


if __name__ == "__main__":
    main()
