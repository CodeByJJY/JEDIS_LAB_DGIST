"""pfwx.launch (ver03): ver02 + --pipe (순위가 있는 3단 pipeline, pfwx/pipe.py) + --tiers (KV 공간을 크기별로 여러 종류, pfwx/tiers.py).
나머지(--prio, --lanes, --sdpa)는 ver02 와 같다.

    python -m pfwx.launch --pipe 1 --tiers "2:32,5:4,10:1" --early_last 8 --rows 5120 [--table "11:8:128,12:8:128"]  pfw.prune_bench  <인자 그대로>
        --tiers      추가 KV 공간.  "마지막 scale:개수".  엔진의 큰 공간(--slots) / 작은 공간(--small_slots, --small_last)은 그대로 쓴다
        --early_last early 차선이 맡는 마지막 scale (= --small_last).  그 뒤 ~ (--tiers 의 중간 공간에 들어가는 마지막 scale) 은 mid 차선, 나머지는 main 차선
        --rows       early 차선의 한 묶음이 가질 수 있는 줄 수 (표에 없는 경우)
        --table      "key:mid_max:rows,..."  지금 가장 무거운 늦은 연산(key)마다, mid 차선이 계산해도 되는 가장 늦은 scale 과 early 묶음의 줄 수.
                     비우면 제한 없음.  자세한 설명은 pfwx/pipe.py 맨 위

(아래는 ver02 의 설명)
pfwx.launch (ver02): ver01 + --prio (우선순위 + 비동기 backfill).  나머지(--lanes, --sdpa)는 ver01 과 같다.

--prio 1  [준영 제안: 요청마다 순위, backfill 은 step 을 기다리지 않고 비동기로, 빈자리는 바로 채움 / Claude 보완: 이른 scale 끼리는 한 kernel 로 묶음]
    요청에 순위를 매긴다 (들어온 순서 = 순위.  0번이 1순위).
    늦은 차선 (thread + CUDA stream, 큰 KV 공간 수만큼):
        아직 아무 차선도 맡지 않은 요청 중 순위가 가장 높은 것을 맡아, 그 요청의 남은 scale 을 끝(VAE 포함)까지 자기 속도로 계산한다.
        다른 요청을 기다리지 않는다.  예외 하나: 늦은 차선이 2개일 때, scale 이 --solo_from 이상인 구간은 순위가 높은 요청만 계산하고
        낮은 쪽은 그 scale 앞에서 멈춘다 (계산 결과와 KV 는 GPU 에 그대로 둔다).  높은 쪽이 끝나면 멈춘 곳부터 이어 간다.
    backfill 차선 (thread + CUDA stream 1개):
        작은 KV 공간이 비는 즉시 새 요청을 받아들이고, 늦은 차선이 맡지 않은 요청들의 이른 scale(작은 KV 공간에 들어가는 scale)을
        쉬지 않고 계산한다.  한 번에 계산하는 묶음은 순위가 높은 요청부터 넣고, 줄 수의 합이 --bf_rows 를 넘으면 순위가 낮은 요청은 그 묶음에서 빠진다.
        늦은 차선의 계산이 끝나기를 기다리지 않는다 (stream 이 달라서 GPU 가 두 줄의 kernel 을 같이 돌릴 수 있다).
    계산 자체는 엔진의 step 그대로다 (연산을 빼거나 줄이지 않는다).
    조건: 엔진을 --slots L --small_slots K 로 만든다 (L = 늦은 차선 수 = 큰 KV 공간 수, K >= 1 = 작은 KV 공간 수).
    측정 프로그램의 첫 run() 호출(시간을 재지 않는 warm-up)은 엔진의 원래 run() 으로 돈다: kernel 을 처음 만드는 일이 thread 여러 개에서 겹치지 않게.

(아래는 ver01 의 설명)
pfwx.launch (ver01): 엔진(pfw ver28)의 측정 프로그램을 그대로 실행하되, 실행 방식 두 가지를 바꿔 끼운다.  pfw 의 파일은 고치지 않는다.

    python -m pfwx.launch [--prio 1 --bf_rows 2048 --solo_from 10] [--lanes 2] [--sdpa mem|cudnn|flash] [--sdpa_min_q 1024]  pfw.prune_bench  <pfw.prune_bench 의 인자 그대로>

--lanes 2  (방향 1-2)
    요청 2개를 thread 2개가 하나씩 맡아 끝까지(S0~S12 + VAE) 계산한다.  thread 마다 CUDA stream 이 따로 있다.
    stream = GPU 에 kernel 을 보내는 줄.  한 줄 안의 kernel 은 차례로 실행되고, 서로 다른 줄의 kernel 은 GPU 가 동시에 실행할 수 있다.
    그래서 요청 A 가 Tensor Core 를 안 쓰는 kernel(복사, dtype 변환 등)을 돌리는 동안 요청 B 의 GEMM / attention 이 같이 돌 수 있다.
    계산 자체는 요청마다 엔진의 step([요청 1개]) 그대로다 (연산을 빼거나 줄이지 않는다).
    조건: 엔진을 --slots 2 --small_slots 0 으로 만든다 (KV 공간 2개, 차선 i 는 KV 공간 i 만 쓴다).
--sdpa KIND  (방향 2)
    self-attention 중 query 길이가 --sdpa_min_q 이상인 호출(기본 1024 = S9~S12)만, PyTorch 의 attention kernel 을 KIND 로 고정한다.
      flash = FlashAttention-2 kernel (지금 쓰는 것, kernel 이름 flash_fwd) | mem = memory-efficient kernel (fmha) | cudnn = cuDNN 의 attention
    수식은 같다 (softmax(q k^T * scale) v).  kernel 구현만 다르다.  cross-attention 과 S0~S8 은 그대로 둔다.
"""
import argparse
import atexit
import runpy
import sys
import threading
from collections import deque


def install_lanes(n):
    import torch
    from pfw.engine import MixedScaleEngine as Eng

    def run(self, requests, policy, log_steps=True, keep_images=True):
        assert self.n_small == 0 and self.n_big == n, \
            f"--lanes {n} 은 엔진을 --slots {n} --small_slots 0 으로 만들어야 한다 (지금: big {self.n_big}, small {self.n_small})"
        if getattr(self, "_lane_streams", None) is None:
            self._lane_streams = [torch.cuda.Stream(device=self.dev) for _ in range(n)] if self.is_cuda else [None] * n
            self._lane_warm = False
        waiting, lock, errs, logs = deque(requests), threading.Lock(), [], [[] for _ in range(n)]

        def lane(i, only_one=False):
            try:
                cm = torch.cuda.stream(self._lane_streams[i]) if self.is_cuda else _Null()
                with cm:                                                      # 이 thread 가 보내는 kernel 은 모두 stream i 로 간다
                    while True:
                        with lock:
                            if errs or not waiting:
                                return
                            r = waiting.popleft()
                            self.free_big.remove(i)                           # 차선 i 는 항상 KV 공간 i 를 쓴다.  다른 차선이 아직 쓰고 있을지
                            self.free_big.insert(0, i)                        # 모르는 공간을 받지 않게 하려는 것이다 (admit 은 맨 앞 것을 꺼낸다)
                            self.admit(r)
                            assert r.slot == i
                        while not r.done:
                            if log_steps:
                                logs[i].append([(r.rid, r.si, r.next_tokens())])
                            self.step([r])                                    # 엔진의 step 그대로: 요청 1개의 scale 1개
                        with lock:
                            self.release(r)
                            if not keep_images:
                                r.image = None
                        if only_one:
                            return
            except BaseException as e:                                        # noqa: BLE001  (OOM 포함, 아래에서 다시 던진다)
                with lock:
                    errs.append(e)

        if self.is_cuda:
            torch.cuda.synchronize()                                          # 기본 stream 에서 준비한 것(text 조건 등)이 끝난 뒤에 시작
        if not self._lane_warm:                                               # 이 프로세스의 첫 호출(측정 프로그램의 warm-up)에서는 차선마다
            self._lane_warm = True                                            # 요청 1개를 혼자 돌린다: kernel 을 처음 만드는 일(Triton, cuBLAS)이
            for i in range(n):                                                # 두 thread 에서 겹치지 않고, 각 stream 의 메모리 풀도 미리 잡힌다
                if waiting and not errs:
                    lane(i, only_one=True)
        if waiting and not errs:
            ts = [threading.Thread(target=lane, args=(i,), name=f"lane{i}") for i in range(min(n, len(waiting)))]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
        if errs:
            raise errs[0]
        if self.is_cuda:
            torch.cuda.synchronize()                                          # 두 stream 의 일이 모두 끝난 뒤에 돌아간다
        return [s for lg in logs for s in lg]

    Eng.run = run
    print(f"[pfwx] lanes={n}: 요청 {n}개를 thread {n}개 + CUDA stream {n}개로 동시에 계산한다 (요청마다 엔진의 step 그대로)", flush=True)


def install_prio(bf_rows, solo_from):
    import torch
    from pfw.engine import MixedScaleEngine as Eng
    run0 = Eng.run

    def run(self, requests, policy, log_steps=True, keep_images=True):
        if not getattr(self, "_prio_warm", False):                            # 첫 호출 = 측정 프로그램의 warm-up (시간을 재지 않는다)
            self._prio_warm = True                                            # 원래 run() 으로 돈다: kernel 을 처음 만드는 일이 한 thread 에서 끝난다
            return run0(self, requests, policy, log_steps=log_steps, keep_images=keep_images)
        nl = self.n_big
        assert self.n_small >= 1, f"--prio 는 엔진을 --small_slots 1 이상으로 만들어야 한다 (지금: big {self.n_big}, small {self.n_small})"
        if getattr(self, "_prio_streams", None) is None:
            self._prio_streams = [torch.cuda.Stream(device=self.dev) for _ in range(nl + 1)] if self.is_cuda else [None] * (nl + 1)
        streams = self._prio_streams
        cv = threading.Condition()                                            # 아래 상태를 바꿀 때는 항상 이 잠금을 잡는다
        waiting = deque(requests)                                             # 아직 GPU 에 올리지 않은 요청 (순위 순서)
        rank = {id(r): i for i, r in enumerate(requests)}                     # 순위: 들어온 순서 (0 = 1순위)
        active = []                                                           # GPU 에 올라와 있고 아직 끝나지 않은 요청
        st = {}                                                               # id(r) -> "bf" (backfill 이 계산할 수 있음) | "pass" (backfill 묶음 안) | "late" (늦은 차선이 맡음)
        late_cur = [None] * nl                                                # 늦은 차선 i 가 지금 맡은 요청
        errs, log, total, ndone = [], [], len(requests), [0]

        def sync(s):
            if s is not None:
                s.synchronize()                                               # 이 stream 에 보낸 kernel 이 모두 끝날 때까지 기다린다 (다른 stream 은 기다리지 않는다)

        def cm(s):
            return torch.cuda.stream(s) if s is not None else _Null()

        def finish(r):                                                        # cv 를 잡은 채로 부른다
            self.release(r)
            active.remove(r)
            ndone[0] += 1
            if not keep_images:
                r.image = None

        def backfill():
            s = streams[nl]
            try:
                with cm(s):
                    while True:
                        with cv:
                            if errs or ndone[0] == total:
                                return
                            new = []
                            while waiting and self.free_small:                # 작은 KV 공간이 비어 있으면 바로 새 요청을 올린다
                                r = waiting.popleft()
                                self.admit(r)
                                active.append(r)
                                st[id(r)] = "pass"                            # admit 이 보낸 kernel 이 끝날 때까지는 누구도 이 요청을 가져가지 못한다
                                new.append(r)
                            sel, used = [], 0
                            for r in sorted((r for r in active if st[id(r)] == "bf" and not self.needs_big(r)), key=lambda r: rank[id(r)]):
                                cost = 2 * r.next_tokens()
                                if not sel or used + cost <= bf_rows:         # 순위가 높은 요청부터.  줄 수 한도를 넘으면 낮은 순위는 이번 묶음에서 빠진다
                                    sel.append(r)
                                    used += cost
                            for r in sel:
                                st[id(r)] = "pass"
                            if not sel and not new:
                                cv.wait(0.002)                                # 할 일이 없다: 늦은 차선이 요청을 끝내거나 공간이 빌 때까지
                                continue
                            if sel and log_steps:
                                log.append([(r.rid, r.si, r.next_tokens()) for r in sel])
                        if sel:
                            self.step(sel)                                    # 엔진의 step 그대로: 고른 요청들의 다음 scale 을 한 번에 계산
                        sync(s)                                               # 다른 stream(늦은 차선)이 이 결과를 읽기 전에, 여기서 보낸 kernel 이 끝나야 한다
                        with cv:
                            for r in sel + new:
                                if r.done:                                    # (작은 모델에서만) 이른 scale 만으로 끝난 요청
                                    finish(r)
                                else:
                                    st[id(r)] = "bf"
                            cv.notify_all()
            except BaseException as e:                                        # noqa: BLE001  (OOM 포함, 아래에서 다시 던진다)
                with cv:
                    errs.append(e)
                    cv.notify_all()

        def late(i):
            s = streams[i]
            try:
                with cm(s):
                    while True:
                        with cv:
                            while True:
                                if errs or ndone[0] == total:
                                    return
                                cand = [r for r in active if st[id(r)] != "late"]
                                top = min(cand, key=lambda r: rank[id(r)]) if cand else None
                                if top is not None and st[id(top)] == "bf":   # 순위가 가장 높은 요청이 backfill 묶음 안에 있으면 그 묶음이 끝날 때까지만 기다린다
                                    break
                                cv.wait(0.002)
                            r = top
                            st[id(r)] = "late"
                            late_cur[i] = r
                        if s is not None:                                     # backfill stream 에서 만든 tensor 를 이 stream 에서 쓰고 버린다는 것을 PyTorch 에 알린다
                            for t in (r.next_input, r.summed_codes, r.ca_kv, r.gss, r.head_ss):
                                if t is not None:
                                    t.record_stream(s)                        # 이 stream 의 kernel 이 다 쓰기 전에 그 메모리가 다시 쓰이지 않게 한다
                        while not r.done:
                            if self.needs_big(r):                             # 작은 KV 공간에 더 못 들어간다: 큰 공간으로 옮긴다 (값 복사)
                                with cv:
                                    old = r.slot
                                    self.promote(r)
                                    self.free_small.remove(old)               # 복사 kernel 이 끝나기 전에는 옛 공간을 새 요청에게 주지 않는다
                                sync(s)
                                with cv:
                                    self.free_small.append(old)
                                    cv.notify_all()                           # backfill 차선: 빈 공간에 새 요청을 올려라
                            if r.si >= solo_from and nl > 1:                  # 늦은 차선이 2개일 때: 이 scale 부터는 순위가 높은 요청만 계산한다
                                with cv:
                                    while not errs and any(o is not None and o is not r and rank[id(o)] < rank[id(r)] for o in late_cur):
                                        cv.wait(0.002)                        # 낮은 순위는 여기서 멈춘다 (KV 와 중간 결과는 GPU 에 그대로)
                                    if errs:
                                        return
                            if log_steps:
                                with cv:
                                    log.append([(r.rid, r.si, r.next_tokens())])
                            self.step([r])                                    # 이 요청의 다음 scale 하나 (마지막 scale 은 VAE decode 까지)
                        sync(s)                                               # 이 요청의 kernel 이 모두 끝난 뒤에 KV 공간을 내놓는다
                        with cv:
                            finish(r)
                            late_cur[i] = None
                            cv.notify_all()
            except BaseException as e:                                        # noqa: BLE001
                with cv:
                    errs.append(e)
                    cv.notify_all()

        if self.is_cuda:
            torch.cuda.synchronize()                                          # 기본 stream 에서 준비한 것(text 조건 등)이 끝난 뒤에 시작
        ts = [threading.Thread(target=backfill, name="backfill")] + [threading.Thread(target=late, args=(i,), name=f"late{i}") for i in range(nl)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        if errs:
            raise errs[0]
        if self.is_cuda:
            torch.cuda.synchronize()
        return log

    Eng.run = run
    print(f"[pfwx] prio: 순위 + 비동기 backfill.  늦은 차선 = 큰 KV 공간 수, backfill 차선 1개 (묶음 줄 수 한도 {bf_rows}), "
          f"늦은 차선이 2개면 S{solo_from} 부터는 순위가 높은 요청만 계산", flush=True)


class _Null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def install_sdpa(kind, min_q):
    import torch
    import torch.nn.functional as F
    from pfw.engine import MixedScaleEngine as Eng
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        be = {"flash": SDPBackend.FLASH_ATTENTION, "mem": SDPBackend.EFFICIENT_ATTENTION, "cudnn": SDPBackend.CUDNN_ATTENTION}[kind]
        ctx = lambda: sdpa_kernel([be])
    except (ImportError, AttributeError, KeyError):                           # 오래된 PyTorch: cudnn 선택지가 없다
        assert kind in ("flash", "mem"), f"이 PyTorch({torch.__version__})에는 --sdpa {kind} 를 고르는 방법이 없다"
        ctx = lambda: torch.backends.cuda.sdp_kernel(enable_flash=kind == "flash", enable_math=False, enable_mem_efficient=kind == "mem")
    tl, cnt = threading.local(), dict(forced=0, other=0)
    sa0, sdpa0 = Eng._self_attn, F.scaled_dot_product_attention

    def _self_attn(self, li, sa, h, c):
        tl.on = True                                                          # 지금 self-attention 안이라는 표시 (cross-attention 은 건드리지 않는다)
        try:
            return sa0(self, li, sa, h, c)
        finally:
            tl.on = False

    def sdpa(query, key, value, attn_mask=None, **kw):
        if getattr(tl, "on", False) and attn_mask is None and query.shape[-2] >= min_q:
            cnt["forced"] += 1
            with ctx():                                                       # 이 호출만 KIND kernel 로.  못 쓰는 조건이면 PyTorch 가 에러를 낸다
                return sdpa0(query, key, value, attn_mask=attn_mask, **kw)
        cnt["other"] += 1
        return sdpa0(query, key, value, attn_mask=attn_mask, **kw)

    Eng._self_attn = _self_attn
    F.scaled_dot_product_attention = sdpa
    atexit.register(lambda: print(f"[pfwx] sdpa={kind}: self-attention {cnt['forced']}회를 {kind} kernel 로 고정했다 "
                                  f"(query 길이 >= {min_q}).  그 밖의 attention {cnt['other']}회는 그대로.", flush=True))
    print(f"[pfwx] sdpa={kind}: query 길이 >= {min_q} 인 self-attention 의 kernel 을 {kind} 로 고정한다 (PyTorch {torch.__version__})", flush=True)


def main():
    ap = argparse.ArgumentParser(prog="pfwx.launch")
    ap.add_argument("--lanes", type=int, default=1)
    ap.add_argument("--prio", type=int, default=0, help="1 = 우선순위 + 비동기 backfill (ver02)")
    ap.add_argument("--bf_rows", type=int, default=2048, help="--prio: backfill 묶음 하나의 줄 수 한도")
    ap.add_argument("--solo_from", type=int, default=10, help="--prio, 늦은 차선 2개: 이 scale 부터는 순위가 높은 요청만 계산")
    ap.add_argument("--pipe", type=int, default=0, help="1 = 순위가 있는 3단 pipeline (ver03).  --tiers 와 같이 쓴다")
    ap.add_argument("--tiers", type=str, default="", help='추가 KV 공간, 예: "2:32,5:4,10:1"')
    ap.add_argument("--early_last", type=int, default=8)
    ap.add_argument("--rows", type=int, default=5120)
    ap.add_argument("--table", type=str, default="")
    ap.add_argument("--sdpa", type=str, default="default", choices=["default", "flash", "mem", "cudnn"])
    ap.add_argument("--sdpa_min_q", type=int, default=1024)
    ap.add_argument("target", help="실행할 측정 프로그램 (pfw.prune_bench | pfw.gen_bench)")
    ap.add_argument("rest", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    assert not (a.prio and a.lanes > 1), "--prio 와 --lanes 는 같이 쓰지 않는다"
    assert not (a.pipe and (a.prio or a.lanes > 1 or a.sdpa != "default")), "--pipe 는 --prio / --lanes / --sdpa 와 같이 쓰지 않는다"
    assert bool(a.pipe) == bool(a.tiers), "--pipe 와 --tiers 는 같이 쓴다"
    if a.pipe:
        from pfwx.tiers import install_tiers
        from pfwx.pipe import install_pipe
        install_tiers(a.tiers)
        install_pipe(a.early_last, a.table, a.rows)
    if a.prio:
        install_prio(a.bf_rows, a.solo_from)
    if a.lanes > 1:
        install_lanes(a.lanes)
    if a.sdpa != "default":
        install_sdpa(a.sdpa, a.sdpa_min_q)
    if a.lanes <= 1 and a.sdpa == "default" and not a.prio and not a.pipe:
        print("[pfwx] 바꿔 끼운 것 없음: 엔진 그대로 실행", flush=True)
    sys.argv = [a.target] + a.rest
    runpy.run_module(a.target, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
