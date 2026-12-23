"""pfwx.pipe (ver01): 순위가 있는 3단 pipeline.  엔진의 run() 만 바꿔 끼운다 (계산은 엔진의 step 그대로: 연산을 빼거나 줄이지 않는다).

[준영 제안] GPU 위에는 올라갈 수 있는 최대한의 요청 연산이 올라간다.  용량이 모자라면 후순위 요청의 연산은 바로 내려오고(결과는 보관),
           빈자리는 바로 채운다.  step 으로 묶어서 서로를 기다리게 하지 않는다.  요청에는 순위가 있다 (들어온 순서, 0번이 1순위).
           빈자리는 미리 안다: scale 마다 쓰는 자원이 정해져 있으므로 "지금 가장 무거운 연산이 무엇인가 -> 그 옆에 무엇을 얹어도 되는가" 를 표로 둔다.
[Claude 보완] 요청이 지나가는 scale 을 세 구간으로 나누고, 구간마다 차선(thread + CUDA stream) 하나를 둔다.

    early 차선 : S0 ~ S(early_last).  여러 요청의 이른 scale 을 한 kernel 묶음으로 계산한다 (순위가 높은 요청부터, 줄 수 한도까지).
    mid 차선   : S(early_last+1) ~ S(mid_last).  요청 1개씩.  mid_last = --tiers 로 만든 "중간 크기 KV 공간"에 들어가는 마지막 scale.
    main 차선  : 그 뒤 ~ 마지막 scale + VAE.  요청 1개씩.  여기 있는 요청이 항상 순위가 가장 높고, 멈추지 않는다.

    세 차선은 서로의 끝을 기다리지 않는다 (stream 이 달라서 GPU 가 세 줄의 kernel 을 같이 돌릴 수 있다).
    요청은 한 구간이 끝나면 그 자리에 멈춰 있고(KV 와 중간 결과는 GPU 에 그대로), 다음 차선이 비면 순위가 높은 것부터 가져간다.

표 (--table "key:mid_max:rows,...") : key = 지금 GPU 에서 가장 무거운 늦은 연산 (main 차선의 scale 번호, VAE decode 중이면 vae.
    main 차선이 쉬고 있으면 mid 차선의 scale 번호, 둘 다 쉬면 idle).
    mid_max = 그때 mid 차선이 계산해도 되는 가장 늦은 scale,  rows = 그때 early 차선의 한 묶음이 가질 수 있는 줄 수(= 토큰 수 x 2).
    표에 없는 key 는 "제한 없음" (mid_max 99, rows = --rows).

멈추는 단위 = block (scale 1개 = block 40개).  각 block 의 self-attention 직전에 표를 다시 본다:
    mid 차선 : 지금 scale 이 mid_max 보다 늦으면 그 block 앞에서 기다린다.  허용되면 그 block 부터 이어 간다.
    early 차선: 지금 묶음의 줄 수가 rows 보다 크면 그 block 앞에서 멈추고, 그동안 한도에 들어가는 더 가벼운 묶음(순위가 낮은 요청의
               더 이른 scale)을 먼저 계산한다.  한도가 다시 커지면 멈춘 묶음을 그 block 부터 이어 간다.
    이미 GPU 에 보낸 kernel 은 취소할 수 없으므로, "바로" 는 "보내 둔 kernel 이 끝나는 대로(block 1개 안쪽)" 를 뜻한다.

측정 프로그램의 첫 run() 호출(시간을 재지 않는 warm-up)은 같은 차선 구조로 돌되 한 번에 한 차선만 계산한다 (kernel 을 처음 만드는 일이
thread 여러 개에서 겹치지 않게).
"""
import atexit
import threading
from collections import deque

_tls = threading.local()
STATS = dict(runs=0, early=0, mid=0, main=0, early_pause=0, early_nested=0, mid_pause=0, max_on_gpu=0, moves=0)


class _Stop(Exception):
    """다른 차선에서 에러가 나서 이 차선도 멈춘다"""


class _Null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def parse_table(spec):
    tbl = {}
    for part in [p for p in (spec or "").split(",") if p.strip()]:
        k, m, rows = part.split(":")
        tbl[k if k in ("vae", "idle") else int(k)] = (int(m), int(rows))
    return tbl


def install_pipe(early_last, table_spec, cap_rows, max_depth=3):
    import torch
    from pfw.engine import MixedScaleEngine as Eng
    assert hasattr(Eng, "ensure_tiers"), "--pipe 는 --tiers 와 같이 쓴다 (pfwx.tiers 를 먼저 설치)"
    tbl = parse_table(table_spec)
    sa0, dec0 = Eng._self_attn, Eng._decode

    def _self_attn(self, li, sa, h, c):                                       # block 마다 1번 불린다 -> 여기가 멈춤 지점
        g = getattr(_tls, "gate", None)
        if g is not None:
            g(li)
        return sa0(self, li, sa, h, c)

    def _decode(self, z):                                                     # 마지막 scale 뒤의 VAE decode
        f = getattr(_tls, "on_vae", None)
        if f is not None:
            f()
        return dec0(self, z)

    def run(self, requests, policy, log_steps=True, keep_images=True):
        if not requests:
            return []
        self.ensure_tiers(requests[0].scale_schedule)
        S, E_ = requests[0].n_scales, early_last
        lasts = [p["last"] for p in self._pools]
        assert E_ in lasts and E_ < S - 1, f"--early_last {E_}: 정확히 그 scale 까지 들어가는 KV 공간이 있어야 하고, 마지막 scale 보다 앞이어야 한다 (공간: {sorted(lasts)})"
        mids = [l for l in lasts if E_ < l < S - 1]
        M = max(mids) if mids else E_                                         # mid 차선이 맡는 마지막 scale (중간 공간이 없으면 mid 차선도 없다)
        warm = not getattr(self, "_pipe_warm", False)                         # 첫 호출 = warm-up: 한 번에 한 차선만 계산, 멈춤 지점은 끈다
        self._pipe_warm = True
        if getattr(self, "_pipe_streams", None) is None:
            self._pipe_streams = [torch.cuda.Stream(device=self.dev) for _ in range(3)] if self.is_cuda else [None] * 3
        s_main, s_mid, s_early = self._pipe_streams
        cv = threading.Condition()                                            # 아래 목록 / 상태를 바꿀 때는 항상 이 잠금을 잡는다
        ser = threading.Lock() if warm else _Null()
        waiting = deque(requests)                                             # 아직 GPU 에 올리지 않은 요청 (순위 순서)
        rank = {id(r): i for i, r in enumerate(requests)}                     # 순위: 들어온 순서 (0 = 1순위)
        rk = lambda r: rank[id(r)]
        active = []                                                           # GPU 에 올라와 있고 아직 끝나지 않은 요청
        st = {}                                                               # id(r) -> "idle" (scale 사이에 멈춰 있음) | "busy" (어느 차선의 계산 안)
        late = dict(main=None, mid=None)                                      # main / mid 차선이 지금 계산하는 scale (None = 쉬는 중, "vae" = VAE decode)
        errs, log, total, ndone = [], [], len(requests), [0]

        def sync(s):
            if s is not None:
                s.synchronize()                                               # 이 stream 에 보낸 kernel 이 모두 끝날 때까지 기다린다 (다른 stream 은 기다리지 않는다)

        def cm(s):
            return torch.cuda.stream(s) if s is not None else _Null()

        def key_now():                                                        # 지금 GPU 에서 가장 무거운 늦은 연산
            k = late["main"]
            if k is None:
                k = late["mid"]
            return "idle" if k is None else k

        def rows_now():                                                       # early 차선의 한 묶음이 지금 가질 수 있는 줄 수
            return tbl.get(key_now(), (99, cap_rows))[1]

        def fits(rows):                                                       # 늦은 연산이 하나도 없으면(idle) 계산 중인 묶음을 멈출 이유가 없다
            return rows <= rows_now() or key_now() == "idle"

        def mid_ok(si):                                                       # mid 차선이 지금 scale si 를 계산해도 되는가
            k = late["main"]
            return k is None or si <= tbl.get(k, (99, cap_rows))[0]

        def set_late(lane, v):
            late[lane] = v
            with cv:
                cv.notify_all()                                               # 멈춰 있는 차선들이 표를 다시 보게 한다

        def finish(r):                                                        # cv 를 잡은 채로 부른다
            self.release(r)
            active.remove(r)
            ndone[0] += 1
            if not keep_images:
                r.image = None

        def adopt(r, s):                                                      # 다른 stream 에서 만든 tensor 를 이 stream 에서 쓰고 버린다는 것을 PyTorch 에 알린다
            if s is not None:
                for t in (r.next_input, r.summed_codes, r.ca_kv, r.gss, r.head_ss):
                    if t is not None:
                        t.record_stream(s)                                    # 이 stream 의 kernel 이 다 쓰기 전에 그 메모리가 다시 쓰이지 않게 한다

        def move(r, new, s):                                                  # 더 큰 KV 공간으로 옮긴다 (다른 차선에서 넘겨받을 때)
            old = self.tier_copy(r, new)
            sync(s)                                                           # 복사 kernel 이 끝나기 전에는 옛 공간을 다른 요청에게 주지 않는다
            with cv:
                self.tier_free(old)
                STATS["moves"] += 1
                cv.notify_all()

        # ------------------------------------------------------------ early 차선
        def admit_new():                                                      # cv 를 잡은 채로.  가장 작은 KV 공간이 비어 있으면 바로 새 요청을 올린다
            while waiting and self.free_slots:
                r = waiting.popleft()
                self.admit(r)
                active.append(r)
                st[id(r)] = "idle"
            STATS["max_on_gpu"] = max(STATS["max_on_gpu"], len(active))

        def pick(budget, force_first):
            """cv 를 잡은 채로.  early 구간의 요청을 순위가 높은 것부터 줄 수 한도(budget)까지 고른다.  고른 것은 "busy" 가 된다.
            blocker: 순위가 더 높은데 이번 묶음에 못 든 요청의 scale.  그보다 같거나 늦은 scale 의 요청은 고르지 않는다 (순위 역전 방지)."""
            sel, used, blocker = [], 0, 10 ** 9
            for r in sorted((r for r in active if r.si <= E_), key=rk):
                if st[id(r)] != "idle":                                       # 멈춰 있는 묶음(위 단계) 안의 요청
                    blocker = min(blocker, r.si)
                    continue
                cost, new = 2 * r.next_tokens(), None
                ok = r.si < blocker and (used + cost <= budget or (force_first and not sel))
                if ok and self.needs_big(r):                                  # 다음 scale 이 지금 공간에 안 들어간다: early 구간의 더 큰 공간을 잡는다
                    new = self.tier_reserve(r, hi=E_)
                    ok = new is not None
                if ok:
                    sel.append((r, new))
                    used += cost
                    st[id(r)] = "busy"
                else:
                    blocker = min(blocker, r.si)
            return sel, used

        def early_gate(rows, depth):
            def gate(li):
                if fits(rows):
                    return
                STATS["early_pause"] += 1                                     # 이 묶음은 여기(block li 앞)에서 멈춘다.  K/V 와 중간값은 그대로 있다
                while True:
                    with cv:
                        if errs:
                            raise _Stop()
                        if fits(rows):
                            return                                            # 한도가 다시 커졌다: block li 부터 이어 간다
                        admit_new()
                        sel, used = pick(rows_now(), False) if depth < max_depth else ([], 0)
                        if not sel:
                            cv.wait(0.002)
                            continue
                    STATS["early_nested"] += 1
                    run_early(sel, used, depth + 1)                           # 멈춘 동안, 한도에 들어가는 더 가벼운 묶음을 계산한다
            return gate

        def run_early(sel, used, depth):
            items = [r for r, _ in sel]
            with ser:
                olds = [self.tier_copy(r, new) for r, new in sel if new is not None]   # 같은 stream 안이라 순서가 지켜진다: 바로 내놓아도 된다
                with cv:
                    for o in olds:
                        self.tier_free(o)
                    STATS["moves"] += len(olds)
                    STATS["early"] += 1
                    if log_steps:
                        log.append([(r.rid, r.si, r.next_tokens()) for r in items])
                prev = getattr(_tls, "gate", None)
                _tls.gate = None if warm else early_gate(used, depth)
                try:
                    self.step(items)                                          # 엔진의 step 그대로: 고른 요청들의 다음 scale 을 한 번에 계산
                finally:
                    _tls.gate = prev
                sync(s_early)                                                 # 다른 차선이 이 결과를 읽기 전에, 여기서 보낸 kernel 이 끝나야 한다
            with cv:
                for r in items:
                    if r.done:                                                # (작은 모델에서만) early 구간에서 끝난 요청
                        finish(r)
                    else:
                        st[id(r)] = "idle"
                cv.notify_all()

        def early_lane():
            with cm(s_early):
                while True:
                    with cv:
                        if errs or ndone[0] == total:
                            return
                        admit_new()
                        sel, used = pick(rows_now(), key_now() == "idle")     # 늦은 연산이 없을 때는 맨 앞 요청 1개는 한도와 상관없이 계산한다
                        if not sel:
                            cv.wait(0.002)
                            continue
                    run_early(sel, used, 0)

        # ------------------------------------------------------------ mid / main 차선 (요청 1개씩)
        def take(lo, hi):
            """cv 를 잡은 채로.  scale 이 (lo, hi] 구간 앞에 멈춰 있는 요청 중 순위가 가장 높은 것을 가져온다.
            더 큰 KV 공간이 필요하면 잡는다.  공간이 없으면 (None, None)."""
            cand = [r for r in active if st[id(r)] == "idle" and lo < r.si <= hi]
            if not cand:
                return None, None
            r, new = min(cand, key=rk), None
            if self.needs_big(r):
                new = self.tier_reserve(r, lo=lo, hi=hi if hi < S - 1 else 10 ** 9)
                if new is None:
                    return None, None
            st[id(r)] = "busy"
            return r, new

        def mid_gate(si):
            def gate(li):
                if mid_ok(si):
                    return
                STATS["mid_pause"] += 1                                       # 순위가 더 높은 요청(main 차선)이 무거운 scale 에 있다: block li 앞에서 기다린다
                with cv:
                    while not errs and not mid_ok(si):
                        cv.wait(0.002)
                    if errs:
                        raise _Stop()
            return gate

        def late_lane(name, s, lo, hi):
            is_main = name == "main"
            with cm(s):
                if is_main:
                    _tls.on_vae = lambda: set_late("main", "vae")
                while True:
                    with cv:
                        while True:
                            if errs or ndone[0] == total:
                                return
                            r, new = take(lo, hi)
                            if r is not None:
                                break
                            cv.wait(0.002)
                    with ser:
                        adopt(r, s)
                        if new is not None:
                            move(r, new, s)
                        while not r.done and r.si <= hi:
                            if self.needs_big(r):                             # 이 구간 안에서 더 큰 공간이 필요하다 (중간 공간이 두 종류일 때)
                                with cv:
                                    new = self.tier_reserve(r, lo=lo, hi=hi)
                                if new is None:
                                    break                                     # 자리가 없다: 여기 멈춰 두고 다음에 다시 본다
                                move(r, new, s)
                            si = r.si
                            with cv:
                                STATS[name] += 1
                                if log_steps:
                                    log.append([(r.rid, si, r.next_tokens())])
                            _tls.gate = None if (warm or is_main) else mid_gate(si)
                            set_late(name, si)
                            try:
                                self.step([r])                                # 이 요청의 다음 scale 하나 (마지막 scale 은 VAE decode 까지)
                            finally:
                                _tls.gate = None
                        sync(s)                                               # 이 요청의 kernel 이 모두 끝난 뒤에 다음 차선에 넘기거나 KV 공간을 내놓는다
                        late[name] = None
                    with cv:
                        if r.done:
                            finish(r)
                        else:
                            st[id(r)] = "idle"
                        cv.notify_all()

        def guard(fn, *a):
            try:
                fn(*a)
            except BaseException as e:                                        # noqa: BLE001  (OOM 포함, 아래에서 다시 던진다)
                with cv:
                    errs.append(e)
                    cv.notify_all()

        if self.is_cuda:
            torch.cuda.synchronize()                                          # 기본 stream 에서 준비한 것(text 조건 등)이 끝난 뒤에 시작
        ts = [threading.Thread(target=guard, args=(late_lane, "main", s_main, M, S - 1), name="main"),
              threading.Thread(target=guard, args=(early_lane,), name="early")]
        if M > E_:
            ts.append(threading.Thread(target=guard, args=(late_lane, "mid", s_mid, E_, M), name="mid"))
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        STATS["runs"] += 1
        real = [e for e in errs if not isinstance(e, _Stop)]
        if errs:
            raise (real or errs)[0]
        if self.is_cuda:
            torch.cuda.synchronize()
        return log

    Eng._self_attn, Eng._decode, Eng.run = _self_attn, _decode, run
    show = ", ".join(f"{k}: mid 는 {'제한 없음' if m >= 99 else f'S{m} 까지'} / early 묶음 {r}줄" for k, (m, r) in tbl.items()) or "없음 (제한 없음)"
    print(f"[pfwx] pipe: early 차선 = S0~S{early_last}, 그 뒤는 mid / main 차선.  early 묶음의 줄 수 한도(표에 없을 때) {cap_rows}.  표 = {show}", flush=True)
    atexit.register(lambda: print("[pfwx] pipe stats: " + ", ".join(f"{k}={v}" for k, v in STATS.items()), flush=True))
