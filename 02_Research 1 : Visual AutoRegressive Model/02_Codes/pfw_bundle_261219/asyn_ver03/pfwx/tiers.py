"""pfwx.tiers (ver01): KV 공간을 크기별로 여러 종류 두기.  pfw 의 파일은 고치지 않는다 (실행 중에 엔진 class 의 함수 몇 개를 바꿔 끼운다).

[준영 제안] 이른 scale 의 요청은 KV 가 작으므로 많이 올릴 수 있어야 한다 ("S0 는 100개").  [Claude 보완] 엔진(ver28)에는 KV 공간이
두 종류(큰 것 = 모든 scale, 작은 것 = --small_last 까지)뿐이라서, 종류를 더 둘 수 있게 한다.

    --tiers "2:32,5:4,10:1"   =   S2 까지 들어가는 공간 32개, S5 까지 4개, S10 까지 1개  (엔진의 큰 공간 / 작은 공간은 그대로 있다)

용어: KV 공간 = 요청 1개의 key/value(self-attention 이 지난 scale 의 토큰을 다시 읽으려고 저장해 두는 값)를 담는 자리.
      요청이 scale s 까지 계산하면 S0~Ss 의 토큰 수 합만큼의 KV 가 쌓인다.  그래서 S2 까지만 갈 요청은 토큰 21개 자리면 된다.
요청은 가장 작은 공간에 올라오고(admit), 다음 scale 이 지금 공간에 안 들어가면 그 scale 이 들어가는 가장 작은 빈 공간으로 옮긴다
(tier_reserve 로 자리를 잡고, tier_copy 로 지금까지의 K/V 를 복사).  값은 그대로 복사하므로 계산 결과는 바뀌지 않는다.

엔진에서 바꿔 끼우는 것: in_small (공간 종류 번호를 돌려줌), needs_big (지금 공간에 다음 scale 이 안 들어가는가), _stream0, release,
_self_attn / _self_attn_fused (K/V tensor 를 고르는 한 줄만.  엔진의 소스를 읽어 그 한 줄을 바꾼 함수를 만든다: 나머지는 엔진 그대로).
"""
import inspect
import textwrap

import numpy as np

_OLD = '(self.k_small[li], self.v_small[li]) if g["small"] else (self.k_cache[li], self.v_cache[li])'
_NEW = 'self._pool_kv(g["small"], li)'


def parse_tiers(spec):
    out = []
    for part in [p for p in (spec or "").split(",") if p.strip()]:
        last, n = part.split(":")
        out.append((int(last), int(n)))
    assert len({l for l, _ in out}) == len(out), f"--tiers 에 같은 scale 이 두 번 있다: {spec}"
    return sorted(out)


def _retarget(fn, module):
    """엔진 함수의 소스에서 'K/V tensor 를 고르는 줄'만 바꾼 함수를 만든다.  그 줄이 정확히 1번 나오지 않으면 멈춘다 (엔진이 다른 버전)."""
    src = textwrap.dedent(inspect.getsource(fn))
    assert src.count(_OLD) == 1, f"엔진의 {fn.__name__} 이 예상한 모양이 아니다 (pfw ver28 이 아닌가?)"
    ns = {}
    exec(compile(src.replace(_OLD, _NEW), f"<pfwx.tiers {fn.__name__}>", "exec"), vars(module), ns)
    return ns[fn.__name__]


def install_tiers(spec):
    import torch
    import pfw.engine as E
    Eng = E.MixedScaleEngine
    tiers = parse_tiers(spec)
    assert tiers, "--tiers 가 비어 있다"
    init0 = Eng.__init__

    def __init__(self, *a, **k):
        init0(self, *a, **k)
        assert self.group_attn == "loop", "--tiers 는 --group_attn loop (기본값) 에서만 쓴다"
        self._pools = None                                                    # 첫 요청의 scale 목록을 알아야 크기를 정할 수 있다 (ensure_tiers)

    @torch.no_grad()
    def ensure_tiers(self, sched):
        """공간 종류 목록을 만든다 (한 번만).  pool 0 = 엔진의 큰 공간, pool 1 = 엔진의 작은 공간(있으면), 그 뒤 = --tiers 의 공간들."""
        if self._pools is not None:
            return
        cum = np.cumsum([int(p[0] * p[1] * p[2]) for p in sched])            # cum[s] = S0~Ss 의 토큰 수 합
        S = len(sched)
        pools = [dict(L=self.Lmax, last=S - 1, n=self.n_big, base=0, k=self.k_cache, v=self.v_cache, free=self.free_big)]
        if self.n_small:
            lasts = [s for s in range(S) if cum[s] == self.Lsmall]
            assert lasts, f"엔진의 작은 공간 크기({self.Lsmall} 토큰)가 어느 scale 까지의 합과도 같지 않다"
            pools.append(dict(L=self.Lsmall, last=lasts[0], n=self.n_small, base=self.n_big, k=self.k_small, v=self.v_small, free=self.free_small))
        base = self.n_big + self.n_small
        for last, n in tiers:
            assert 0 <= last < S - 1, f"--tiers 의 scale {last} 는 0 ~ {S - 2} 여야 한다 (마지막 scale 은 큰 공간)"
            assert all(p["last"] != last for p in pools), f"--tiers 의 S{last} 공간은 엔진의 공간과 겹친다 (--small_last 와 같은 값)"
            L = int(cum[last])
            shape = (2 * n, L, self.H, self.D)                                # 요청 1개 = CFG 의 두 줄(cond / uncond)
            pools.append(dict(L=L, last=last, n=n, base=base, free=list(range(base, base + n)),
                              k=[torch.empty(shape, device=self.dev, dtype=self.adt) for _ in self.blocks],
                              v=[torch.empty(shape, device=self.dev, dtype=self.adt) for _ in self.blocks]))
            base += n
        self._slot_pool = [i for i, p in enumerate(pools) for _ in range(p["n"])]   # 공간 번호 -> pool 번호
        self._order = sorted(range(len(pools)), key=lambda i: pools[i]["L"])        # 작은 공간부터
        self._pools = pools
        self.free_slots = pools[self._order[0]]["free"]                             # 새 요청은 가장 작은 공간으로
        per_tok = 2 * self.C * 2 * self.adt.itemsize * len(self.blocks)             # 토큰 1개의 K 와 V (CFG 두 줄, 모든 block) [byte]
        desc = ", ".join(f"S{pools[i]['last']} 까지 x {pools[i]['n']}개 ({pools[i]['L']} 토큰, 개당 {pools[i]['L'] * per_tok / 2 ** 30:.3f} GiB)" for i in self._order)
        tot = sum(p["L"] * p["n"] for p in pools) * per_tok / 2 ** 30
        print(f"[pfwx] tiers: KV 공간 = {desc}.  KV 합 {tot:.2f} GiB", flush=True)

    def in_small(self, r):                                                    # 엔진은 이 값을 '참 / 거짓' 과 '묶음을 나누는 번호' 로만 쓴다
        return self._slot_pool[r.slot] if self._pools is not None else r.slot >= self.n_big

    def needs_big(self, r):                                                   # 다음 scale 의 K/V 가 지금 공간에 안 들어가는가
        if self._pools is None:
            return self.in_small(r) and r.cur_len + r.next_tokens() > self.Lsmall
        return r.cur_len + r.next_tokens() > self._pools[self._slot_pool[r.slot]]["L"]

    def _stream0(self, r):
        if self._pools is None:
            return (self.k_small, self.v_small, 2 * (r.slot - self.n_big)) if r.slot >= self.n_big else (self.k_cache, self.v_cache, 2 * r.slot)
        p = self._pools[self._slot_pool[r.slot]]
        return p["k"], p["v"], 2 * (r.slot - p["base"])

    def _pool_kv(self, pi, li):
        if self._pools is None:
            return (self.k_small[li], self.v_small[li]) if pi else (self.k_cache[li], self.v_cache[li])
        p = self._pools[pi]
        return p["k"][li], p["v"][li]

    def release(self, r):
        if self._pools is None:
            (self.free_small if r.slot >= self.n_big else self.free_big).append(r.slot)
        else:
            self._pools[self._slot_pool[r.slot]]["free"].append(r.slot)
        r.slot = -1
        r.next_input = r.ca_kv = r.gss = r.head_ss = None
        r.keep_idx = r.prev_logits = r.kv_idx = None

    def tier_last(self, r):
        """r 이 지금 있는 공간에 들어가는 마지막 scale"""
        return self._pools[self._slot_pool[r.slot]]["last"]

    def tier_reserve(self, r, lo=-1, hi=10 ** 9):
        """r 의 다음 scale 이 들어가는 공간 종류 중 가장 작은 종류에서 빈 공간 하나를 잡아 그 번호를 돌려준다 (없으면 None).
        lo < (그 공간의 마지막 scale) <= hi 인 종류만 본다.  목록을 바꾸므로 잠금을 잡은 채로 부른다.
        그 종류가 꽉 차 있으면 더 큰 종류가 비어 있어도 잡지 않는다: 순위가 낮은 요청이 더 큰 공간을 먼저 차지하면,
        그 공간이 필요한 순위 높은 요청이 영영 못 들어가서 서로 기다리게 된다 (CPU 테스트에서 실제로 멈췄던 경우)."""
        need = r.cur_len + r.next_tokens()
        for i in self._order:
            p = self._pools[i]
            if p["L"] >= need and lo < p["last"] <= hi:
                return p["free"].pop(0) if p["free"] else None
        return None

    @torch.no_grad()
    def tier_copy(self, r, new):
        """r 의 지금까지의 K/V 를 공간 new 로 복사하고 r 을 그리로 옮긴다.  옛 공간 번호를 돌려준다 (부르는 쪽이 tier_free 로 내놓는다)."""
        old, cur = r.slot, r.cur_len
        ps, pd = self._pools[self._slot_pool[old]], self._pools[self._slot_pool[new]]
        a, b = 2 * (old - ps["base"]), 2 * (new - pd["base"])
        if cur:
            for src, dst in zip(ps["k"] + ps["v"], pd["k"] + pd["v"]):
                dst[b:b + 2, :cur].copy_(src[a:a + 2, :cur])
        r.slot = new
        self.n_promote += 1
        return old

    def tier_free(self, slot):
        self._pools[self._slot_pool[slot]]["free"].append(slot)

    Eng.__init__, Eng.ensure_tiers = __init__, ensure_tiers
    Eng.in_small, Eng.needs_big, Eng._stream0, Eng._pool_kv, Eng.release = in_small, needs_big, _stream0, _pool_kv, release
    Eng.tier_last, Eng.tier_reserve, Eng.tier_copy, Eng.tier_free = tier_last, tier_reserve, tier_copy, tier_free
    Eng._self_attn, Eng._self_attn_fused = _retarget(Eng._self_attn, E), _retarget(Eng._self_attn_fused, E)
    print(f"[pfwx] tiers: 추가 KV 공간 = {', '.join(f'S{l} 까지 x {n}개' for l, n in tiers)}", flush=True)
