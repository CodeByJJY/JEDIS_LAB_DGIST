# overlap_detail_ver01.py : nsys 기록(sqlite)에서 "kernel 이 동시에 몇 개 돌고 있었는지" 를 자세히 본다.  GPU 를 쓰지 않는다.
# 사용: python3 overlap_detail_ver01.py "이름=<sqlite>:<mem.log>:<N>" ...
#   구간 = mem.log 의 'E' 줄이 가리키는 "이미지 N장을 만든 구간" (kernel_overlap_ver01.py 와 같은 방법).  시간은 모두 이미지 1장당 ms.
# 만드는 표 (비교군마다):
#   (1) 동시에 돌던 kernel 수(0, 1, 2, 3개 이상)별 시간과, 그 상태에서의 GPU 지표 평균 (0.1 ms 샘플)
#   (2) 동시에 돈 kernel 짝 (이름 2개)별 겹친 시간, 긴 순서로 12개
#   (3) kernel 이름별: 실행 시간 합, 그중 다른 kernel 과 겹쳐서 돈 시간
import bisect, collections, os, sqlite3, sys

def _win(db, mem, N):                                     # kernel_overlap_ver01.py 의 window() 와 같은 방법으로 구간을 찾는다
    c = sqlite3.connect(db)
    kc = {r[1] for r in c.execute("pragma table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}
    sid = 'k.streamId' if 'streamId' in kc else 'NULL'
    ks = sorted(c.execute(f"select r.start, k.start, k.end, {sid} from CUPTI_ACTIVITY_KIND_KERNEL k "
                          "join CUPTI_ACTIVITY_KIND_RUNTIME r on k.correlationId = r.correlationId"))
    if not ks: raise RuntimeError("kernel 기록이 없음")
    T = E = None; Es = []
    for l in open(mem):
        p = l.strip().split(',')
        if p[0] == 'T': T = (float(p[1]), float(p[2]))
        elif p[0] == 'E':
            Es.append(float(p[1]))
            if int(p[3]) == N: E = (float(p[1]), float(p[2]))
    if E is None: raise RuntimeError(f"{mem} 에 N={N} 의 E 줄이 없음")
    off = max(k[2] for k in ks) - max(Es) * 1e9
    tabs = {r[0] for r in c.execute("select name from sqlite_master where type='table'")}
    if T and 'TARGET_INFO_SESSION_START_TIME' in tabs:
        try:
            st = c.execute("select utcEpochNs from TARGET_INFO_SESSION_START_TIME").fetchone()[0]
            off_a = (T[1] - T[0]) * 1e9 - st
            if abs(off_a - off) < 2e8: off = off_a
        except Exception: pass
    w1 = E[0] * 1e9 + off; w0 = w1 - E[1] * 1e9
    return [(a, b, s) for l, a, b, s in ks if w0 <= l <= w1], E[1]

MAIN = ("SMs Active", "SM Issue", "Tensor Active", "DRAM Read", "DRAM Write")

def load(db, mem, N):
    sel, secs = _win(db, mem, N)                           # [(start, end, stream)], 구간 길이(초)
    c = sqlite3.connect(db)
    name = {}
    for a, b, n in c.execute("select k.start, k.end, s.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.shortName = s.id"):
        name[(a, b)] = n
    ks = [(a, b, s, name.get((a, b), "?")) for a, b, s in sel]
    return c, ks, secs

def main():
    for arg in sys.argv[1:]:
        g, spec = arg.split('=', 1); db, mem, N = spec.rsplit(':', 2); N = int(N)
        if not (os.path.isfile(db) and os.path.isfile(mem)):
            print(f"[{g}] (파일 없음: {db} 또는 {mem})\n"); continue
        try: c, ks, secs = load(db, mem, N)
        except Exception as e:
            print(f"[{g}] (기록을 읽지 못함: {type(e).__name__}: {e})\n"); continue
        if not ks: print(f"[{g}] (구간 안에 kernel 없음)\n"); continue
        ev = sorted([(a, 1, i) for i, (a, b, s, n) in enumerate(ks)] + [(b, 0, i) for i, (a, b, s, n) in enumerate(ks)])   # 같은 시각이면 끝(0)을 먼저
        run, prev = set(), ev[0][0]
        bycnt = collections.Counter(); pair = collections.Counter(); ktot = collections.Counter(); kovl = collections.Counter(); nstream = collections.Counter()
        seg_t, seg_n = [], []                               # 구간 경계 시각, 그때부터 돌던 kernel 수
        for t, d, i in ev:
            dt = t - prev
            if dt > 0:
                n = len(run); bycnt[min(n, 3)] += dt
                for j in run:
                    ktot[ks[j][3]] += dt
                    if n >= 2: kovl[ks[j][3]] += dt
                if n == 2:
                    x, y = sorted(ks[j][3] for j in run); pair[(x, y)] += dt
                if n >= 2: nstream[len({ks[j][2] for j in run})] += dt
            if d: run.add(i)
            else: run.discard(i)
            prev = t; seg_t.append(t); seg_n.append(min(len(run), 3))
        w0, w1 = ev[0][0], ev[-1][0]
        names = dict(c.execute("select metricId, metricName from TARGET_INFO_GPU_METRICS group by metricId"))
        cols = []
        for key in MAIN:
            cand = [i for i, m in names.items() if key.lower() in m.lower() and "Throughput %" in m] or [i for i, m in names.items() if key.lower() in m.lower()]
            cols.append(min(cand, key=lambda i: len(names[i])) if cand else None)
        acc = {n: [[0.0, 0] for _ in MAIN] for n in range(4)}; nsmp = collections.Counter(); seen = {n: set() for n in range(4)}
        for t, i, v in c.execute("select timestamp, metricId, value from GPU_METRICS where timestamp between ? and ?", (w0, w1)):
            if i not in cols: continue
            j = bisect.bisect_right(seg_t, t) - 1
            n = seg_n[j] if j >= 0 else 0
            a = acc[n][cols.index(i)]; a[0] += v; a[1] += 1; seen[n].add(t)
        f = lambda x: f"{x / 1e6 / N:10.2f}"
        wall = (w1 - w0) / 1e6 / N
        print(f"[{g}] 이미지 {N}장 구간.  첫 kernel 시작 ~ 마지막 kernel 끝 = {wall:.2f} ms (이미지 1장당).  kernel 호출 {len(ks) / N:.1f}회 (1장당)")
        print("  (1) 같은 시각에 돌던 kernel 수별 시간과 GPU 지표 평균 (지표 단위 %, 0.1 ms 샘플의 평균, GPU 전체)")
        print(f"  {'kernel 수':10}{'시간 ms':>10}{'비중 %':>8}{'샘플 수':>9}" + "".join(f"{m:>15}" for m in ("SMs Active", "SM Issue", "Tensor Active", "DRAM Read BW", "DRAM Write BW")))
        for n, lab in ((0, "0개"), (1, "1개"), (2, "2개"), (3, "3개 이상")):
            ms = "".join(f"{(a[0] / a[1]):15.1f}" if a[1] else f"{'-':>15}" for a in acc[n])
            print(f"  {lab:10}{f(bycnt[n])}{100 * bycnt[n] / max(w1 - w0, 1):8.2f}{len(seen[n]):9d}{ms}")
        t2 = bycnt[2] + bycnt[3]
        print(f"  kernel 2개 이상이 같이 돈 시간 = {t2 / 1e6 / N:.2f} ms (구간의 {100 * t2 / max(w1 - w0, 1):.2f}%)."
              + (f"  그중 서로 다른 stream 의 kernel 이 섞인 시간 = {sum(v for k, v in nstream.items() if k >= 2) / 1e6 / N:.2f} ms" if t2 else ""))
        print("  (2) 같이 돈 kernel 짝 (kernel 이 정확히 2개 돌던 시간만), 긴 순서로 12개")
        print(f"  {'겹친 시간 ms':>12}  kernel 짝")
        for (x, y), v in pair.most_common(12): print(f"  {v / 1e6 / N:12.2f}  {x[:40]}  +  {y[:40]}")
        if not pair: print("  (없음)")
        print("  (3) kernel 이름별 실행 시간과, 그중 다른 kernel 과 같이 돈 시간 (실행 시간이 긴 순서로 12개)")
        print(f"  {'kernel':42}{'실행 시간 ms':>12}{'같이 돈 시간 ms':>14}{'%':>7}")
        for k, v in ktot.most_common(12): print(f"  {k[:40]:42}{v / 1e6 / N:12.2f}{kovl[k] / 1e6 / N:14.2f}{100 * kovl[k] / v:7.1f}")
        print()

if __name__ == "__main__":
    main()
