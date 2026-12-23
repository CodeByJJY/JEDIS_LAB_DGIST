# kernel_overlap_ver01.py : nsys 기록(sqlite)에서 "kernel 2개 이상이 동시에 실행된 시간"을 잰다.  GPU를 쓰지 않는다.
# 사용: python3 kernel_overlap_ver01.py "이름=<sqlite>:<mem.log>:<N>" ...
#   구간 = mem.log 의 'E,<끝 시각>,<걸린 초>,<N>' 줄이 가리키는 "이미지 N장을 만든 구간" (nsys_usage_ver01.py 와 같은 방법으로 찾는다).
#   kernel 마다 GPU 에서 실행을 시작한 시각과 끝난 시각이 기록에 있다.  그 구간들을 겹쳐서
#     1개 이상 실행 중인 시간, 2개 이상 실행 중인 시간, kernel 실행 시간의 합  을 구한다.
#   stream 이 1개인 실행(B-4 등)은 kernel 이 차례로만 실행되므로 "2개 이상"이 0 에 가까워야 한다.
import sqlite3, sys, os, collections

def window(db, mem, N):
    c = sqlite3.connect(db)
    kc = {r[1] for r in c.execute("pragma table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}
    sid = 'k.streamId' if 'streamId' in kc else 'NULL'
    ks = sorted(c.execute(f"select r.start, k.start, k.end, {sid} from CUPTI_ACTIVITY_KIND_KERNEL k "
                          "join CUPTI_ACTIVITY_KIND_RUNTIME r on k.correlationId = r.correlationId"))
    if not ks: sys.exit(f"FAIL: {db} 에 kernel 기록이 없음")
    T = E = None; Es = []
    for l in open(mem):
        p = l.strip().split(',')
        if p[0] == 'T': T = (float(p[1]), float(p[2]))
        elif p[0] == 'E':
            Es.append(float(p[1]))
            if int(p[3]) == N: E = (float(p[1]), float(p[2]))
    if E is None: sys.exit(f"FAIL: {mem} 에 N={N} 의 E 줄이 없음")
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

def overlap(sel):
    ev = sorted([(a, 1) for a, b, s in sel] + [(b, -1) for a, b, s in sel])
    n = 0; prev = ev[0][0]; t1 = t2 = 0
    for t, d in ev:
        if n >= 1: t1 += t - prev
        if n >= 2: t2 += t - prev
        n += d; prev = t
    return t1, t2

print("kernel 이 동시에 실행된 시간  (시간 단위 ms, 이미지 1장당.  % 의 분모 = 측정 프로그램이 잰 구간 시간)")
print(f"{'비교군':12}{'구간 ms':>10}{'kernel 수':>10}{'실행 시간 합':>12}{'1개 이상 실행':>13}{'%':>7}{'2개 이상 실행':>13}{'%':>7}  stream별 kernel 실행 시간 비중")
for arg in sys.argv[1:]:
    g, spec = arg.split('=', 1); db, mem, N = spec.rsplit(':', 2); N = int(N)
    for f in (db, mem):
        if not os.path.isfile(f): print(f"{g:12}  (파일 없음: {f})"); break
    else:
        try: sel, secs = window(db, mem, N)
        except Exception as e: print(f"{g:12}  (기록을 읽지 못함: {type(e).__name__}: {e})"); continue
        if not sel: print(f"{g:12}  (구간 안에 kernel 없음)"); continue
        t1, t2 = overlap(sel); wall = secs * 1e3 / N; ksum = sum(b - a for a, b, s in sel) / 1e6 / N
        by = collections.Counter()
        for a, b, s in sel: by[s] += b - a
        tot = sum(by.values()) or 1
        st = ", ".join(f"stream {s}: {100 * v / tot:.1f}%" for s, v in by.most_common(4)) if None not in by else "(stream 번호 열 없음)"
        print(f"{g:12}{wall:10.2f}{len(sel) / N:10.1f}{ksum:12.2f}{t1 / 1e6 / N:13.2f}{100 * t1 / 1e6 / N / wall:7.2f}{t2 / 1e6 / N:13.2f}{100 * t2 / 1e6 / N / wall:7.2f}  {st}")
