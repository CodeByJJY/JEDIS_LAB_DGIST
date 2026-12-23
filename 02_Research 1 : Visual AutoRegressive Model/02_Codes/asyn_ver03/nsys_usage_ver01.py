# nsys_usage_ver01.py : 이미 저장된 nsys 기록(sqlite)에서 "kernel별 Latency + Usage 표"를 만든다.  GPU를 쓰지 않는다.
# 사용: python3 nsys_usage_ver01.py 결과폴더  "A=nvtx:<sqlite>"  "B-4=memlog:<sqlite>:<mem.log>:<N>"
#   nvtx   : 첫 imgN NVTX 구간 = 이미지 1장.  그 안의 S0~S12, VAE 구간으로 scale별 표도 만든다.
#   memlog : mem.log 의 'E,<끝 시각>,<걸린 초>,<N>' 구간 = 이미지 N장 (표의 값은 N 으로 나눈 "1장당").
#            mem.log 의 'P,<시작>,<끝>,<S12+S3...>' 줄(step마다 1줄)이 있으면 step별 표도 만든다.  'S' 줄은 VRAM.
# 만드는 파일(결과폴더): kernel_<이름>.csv, scale_<이름>.csv, scale_kernel_<이름>.csv, step_<이름>.csv, calls_<이름>.csv, timeline_<이름>.csv
import sqlite3, sys, csv, os, bisect, collections, re, statistics

MAIN = ['SMs Active', 'SM Issue', 'Tensor Active', 'DRAM Read Bandwidth', 'DRAM Write Bandwidth']   # 화면 표에 찍는 지표. 나머지 지표도 CSV에는 전부 들어간다
NOK = '(kernel 없음)'
outdir = sys.argv[1]; os.makedirs(outdir, exist_ok=True)

def window(spec):
    """기록 파일에서 '이미지 1장(또는 N장)을 만든 구간'을 찾는다. nsys_cmp_ver01.py 와 같은 방법."""
    kind, rest = spec.split(':', 1)
    if kind == 'nvtx': db, mem, N = rest, None, 1
    else: db, mem, N = rest.split(':'); N = int(N)
    for f in (db, mem):
        if f and not os.path.isfile(f): sys.exit(f"FAIL: 파일 없음: {f}")
    c = sqlite3.connect(db)
    kc = {r[1] for r in c.execute("pragma table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}
    opt = lambda expr, need: expr if all(n in kc for n in need) else 'NULL'      # 열이 없는 nsys 버전이면 빈칸으로 둔다
    q = ("select r.start, k.start, k.end, s.value, "
         + opt('k.gridX * k.gridY * k.gridZ', ('gridX', 'gridY', 'gridZ')) + ", " + opt('k.blockX * k.blockY * k.blockZ', ('blockX', 'blockY', 'blockZ')) + ", "
         + opt('k.staticSharedMemory + k.dynamicSharedMemory', ('staticSharedMemory', 'dynamicSharedMemory')) + ", " + opt('k.registersPerThread', ('registersPerThread',))
         + " from CUPTI_ACTIVITY_KIND_KERNEL k join CUPTI_ACTIVITY_KIND_RUNTIME r on k.correlationId = r.correlationId join StringIds s on k.shortName = s.id")
    ks = sorted(c.execute(q))
    if not ks: sys.exit(f"FAIL: {db} 에 kernel 기록이 없음")
    parts, steps, vram, off = [], [], [], None
    if kind == 'nvtx':
        cols = [r[1] for r in c.execute("pragma table_info(NVTX_EVENTS)")]
        qn = ("select e.start, e.end, coalesce(e.text, s.value) from NVTX_EVENTS e left join StringIds s on e.textId = s.id"
              if 'textId' in cols else "select start, end, text from NVTX_EVENTS")
        rng = sorted(r for r in c.execute(qn) if r[1] is not None and r[2])
        im = [r for r in rng if r[2].startswith('img')]
        if not im: sys.exit(f"FAIL: {db} 에 img NVTX 구간이 없음")
        w0, w1 = im[0][0], im[0][1]; how = f"NVTX {im[0][2]}"
        parts = [r for r in rng if w0 <= r[0] and r[1] <= w1 and (re.fullmatch(r'S\d+', r[2]) or r[2] == 'VAE')]
    else:
        T = E = None; S, P, Es = [], [], []
        for l in open(mem):
            p = l.strip().split(',')
            if p[0] == 'T': T = (float(p[1]), float(p[2]))
            elif p[0] == 'E': Es.append(float(p[1])); E = (float(p[1]), float(p[2])) if int(p[3]) == N else E
            elif p[0] == 'S': S.append((float(p[1]), int(p[2]), int(p[3])))
            elif p[0] == 'P': P.append((float(p[1]), float(p[2]), p[3]))
        if E is None: sys.exit(f"FAIL: {mem} 에 N={N} 의 E 줄이 없음")
        off = max(k[2] for k in ks) - max(Es) * 1e9; how = "마지막 kernel 끝 = 마지막 측정 끝"      # mem.log 시각(초) x 1e9 + off = nsys 시각(ns)
        tabs = {r[0] for r in c.execute("select name from sqlite_master where type='table'")}
        if T and 'TARGET_INFO_SESSION_START_TIME' in tabs:
            try:
                st = c.execute("select utcEpochNs from TARGET_INFO_SESSION_START_TIME").fetchone()[0]
                off_a = (T[1] - T[0]) * 1e9 - st
                if abs(off_a - off) < 2e8: how = f"시계로 맞춤 (다른 방법과의 차이 {abs(off_a - off) / 1e6:.1f} ms)"; off = off_a
            except Exception: pass
        w1 = E[0] * 1e9 + off; w0 = w1 - E[1] * 1e9
        steps = [(a * 1e9 + off, b * 1e9 + off, lab) for a, b, lab in P if w0 <= a * 1e9 + off and b * 1e9 + off <= w1 + 1e6]
        vram = [(t * 1e9 + off, a, r) for t, a, r in S]
    launch = [k[0] for k in ks]
    sel = sorted(k[1:] for k in ks[bisect.bisect_left(launch, w0):bisect.bisect_right(launch, w1)])      # (시작, 끝, 이름, block 수, thread/block, shared memory, register)
    if not sel: sys.exit(f"FAIL: {spec}: 구간 안에 kernel 이 없음")
    if parts:                                                                     # scale 구간 = 그 NVTX 구간에서 보낸 kernel 의 첫 시작 ~ 마지막 끝
        pw = []
        for s, e, name in parts:
            kk = [k for k in ks[bisect.bisect_left(launch, s):bisect.bisect_right(launch, e)]]
            if kk: pw.append((min(k[1] for k in kk), max(k[2] for k in kk), name))
        steps_or_parts = sorted(pw)
    else: steps_or_parts = sorted(steps)
    return c, sel, N, how, steps_or_parts, vram

def avg(v): return sum(v) / len(v) if v else float('nan')
def fmt(x, w=7, d=1): return f"{x:{w}.{d}f}" if x == x else ' ' * (w - 1) + '-'

for arg in sys.argv[2:]:
    g, spec = arg.split('=', 1)
    c, sel, N, how, segs, vram = window(spec)
    names = dict(c.execute("select metricId, metricName from TARGET_INFO_GPU_METRICS group by metricId"))
    mids = sorted(names, key=lambda i: names[i]); mcol = [names[i] for i in mids]; mpos = {i: n for n, i in enumerate(mids)}
    main = [min(c_, key=lambda n: len(mcol[n])) for c_ in ([n for n, m in enumerate(mcol) if key.lower() in m.lower()] for key in MAIN) if c_]
    short = lambda m: re.sub(r'\s*[\[(].*$', '', m).replace('Bandwidth', 'BW')[:13]                 # 'DRAM Read Bandwidth [%]' -> 'DRAM Read BW'
    g0, g1 = sel[0][0], max(k[1] for k in sel)
    kst = [k[0] for k in sel]; sst = [s[0] for s in segs]
    # 1) 샘플(0.1 ms마다 1줄)을 시각별로 모으고, 그 시각에 돌던 kernel 과 scale(step) 을 붙인다
    rows = collections.OrderedDict()
    for t, i, v in c.execute("select timestamp, metricId, value from GPU_METRICS where timestamp between ? and ? order by timestamp", (g0, g1)):
        if i in mpos: rows.setdefault(t, [None] * len(mids))[mpos[i]] = v
    def kidx(t):
        j = bisect.bisect_right(kst, t) - 1
        return j if j >= 0 and sel[j][1] >= t else -1
    def sidx(t):
        j = bisect.bisect_right(sst, t) - 1
        return j if j >= 0 and segs[j][1] >= t else -1
    M = len(mids)
    def acc(): return [[0.0] * M, [0] * M]
    def add(a, vals):
        for n, v in enumerate(vals):
            if v is not None: a[0][n] += v; a[1][n] += 1
    def means(a): return [a[0][n] / a[1][n] if a[1][n] else float('nan') for n in range(M)]
    by_k, by_s, by_sk, by_call, allacc = collections.defaultdict(acc), collections.defaultdict(acc), collections.defaultdict(acc), collections.defaultdict(acc), acc()
    outacc = acc()
    vt = [x[0] for x in vram]
    with open(os.path.join(outdir, f'timeline_{g}.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['t_ms', 'kernel', 'scale_or_step'] + mcol + (['VRAM_allocated_GiB', 'VRAM_reserved_GiB'] if vram else []))
        for t, vals in rows.items():
            j, s = kidx(t), sidx(t); kn = sel[j][2] if j >= 0 else NOK; sn = segs[s][2] if s >= 0 else ''
            add(by_k[kn], vals); add(allacc, vals)
            if j >= 0: add(by_call[j], vals)
            if s >= 0: add(by_s[s], vals); add(by_sk[(segs[s][2], kn)], vals)
            else: add(outacc, vals)
            ex = []
            if vram:
                q = bisect.bisect_right(vt, t) - 1; ex = [f"{vram[q][1] / 2**30:.3f}", f"{vram[q][2] / 2**30:.3f}"] if q >= 0 else ['', '']
            w.writerow([f"{(t - g0) / 1e6:.2f}", kn, sn] + ['' if v is None else v for v in vals] + ex)
    # 2) kernel 별: 호출 수, 1회 시간, 합계 시간, 실행 설정(block 수, thread 수, shared memory), 지표 평균
    K = collections.defaultdict(lambda: dict(ns=0.0, n=0, blocks=[], thr=[], smem=[], reg=[]))
    for a, b, n, bl, th, sm, rg in sel:
        d = K[n]; d['ns'] += b - a; d['n'] += 1
        for key, v in (('blocks', bl), ('thr', th), ('smem', sm), ('reg', rg)):
            if v is not None: d[key].append(v)
    wall = (g1 - g0) / 1e6 / N; ksum = sum(d['ns'] for d in K.values()) / 1e6 / N
    med = lambda v: statistics.median(v) if v else float('nan')
    hdr = ['kernel', 'calls_per_img', 'ms_per_call', 'ms_per_img', 'time_share_pct', 'blocks_median', 'threads_per_block', 'shared_mem_bytes_per_block_max', 'registers_per_thread_max', 'samples'] + mcol
    out = []
    for n, d in sorted(K.items(), key=lambda x: -x[1]['ns']):
        m = means(by_k[n]); ms = d['ns'] / 1e6
        out.append([n, round(d['n'] / N, 1), round(ms / d['n'], 4), round(ms / N, 2), round(100 * ms / N / wall, 2), med(d['blocks']), med(d['thr']), max(d['smem']) if d['smem'] else '', max(d['reg']) if d['reg'] else '', max(by_k[n][1])] + [round(x, 2) for x in m])
    mi = means(by_k[NOK]); ma = means(allacc)
    out.append([NOK, '', '', round(wall - ksum, 2), round(100 * (wall - ksum) / wall, 2), '', '', '', '', max(by_k[NOK][1])] + [round(x, 2) for x in mi])
    out.append(['== 전체 (첫 kernel 시작 ~ 마지막 kernel 끝)', round(len(sel) / N, 1), '', round(wall, 2), 100.0, '', '', '', '', max(allacc[1])] + [round(x, 2) for x in ma])
    with open(os.path.join(outdir, f'kernel_{g}.csv'), 'w', newline='') as f: w = csv.writer(f); w.writerow(hdr); w.writerows(out)
    print(f"\n{'=' * 150}\n[{g}] 이미지 {N}장을 만든 구간 (구간 찾은 방법: {how}).  아래 시간은 모두 이미지 1장당.")
    print(f"  기록에 들어 있는 지표 {M}개: " + "; ".join(mcol))
    mh = "".join(f"{short(mcol[n]):>14}" for n in main)
    print(f"\n  (1) kernel별.  시간 단위 ms, 지표 단위 %(그 kernel이 돌던 0.1 ms 샘플들의 평균), smem = block 1개가 잡은 shared memory(KB)")
    print(f"  {'kernel':34}{'호출 수':>8}{'1회 ms':>9}{'합계 ms':>9}{'비중 %':>7}{mh}{'block 수':>9}{'thr/blk':>8}{'smem KB':>8}")
    for r in out[:18] if len(out) > 20 else out[:-2]:
        print(f"  {r[0][:34]:34}{r[1]:8.1f}{r[2]:9.4f}{r[3]:9.2f}{r[4]:7.2f}" + "".join(fmt(r[10 + n], 14) for n in main)
              + f"{fmt(r[5], 9, 0)}{fmt(r[6], 8, 0)}{fmt(r[7] / 1024 if r[7] != '' else float('nan'), 8, 1)}")
    for r in out[-2:]:
        print(f"  {r[0][:34]:34}{(f'{r[1]:8.1f}' if r[1] != '' else ' ' * 8)}{'':9}{r[3]:9.2f}{r[4]:7.2f}" + "".join(fmt(r[10 + n], 14) for n in main))
    # 3) scale 별(nvtx) 또는 step 별(memlog)
    if segs:
        kind = 'scale' if not vram else 'step'
        S = collections.defaultdict(lambda: dict(wall=0.0, k=0.0, n=0, a=acc(), vmax=0)); SK = collections.defaultdict(lambda: dict(ns=0.0, n=0))
        lead = lambda lab: lab.split('+')[0]                                      # step 이름 'S12+S9+S3' -> 그 step에서 가장 큰 scale 'S12'
        srows = []
        for s, (a, b, lab) in enumerate(segs):
            kk = sel[bisect.bisect_left(kst, a):bisect.bisect_right(kst, b)]; kms = sum(k[1] - k[0] for k in kk) / 1e6
            vv = vram[bisect.bisect_left(vt, a):bisect.bisect_right(vt, b)] or vram[max(bisect.bisect_right(vt, b) - 1, 0):bisect.bisect_right(vt, b)]
            vm = max((x[1] for x in vv), default=0)
            srows.append([lab, round((a - g0) / 1e6, 2), round((b - a) / 1e6, 3), round(kms, 3), len(kk), round(vm / 2**30, 3) if vram else ''] + [round(x, 2) for x in means(by_s[s])])
            d = S[lead(lab)]; d['wall'] += (b - a) / 1e6; d['k'] += kms; d['n'] += 1; d['vmax'] = max(d['vmax'], vm)
            for n in range(M): d['a'][0][n] += by_s[s][0][n]; d['a'][1][n] += by_s[s][1][n]
            for k in kk: e = SK[(lead(lab), k[2])]; e['ns'] += k[1] - k[0]; e['n'] += 1
        with open(os.path.join(outdir, f'{kind}_{g}.csv'), 'w', newline='') as f:
            w = csv.writer(f); w.writerow([kind, 'start_ms', 'wall_ms', 'kernel_sum_ms', 'kernel_calls', 'VRAM_allocated_max_GiB'] + mcol); w.writerows(srows)
        with open(os.path.join(outdir, f'{kind}_kernel_{g}.csv'), 'w', newline='') as f:
            w = csv.writer(f); w.writerow([kind if kind == 'scale' else 'largest_scale_in_step', 'kernel', 'calls_per_img', 'ms_per_call', 'ms_per_img'])
            for (lab, n), e in sorted(SK.items(), key=lambda x: (x[0][0], -x[1]['ns'])): w.writerow([lab, n, round(e['n'] / N, 1), round(e['ns'] / 1e6 / e['n'], 4), round(e['ns'] / 1e6 / N, 2)])
        title = "scale별" if kind == 'scale' else "step별 (step = 엔진이 요청 여러 개를 한 번에 계산하는 1회. 그 step에 든 가장 큰 scale로 묶음)"
        print(f"\n  (2) {title}.  시간 단위 ms(1장당), 지표 단위 %" + (", VRAM 단위 GiB(그 구간의 최대 allocated)" if vram else ""))
        print(f"  {kind:8}{'횟수':>6}{'구간 ms':>10}{'kernel 합':>10}{'kernel 없음':>10}{mh}" + (f"{'VRAM':>8}" if vram else ""))
        order = sorted(S, key=lambda x: int(x[1:]) if re.fullmatch(r'S\d+', x) else 99)
        for lab in order:
            d = S[lab]; m = means(d['a'])
            print(f"  {lab:8}{d['n'] / N:6.1f}{d['wall'] / N:10.2f}{d['k'] / N:10.2f}{(d['wall'] - d['k']) / N:10.2f}" + "".join(fmt(m[n], 14) for n in main) + (f"{d['vmax'] / 2**30:8.2f}" if vram else ""))
        sw = sum(d['wall'] for d in S.values()) / N; sk = sum(d['k'] for d in S.values()) / N; m = means(outacc)
        print(f"  {'그 밖':7}{'':6}{wall - sw:10.2f}{ksum - sk:10.2f}{(wall - sw) - (ksum - sk):10.2f}" + "".join(fmt(m[n], 14) for n in main) + f"   <- 위 {kind}들에 들지 않은 시간 (VAE 등)")
    # 4) kernel 호출 하나하나
    with open(os.path.join(outdir, f'calls_{g}.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['start_ms', 'dur_ms', 'kernel', 'scale_or_step', 'blocks', 'threads_per_block', 'shared_mem_bytes_per_block', 'registers_per_thread', 'samples'] + mcol)
        for j, (a, b, n, bl, th, sm, rg) in enumerate(sel):
            s = sidx(a); m = means(by_call[j]) if j in by_call else [float('nan')] * M
            w.writerow([f"{(a - g0) / 1e6:.3f}", f"{(b - a) / 1e6:.4f}", n, segs[s][2] if s >= 0 else '', bl, th, sm, rg, max(by_call[j][1]) if j in by_call else 0] + ['' if x != x else round(x, 2) for x in m])
    print(f"\n  -> {outdir}/ 에 kernel_{g}.csv (kernel 전부 x 지표 전부), calls_{g}.csv (kernel 호출 {len(sel)}개 하나하나), timeline_{g}.csv (0.1 ms마다 1줄)"
          + (f", {kind}_{g}.csv, {kind}_kernel_{g}.csv" if segs else ""))
print("\n읽는 법: 지표 값은 GPU 전체(SM 110개)의 평균이다. 0.1 ms보다 짧은 kernel은 샘플이 0~1개라서 값이 비거나 옆 kernel 값이 섞인다 (kernel_*.csv 의 samples 열 = 평균에 쓴 샘플 수).")
