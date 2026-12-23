"""asyn_report_ver03.py : run_asyn_ver03.sh 의 결과를 표로 정리한다 (GPU 를 쓰지 않음).
    python3 asyn_report_ver03.py <결과 폴더> [<d11 결과 폴더 = 이번 실행에 A 의 값이 없을 때만 읽는 곳>]
A 의 Throughput 은 이번 실행의 tp/A/run.log 에서 읽는다 (같은 밤, 같은 GPU).  없는 N 만 12/13 d11_ver01 의 값(GPU 0번)으로 채우고 그 N 에 * 를 붙인다.
ver03: 비교군이 PIPE10 / PIPE10-TA / PIPE11 로 바뀌었다.  (1-1) pipeline 통계와 (1-2) 표(TA)의 계산 과정을 덧붙인다.
(1) Throughput: 비교군마다 run.log 의 'N=<n> ... <x> img/s ... peak <y> GiB' 줄을 읽는다.
(2) Accuracy  : csv/1_score_per_image.csv 를 읽어 같은 프롬프트끼리 뺀다.  표준오차 = 프롬프트별 차이의 표준편차(ddof=1) ÷ sqrt(프롬프트 수).
(3) kernel 이 같이 돈 시간, (4) 이미지 1장당 Usage: usage/ 의 표를 그대로 붙인다.
"""
import csv, math, os, re, sys

GROUPS = ("D1-1", "PIPE10", "PIPE10-TA", "PIPE11")

A_1213 = {1: 0.3093, 2: 0.3094, 4: 0.3078, 8: 0.3070, 16: 0.3069, 32: 0.3070, 64: 0.3066, 128: 0.3066}   # 12/13 d11_ver01 summary.txt 의 A (GPU 0번)
PAT = re.compile(r"^N=(\d+)\s.*?([0-9.]+) img/s(?:.*?peak\s+([0-9.]+) GiB)?")

def read_tp(path):
    out = {}
    if os.path.isfile(path):
        for l in open(path, errors="replace"):
            m = PAT.match(l)
            if m: out[int(m.group(1))] = (float(m.group(2)), m.group(3))
    return out

def main():
    R = sys.argv[1]; D11 = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] else ""
    order = [g for g in GROUPS if os.path.isdir(os.path.join(R, "tp", g))]
    tp = {g: read_tp(os.path.join(R, "tp", g, "run.log")) for g in order}
    a_now = read_tp(os.path.join(R, "tp", "A", "run.log"))                    # 이번 실행에서 잰 A
    a_old = {n: v[0] for n, v in read_tp(os.path.join(D11, "tp", "A", "run.log")).items()} if D11 else {}
    a_old = a_old or A_1213
    ns = sorted({n for g in order for n in tp[g]} | set(a_now))
    a = {n: (a_now[n][0] if n in a_now else a_old.get(n)) for n in ns}
    star = lambda n: "" if n in a_now else "*"
    print("asyn_ver03: 순위가 있는 3단 pipeline (pfwx.launch --pipe --tiers).  기준 = A (원본 코드, B=1)")
    print()
    print("(1) Throughput [img/s] = N ÷ (요청 N개가 모두 쌓여 있는 때부터 N장 디코딩이 끝날 때까지의 초).  nsys 없이 잰 값.  모든 비교군을 이번 실행에서 같은 GPU 로 잼")
    if any(n not in a_now for n in ns):
        print("    * = 이번 실행에 A 의 값이 없는 N.  12/13 d11_ver01 의 A 값을 대신 썼다 (그 값도 없으면 -)")
    print("| N | A | " + " | ".join(order) + " |")
    print("|---|---|" + "---|" * len(order))
    for n in ns:
        print(f"| {n} | " + (f"{a[n]:.4f}{star(n)}" if a[n] else "-") + " | " + " | ".join(f"{tp[g][n][0]:.4f}" if n in tp[g] else "-" for g in order) + " |")
    print()
    print("    A 대비 배수 = 비교군의 Throughput ÷ A 의 Throughput (같은 N 끼리).  괄호 = 같은 N 의 D1-1 대비")
    print("| N | " + " | ".join(f"{g} ÷ A" for g in order) + " |")
    print("|---|" + "---|" * len(order))
    for n in ns:
        cells = []
        for g in order:
            if n not in tp[g] or not a[n]: cells.append("-"); continue
            s = f"{tp[g][n][0] / a[n]:.3f}{star(n)}"
            if g != "D1-1" and n in tp.get("D1-1", {}): s += f" ({tp[g][n][0] / tp['D1-1'][n][0]:.3f})"
            cells.append(s)
        print(f"| {n} | " + " | ".join(cells) + " |")
    print()
    print("    VRAM 최대 [GiB] (PyTorch 가 잡은 tensor 합의 최댓값)")
    allg = (["A"] if a_now else []) + order; tpa = dict(tp, A=a_now)
    print("| N | " + " | ".join(allg) + " |")
    print("|---|" + "---|" * len(allg))
    for n in ns:
        print(f"| {n} | " + " | ".join((tpa[g][n][1] or "-") if n in tpa[g] else "-" for g in allg) + " |")
    for g in allg:
        if not all(n in tpa[g] for n in ns):
            print(f"    주의: {g} 는 N={','.join(str(n) for n in ns if n not in tpa[g])} 의 값이 없다 (실패).  {R}/tp/{g}/run.log 의 끝을 볼 것")
    print()
    print("(1-1) pipeline 통계 (Throughput 실행 전체의 합.  각 비교군 run.log 의 [pfwx] 줄 그대로)")
    print("      early / mid / main = 그 차선이 계산한 횟수 (1회 = 요청 1개 또는 묶음 1개의 scale 1개).  early_pause = early 묶음이 block 사이에서 멈춘 횟수,")
    print("      early_nested = 멈춘 동안 더 가벼운 묶음을 먼저 계산한 횟수, mid_pause = mid 차선이 block 사이에서 기다린 횟수,")
    print("      max_on_gpu = GPU 에 동시에 올라와 있던 요청 수의 최댓값, moves = KV 공간을 옮긴 횟수")
    for g in order:
        if not g.startswith("PIPE"): continue
        lines = [l.rstrip("\n") for l in open(os.path.join(R, "tp", g, "run.log"), errors="replace") if l.startswith("[pfwx]")]
        seen = []
        for l in lines:
            if l not in seen: seen.append(l)
        print(f"  [{g}]")
        for l in seen: print("    " + l)
    print()
    print("(1-2) PIPE10-TA 의 표가 나온 계산.  규칙 [준영 제안]: (전체) - (지금 쓰는 양) 안에 들어가는 연산만 얹는다.  양의 단위로 Tensor Active 를 썼다 [Claude 보완]")
    print("      표 = " + os.environ.get("TA", "(환경 변수 TA 없음)") + "     (key:mid_max:rows.  key = 지금 가장 무거운 늦은 연산)")
    print("      쓴 측정값 (12/13 d11_ver01, GPU 0번, nsys):")
    print("        늦은 연산의 Tensor Active [%] (D1-1 의 step 표): S9 69.8, S10 74.0, S11 75.6.  S12 는 VAE 를 뺀 값 74.5 [계산: (65.2 x 1186.21 - 21.9 x 209.63) / (1186.21 - 209.63)].  VAE 21.9 (A 의 scale 표)")
    print("        이른 scale 을 혼자 돌릴 때의 Tensor Active [%] (A 의 scale 표, 줄 수 = 토큰 수 x 2): S2 32줄 4.1, S3 72줄 13.9, S4 128줄 11.1, S5 288줄 31.2, S6 512줄 43.3")
    print("      계산: main 이 S11 이면 남는 양 = 100 - 75.6 = 24.4 -> mid(S9 69.8) 는 못 얹음(mid_max 8), early 는 128줄(11.1)까지.  S12 도 같다 (100 - 74.5 = 25.5)")
    print("            main 이 VAE 이면 남는 양 = 100 - 21.9 = 78.1 -> mid 는 S10(74.0)까지.  그 옆의 early 는 100 - 21.9 - 74.0 = 4.1 -> 32줄(4.1)")
    print("            main 이 쉬고 mid 가 S9 / S10 이면 남는 양 = 30.2 / 26.0 -> early 는 128줄까지")
    print("      주의: Tensor Active 는 서로 더해지는 양이라는 보장이 없다.  이 표가 맞는지는 PIPE10(표 없음) 과 PIPE10-TA 의 Throughput 을 비교해서 본다.")
    print()
    f = os.path.join(R, "acc", "csv", "1_score_per_image.csv")
    print("(2) Accuracy (ImageReward / CLIP, 같은 프롬프트, seed 0).  A, B-4, D1-1 의 그림은 12/13 acc100_ver01 에서 만든 것")
    if os.path.isfile(f):
        G, od = {}, []
        for r in csv.DictReader(open(f)):
            g = r["group"]
            if g not in G: G[g] = {}; od.append(g)
            G[g][int(r["prompt_index"])] = (float(r["image_reward"]), float(r["clip_score"]))
        mean = lambda xs: sum(xs) / len(xs)
        print("| 비교군 | 그림 수 | ImageReward | CLIP |")
        print("|---|---|---|---|")
        for g in od: print(f"| {g} | {len(G[g])} | {mean([v[0] for v in G[g].values()]):.4f} | {mean([v[1] for v in G[g].values()]):.4f} |")
        print()
        print("    짝 비교 (앞 - 뒤, 같은 프롬프트끼리).  '차이 ÷ 표준오차' 의 절댓값이 2 보다 작으면 차이가 있다고 말할 수 없다")
        print("| 비교 | ImageReward 차이 | 표준오차 | 차이 ÷ 표준오차 | 낮아진 프롬프트 | CLIP 차이 | 표준오차 | 차이 ÷ 표준오차 |")
        print("|---|---|---|---|---|---|---|---|")
        pairs = [(g, od[0]) for g in od[1:]] + [(g, "D1-1") for g in od if g.startswith("PIPE") and "D1-1" in G]
        for x, y in pairs:
            ids = sorted(set(G[x]) & set(G[y])); out = []
            for k in (0, 1):
                d = [G[x][i][k] - G[y][i][k] for i in ids]; m = mean(d)
                se = math.sqrt(sum((v - m) ** 2 for v in d) / (len(d) - 1)) / math.sqrt(len(d)) if len(d) > 1 else 0.0
                out.append((m, se, m / se if se > 0 else 0.0, sum(1 for v in d if v < 0)))
            (mi, si, zi, ni), (mc, sc, zc, _) = out
            print(f"| {x} - {y} | {mi:+.4f} | {si:.4f} | {zi:+.2f} | {ni}/{len(ids)} | {mc:+.4f} | {sc:.4f} | {zc:+.2f} |")
    else:
        print(f"  (결과 없음: {f})")
    print()
    for title, fn, keep in (("(3) kernel 이 같이 돈 시간 (nsys, 이미지 8장)", "overlap.txt", None), ("(3-1) 자세히", "overlap_detail.txt", None),
                            ("(4) 이미지 1장당 Usage (nsys, 비교군마다 '== 전체' 줄)", "summary.txt", re.compile(r"^\[|^  kernel  |== 전체|\(kernel 없음\)"))):
        p = os.path.join(R, "usage", fn)
        print(title)
        if os.path.isfile(p):
            for l in open(p, errors="replace"):
                if keep is None or keep.search(l): print(l.rstrip("\n"))
        else:
            print(f"  (결과 없음: {p})")
        print()

if __name__ == "__main__":
    main()
