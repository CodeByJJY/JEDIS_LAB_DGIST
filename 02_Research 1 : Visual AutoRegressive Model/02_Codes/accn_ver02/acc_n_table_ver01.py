"""score_groups_ver03 의 2_score_summary.csv 를 N x 비교군 표로 바꾼다.   python acc_n_table_ver01.py <채점 폴더>"""
import csv
import os
import re
import sys

rows = list(csv.DictReader(open(os.path.join(sys.argv[1], "csv", "2_score_summary.csv"))))
A = next(r for r in rows if r["group"] == "A" and not r["compared_with"])
D = {}
for r in rows:
    m = re.match(r"(B-\d)_N(\d+)$", r["group"])
    if m and r["compared_with"] == "A":
        D[(m.group(1), int(m.group(2)))] = r
gs = sorted({g for g, _ in D}); ns = sorted({n for _, n in D})
L = [f"A (원본 1장씩, N 과 관계없음): ImageReward {float(A['image_reward_mean']):.4f}, CLIP {float(A['clip_mean']):.4f}", "",
     "ImageReward 평균 (A 와의 차이, 표준오차의 몇 배) / A 와 완전히 같은 그림 수.  표준오차의 2배 안쪽이면 A 와 다르다고 말할 수 없음", "",
     "| N | " + " | ".join(gs) + " |", "|---:|" + "---|" * len(gs)]
for n in ns:
    c = []
    for g in gs:
        r = D.get((g, n))
        c.append("" if not r else f"{float(r['image_reward_mean']):.4f} ({float(r['image_reward_diff']):+.4f}, {float(r['image_reward_diff/SE']):+.2f}배) / {r['identical_images']}")
    L.append(f"| {n} | " + " | ".join(c) + " |")
L += ["", "CLIP 평균 (A 와의 차이, 표준오차의 몇 배)", "", "| N | " + " | ".join(gs) + " |", "|---:|" + "---|" * len(gs)]
for n in ns:
    c = []
    for g in gs:
        r = D.get((g, n))
        c.append("" if not r else f"{float(r['clip_mean']):.4f} ({float(r['clip_diff']):+.4f}, {float(r['clip_diff/SE']):+.2f}배)")
    L.append(f"| {n} | " + " | ".join(c) + " |")
open(os.path.join(sys.argv[1], "TABLE.txt"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
