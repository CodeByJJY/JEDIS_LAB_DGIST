"""ver03: CLIP 한 장 채점이 image-reward 1.1 / 1.2 (CLIPScore.score 없음) 에서도 돌게 고침.  나머지는 ver02 와 같다.
Accuracy 실험(run_fw_acc_ver01.sh)의 채점: 비교군마다 이미지 한 장씩 ImageReward 와 CLIP 점수를 구하고, A 와 짝지어 비교한다.
    ~/junyoung/infinity/venv_eval/bin/python score_groups_ver03.py <출력 폴더> "A=<폴더>" "B-1=<폴더>" ...      (첫 번째가 기준 A)
점수를 내는 함수는 Infinity 의 채점 코드(evaluation/image_reward/cal_imagereward.py)가 쓰는 것과 같다:
    ImageReward : RM.load("ImageReward-v1.0").score(prompt, 이미지들)
    CLIP        : RM.load_score("CLIP").inference_rank(prompt, 이미지들)
짝 = 같은 프롬프트의 k번째 장 (모든 비교군에서 seed 가 같다).  프롬프트마다 1장이면 모든 그림의 seed 가 SEED0 하나다.
'표준오차의 몇 배' = (비교군 평균 - A 평균) / (프롬프트별 평균 차이의 표준오차).  절댓값이 2 보다 작으면 차이가 있다고 말할 수 없다.
만드는 것 (<출력 폴더>/csv/):
  1_score_per_image.csv   이미지마다: 비교군, 프롬프트 번호, k, seed, ImageReward, CLIP, A 의 같은 장과의 픽셀 차이(0~255 평균)
  2_score_summary.csv     비교군마다: 평균 점수, A 와의 차이, 표준오차의 몇 배, A 와 완전히 같은 그림의 수
  3_score_per_prompt.csv  프롬프트마다: 비교군별 평균 ImageReward, CLIP
"""
import csv
import json
import os
import sys

import numpy as np
from PIL import Image


def main():
    out = sys.argv[1]
    seed0 = int(os.environ.get("SEED0", "0"))
    groups = [a.split("=", 1) for a in sys.argv[2:]]
    C = os.path.join(out, "csv")
    os.makedirs(C, exist_ok=True)
    import ImageReward as RM
    ir_model, clip_model = RM.load("ImageReward-v1.0"), RM.load_score("CLIP")
    metas = {g: json.load(open(os.path.join(d, "metadata.jsonl"))) for g, d in groups}
    ref = groups[0][0]
    S = {}                                                                    # 비교군 -> dict(ir, clip, pix, pid, k)
    for g, _ in groups:
        m = metas[g]
        assert len(m) == len(metas[ref]), f"{g}: 프롬프트 수가 {ref} 와 다르다"
        ir, cl, pix, pid, kk = [], [], [], [], []
        for i, x in enumerate(m):
            assert x["prompt"] == metas[ref][i]["prompt"], f"{g}: {i}번째 프롬프트가 {ref} 와 다르다"
            paths = x["gen_image_paths"]
            assert len(paths) == len(metas[ref][i]["gen_image_paths"]), f"{g}: {i}번째 프롬프트의 이미지 수가 {ref} 와 다르다"
            if len(paths) == 1:                                               # ver02: 프롬프트마다 1장일 때는 한 장짜리 함수를 쓴다
                ir.append(float(ir_model.score(x["prompt"], paths[0])))
                if hasattr(clip_model, "score"):                              # image-reward 1.3 이상에만 있는 한 장짜리 함수
                    c = clip_model.score(x["prompt"], paths[0])
                else:                                                         # ver03: 1.1 / 1.2 에는 없다 -> 여러 장짜리 함수에 1장만 넣는다 (같은 수식)
                    _, c = clip_model.inference_rank(x["prompt"], [paths[0]])
                cl.append(float(np.atleast_1d(np.asarray(c, dtype=np.float64))[0]))
            else:
                r = ir_model.score(x["prompt"], paths)
                ir += list(r) if isinstance(r, (list, tuple, np.ndarray)) else [r]
                _, c = clip_model.inference_rank(x["prompt"], paths)
                cl += list(np.atleast_1d(np.asarray(c, dtype=np.float64)))
            for k, (u, v) in enumerate(zip(paths, metas[ref][i]["gen_image_paths"])):
                a = np.asarray(Image.open(u).convert("RGB"), dtype=np.float32)
                b = np.asarray(Image.open(v).convert("RGB"), dtype=np.float32)
                pix.append(float(np.abs(a - b).mean()))
                pid.append(i)
                kk.append(k)
            if (i + 1) % 25 == 0:
                print(f"  {g}: {i + 1}/{len(m)} prompts", flush=True)
        S[g] = dict(ir=np.array(ir, dtype=np.float64), clip=np.array(cl), pix=np.array(pix), pid=np.array(pid), k=np.array(kk))
        print(f"{g}: ImageReward {S[g]['ir'].mean():.4f}  CLIP {S[g]['clip'].mean():.4f}  ({len(ir)} images)", flush=True)

    with open(os.path.join(C, "1_score_per_image.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "prompt_index", "k", "seed", "image_reward", "clip_score", f"pixel_diff_vs_{ref}(0-255 mean)"])
        for g, _ in groups:
            s = S[g]
            for j in range(len(s["ir"])):
                w.writerow([g, int(s["pid"][j]), int(s["k"][j]), seed0 + int(s["k"][j]), f"{s['ir'][j]:.6f}", f"{s['clip'][j]:.6f}", f"{s['pix'][j]:.4f}"])
    nP = len(metas[ref])
    with open(os.path.join(C, "3_score_per_prompt.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["prompt_index", "prompt"] + [f"{g}_image_reward" for g, _ in groups] + [f"{g}_clip" for g, _ in groups])
        for i in range(nP):
            w.writerow([i, metas[ref][i]["prompt"]] + [f"{S[g]['ir'][S[g]['pid'] == i].mean():.5f}" for g, _ in groups]
                       + [f"{S[g]['clip'][S[g]['pid'] == i].mean():.5f}" for g, _ in groups])

    def paired(g, base, key):
        d = S[g][key] - S[base][key]
        dp = np.array([d[S[g]["pid"] == i].mean() for i in range(nP)])        # 같은 프롬프트의 그림들은 서로 닮아서 프롬프트 단위로 본다
        se = dp.std(ddof=1) / np.sqrt(nP)
        return d.mean(), se, (d.mean() / se if se > 0 else 0.0)

    pairs = [(g, ref) for g, _ in groups[1:]]
    for g, base in (("B-3", "B-1"), ("B-4", "B-2")):                          # Glue Kernel 하나만 다른 짝
        if g in S and base in S:
            pairs.append((g, base))
    lines, rows = [], []
    for g, _ in groups:
        rows.append([g, "", f"{S[g]['ir'].mean():.4f}", f"{S[g]['clip'].mean():.4f}", "", "", "", "", "", "", ""])
    for g, base in pairs:
        di, sei, zi = paired(g, base, "ir")
        dc, sec, zc = paired(g, base, "clip")
        if base == ref:
            pix = S[g]["pix"]
        else:
            pix = np.array([float(np.abs(np.asarray(Image.open(u).convert("RGB"), dtype=np.float32)
                                         - np.asarray(Image.open(v).convert("RGB"), dtype=np.float32)).mean())
                            for x, y in zip(metas[g], metas[base]) for u, v in zip(x["gen_image_paths"], y["gen_image_paths"])])
        rows.append([g, base, f"{S[g]['ir'].mean():.4f}", f"{S[g]['clip'].mean():.4f}", f"{di:+.4f}", f"{sei:.4f}", f"{zi:+.2f}",
                     f"{dc:+.4f}", f"{sec:.4f}", f"{zc:+.2f}", f"{int((pix == 0).sum())}/{len(pix)}"])
        lines.append(f"{g} - {base}: ImageReward {di:+.4f} (표준오차의 {zi:+.2f}배), CLIP {dc:+.4f} (표준오차의 {zc:+.2f}배), "
                     f"{base} 와 완전히 같은 그림 {int((pix == 0).sum())}/{len(pix)}")
    with open(os.path.join(C, "2_score_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "compared_with", "image_reward_mean", "clip_mean", "image_reward_diff", "image_reward_diff_SE(by prompt)",
                    "image_reward_diff/SE", "clip_diff", "clip_diff_SE(by prompt)", "clip_diff/SE", "identical_images"])
        w.writerows(rows)
    with open(os.path.join(out, "SUMMARY.txt"), "w") as f:
        f.write("평균 (ImageReward / CLIP): " + ",  ".join(f"{g} {S[g]['ir'].mean():.4f} / {S[g]['clip'].mean():.4f}" for g, _ in groups) + "\n")
        f.write("\n".join(lines) + "\n(표준오차의 2배 안쪽이면 차이가 있다고 말할 수 없음)\n")
    print(open(os.path.join(out, "SUMMARY.txt")).read())


if __name__ == "__main__":
    main()
