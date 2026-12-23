"""servkv_ver04 보조 도구 (servkv_ver03 의 tools_ver03 에서 표의 마지막 열을 "다시 계산한 앞 scale token 수" 로 바꿈).
  make_model <폴더> : SGLang 이 읽을 config.json (가중치 없음, load_format=dummy).  KV pool 크기를 정하는 값은 Infinity-8B 그대로.
  cmp <A 이미지> <SGLang 이미지> : 두 그림이 같은지 (같은 픽셀 비율, 평균 절대 차이)
  summary <ROOT> : A 와 SGLang-KV 의 Throughput 표
"""
import json
import os
import sys


def _run_infinity():
    """원본 tools/run_infinity.py 를 파일 경로로 읽는다 (다른 'tools' 패키지와 섞이지 않게).  작업 폴더 = 원본 Infinity 폴더."""
    import importlib.util, sys as _s
    if "run_infinity" in _s.modules:
        return _s.modules["run_infinity"]
    spec = importlib.util.spec_from_file_location("run_infinity", os.path.join(os.getcwd(), "tools", "run_infinity.py"))
    mod = importlib.util.module_from_spec(spec); _s.modules["run_infinity"] = mod; spec.loader.exec_module(mod)
    return mod

def make_model(d):
    from infinity.utils.dynamic_resolution import dynamic_resolution_h_w
    import shlex, argparse
    add_common_arguments = _run_infinity().add_common_arguments
    p = argparse.ArgumentParser(); add_common_arguments(p)
    args = p.parse_args(shlex.split(os.environ["INF_ARGS"]))
    assert args.model_type == "infinity_8b"
    sched = dynamic_resolution_h_w[args.h_div_w_template][args.pn]['scales']
    cum = [0]
    for _, h, w in sched:
        cum.append(cum[-1] + h * w)
    os.makedirs(d, exist_ok=True)
    cfg = {
        "architectures": ["InfinityKVForCausalLM"], "model_type": "llama",
        # Infinity-8B: depth 40, embed_dim 3584, num_heads 28 (tools/run_infinity.py load_transformer).  head_dim = 128
        "hidden_size": 3584, "num_hidden_layers": 40, "num_attention_heads": 28, "num_key_value_heads": 28, "head_dim": 128,
        "intermediate_size": 14336, "vocab_size": 65536, "max_position_embeddings": 16384, "rms_norm_eps": 1e-6,
        "torch_dtype": "bfloat16", "tie_word_embeddings": False, "bos_token_id": 1, "eos_token_id": 0,
        "infinity_cum_tokens": cum,
    }
    json.dump(cfg, open(os.path.join(d, "config.json"), "w"), indent=1)
    print(f"model folder {d}: scale {len(sched)}개, token 합 {cum[-1]}")


def cmp(fa, fb):
    import cv2
    import numpy as np
    x, y = cv2.imread(fa), cv2.imread(fb)
    if x is None or y is None:
        print(f"그림을 읽지 못함: {fa if x is None else fb}"); sys.exit(1)
    same = float((x == y).all(axis=2).mean())
    mad = float(np.abs(x.astype(np.int16) - y.astype(np.int16)).mean())
    print(f"같은 픽셀 비율 {same * 100:.2f} %, 평균 절대 차이 {mad:.3f} (0~255), 완전히 같음 {bool((x == y).all())}")


def summary(root):
    import statistics as st
    def load(p):
        return json.load(open(p)) if os.path.exists(p) else []
    A = load(os.path.join(root, "A", "tp.json"))
    K = load(os.path.join(root, "sglang_kv", "tp.json"))
    ns = sorted({r["N"] for r in A} | {r["N"] for r in K})
    def ms(rs, n):
        v = [r["img_per_s"] for r in rs if r["N"] == n]
        if not v:
            return None, None, 0
        return st.mean(v), (st.stdev(v) if len(v) > 1 else 0.0), len(v)
    lines = ["Throughput (img/s, 평균 ± 표준편차, 괄호 = A 대비 배수).  A = 원본 1장씩, SGLang-KV = SGLang 1.0.0 KV·continuous batching",
             f"{'N':>4} | {'A':>17} | {'SGLang-KV':>28} | 다시 계산한 앞 scale token(합)"]
    for n in ns:
        am, asd, _ = ms(A, n)
        km, ksd, _ = ms(K, n)
        rs = sum(r.get("recomputed_tokens", 0) for r in K if r["N"] == n)
        a_s = f"{am:.4f} ± {asd:.4f}" if am is not None else ""
        k_s = f"{km:.4f} ± {ksd:.4f}" + (f" ({km / am:.3f}x)" if (km is not None and am) else "") if km is not None else ""
        lines.append(f"{n:>4} | {a_s:>17} | {k_s:>28} | {rs if km is not None else ''}")
    txt = "\n".join(lines)
    print(txt)
    open(os.path.join(root, "TP_SUMMARY.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    {"make_model": lambda: make_model(sys.argv[2]), "cmp": lambda: cmp(sys.argv[2], sys.argv[3]),
     "summary": lambda: summary(sys.argv[2])}[sys.argv[1]]()
