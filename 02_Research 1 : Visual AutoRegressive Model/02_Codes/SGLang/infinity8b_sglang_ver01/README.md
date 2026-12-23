# VAR-Infinity 8B on SGLang 1.0.0 (KV 관리 + Continuous Batching)

원본 Infinity-8B(가중치·층·식 그대로)를 SGLang 1.0.0 위에서 돌리고, Throughput을 원본 A(원본 코드, 1장씩 B=1)와 같은 실행 안에서 잰 코드와 결과입니다.
SGLang 소스와 원본 Infinity 코드는 고치지 않았습니다. SGLang에는 외부 모델 패키지(`SGLANG_EXTERNAL_MODEL_PACKAGE=infsglkv`)로 등록해서 씁니다.

## 1. SGLang에서 쓴 기능

- **Continuous Batching**: 요청을 언제 몇 개씩 묶어 돌릴지는 SGLang scheduler가 정합니다. 동시 요청 수 상한은 우리가 두지 않았습니다.
- **RadixAttention + KV pool**: self-attention의 K/V는 SGLang의 `RadixAttention` 층(40개)이 KV pool에 저장하고 계산합니다. 원본의 `cached_k` / `cached_v`는 쓰지 않습니다.
- **Radix cache (prefix 재사용)**: 앞 scale까지의 K/V는 radix cache에서 찾아 다시 쓰고, 이번 scale의 token만 새로 계산합니다.
- **같은 scale 안 token끼리 서로 보는 계산**: `AttentionType.DECODER_BIDIRECTIONAL` + triton backend입니다. SGLang은 cuda graph를 끄고(`disable_cuda_graph=True`) chunked prefill을 끌 때(`chunked_prefill_size=-1`)만 이 계산을 허용합니다(`triton_backend.py`의 `allow_bidirectional_attention_in_extend`).
- **custom mask (triton backend)**: KV가 밀려나 한 요청 안에 여러 scale을 다시 계산할 때 씁니다. 원래 speculative decoding이 쓰는 기능입니다(아래 2-2).

## 2. 원본 Infinity를 SGLang 요청으로 바꾼 방법

- SGLang이 보는 요청 1개 = 이미지 1장의 한 줄(cond 또는 uncond)의 scale 1개입니다.
  - 요청의 입력 token 수 = scale 0부터 이번 scale까지의 token 합(`cum[si+1]`)입니다.
  - 요청은 token 1개만 내고 끝납니다(`max_new_tokens=1`).
  - 한 scale의 cond와 uncond 두 요청이 모두 끝나면, 원본 sampling 코드로 다음 scale 입력을 만들고 다음 scale 요청을 넣습니다.
- CFG는 원본 실행 인자대로 logits에서 섞습니다(`--cfg_insertion_layer 0`, cfg 3).
- 같은 scale 안 token끼리는 서로 다 보고, 앞 scale은 모두 봅니다(원본 SelfAttention과 같은 block-causal 계산).

### 2-1. 우리가 SGLang 밖에서 넣은 처리 (판단이 들어간 곳)

1. **KV가 radix cache에서 밀려나면, SGLang이 이번 요청 안에서 그 앞부분을 다시 계산합니다.** 우리 모델 파일은 SGLang이 보내 준 위치의 token 입력을 원본 식대로 다시 만들어 줍니다. 이미지를 버리지 않습니다.
2. **한 요청 안에 여러 scale이 들어오면, 우리 모델 파일이 triton backend의 `forward_metadata.custom_mask` / `mask_indptr`를 채웁니다.** 규칙은 "같은 scale과 앞 scale은 보고, 뒤 scale은 안 본다"입니다. 캐시에 남은 앞부분은 kernel이 mask 없이 다 봅니다(`skip_prefix_custom_mask` 기본값 True).
3. **`mem_fraction_static`(MFS)은 우리가 0.85로 정했습니다.** SGLang 기본값은 chunked prefill을 끄면 약 0.47이 되고, KV pool이 5,414 token뿐이라 이미지 1장의 마지막 scale(10,521 token)도 들어가지 않았습니다. SGLang에는 vLLM처럼 시작할 때 중간 계산 메모리를 재서 KV 크기를 정하는 단계가 없습니다.
4. **`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`를 켰습니다.** 끄면 N=32에서 VAE 복원 중 CUDA OOM이 났습니다(PyTorch가 잡아 두었지만 비어 있는 메모리 3.42 GiB, 남은 메모리 769 MiB). 켠 뒤로는 N=1~128이 모두 끝났습니다.

### 2-2. 이전 버전에서 고친 것

- ver02: KV가 밀려나면 이미지를 처음부터 다시 했습니다. N=4에서 이미지끼리 서로의 KV를 밀어내며 끝나지 않았습니다.
- ver03: 밀려난 scale을 하나씩 별도 요청으로 다시 계산했습니다. N=16에서 2시간 동안 0장을 끝냈습니다.
- ver04(이 패키지): 밀려난 앞부분을 이번 요청 안에서 한 번에 다시 계산합니다(custom mask). 엔진에 들어간 요청은 그 자리에서 끝납니다.

## 3. Throughput 정의

- Throughput = N / (N장을 만드는 시간) [img/s].
- T5 텍스트 인코딩은 측정 전에 미리 합니다(측정에서 제외). VAE 복원은 측정에 포함합니다.
- T5 인코딩은 autocast 밖에서 합니다. transformers 5.19의 T5가 autocast 안에서 fp16 overflow를 냅니다.
- N=1,2,4,8,16,32,64,128, N마다 3번씩 잽니다. A도 같은 실행 안에서 같은 N으로 잽니다.
- seed 0, top_k 900, top_p 0.97, tau 1.0, cfg 3입니다.

## 4. 결과 (aigpu1123, NVIDIA RTX PRO 5000 Blackwell 48 GB, GPU 1, 2026-12-21 20:44 ~ 23:51)

`results/SUMMARY.txt` 원문:

```
   N |                 A |                    SGLang-KV | 다시 계산한 앞 scale token(합)
   1 |   0.2745 ± 0.0004 |     0.2104 ± 0.0011 (0.766x) | 0
   2 |   0.2736 ± 0.0007 |     0.2147 ± 0.0006 (0.785x) | 0
   4 |   0.2719 ± 0.0004 |     0.1326 ± 0.0002 (0.488x) | 177336
   8 |   0.2713 ± 0.0002 |     0.1083 ± 0.0007 (0.399x) | 579592
  16 |   0.2712 ± 0.0000 |     0.0986 ± 0.0001 (0.364x) | 1411959
  32 |   0.2712 ± 0.0001 |     0.0955 ± 0.0002 (0.352x) | 3012474
  64 |   0.2708 ± 0.0001 |     0.0941 ± 0.0000 (0.347x) | 6195594
 128 |   0.2711 ± 0.0002 |     0.0935 ± 0.0000 (0.345x) | 12545738
```

- 단위는 img/s(평균 ± 표준편차, 3번)입니다. 괄호 안은 같은 N의 A 대비 배수입니다.
- "다시 계산한 앞 scale token"은 radix cache에서 밀려나 SGLang이 다시 계산한 앞 scale token 수입니다. 3번을 더한 값이고, 요청마다 `cumulative scale token 수 − cached_tokens`로 셌습니다.
- SGLang 로그 수준을 warning으로 두어서 KV pool의 token 수는 기록되지 않았습니다.

### 해석

- [측정] SGLang-KV는 모든 N에서 A보다 느립니다. N=2에서 A의 0.785배로 가장 가깝고, N≥16에서는 0.345~0.364배입니다.
- [측정] N=4부터 다시 계산한 token이 생기고, N이 커질수록 늘어납니다. N=128에서는 3번 합이 12,545,738 token입니다.
- [계산] Infinity-8B의 KV는 token 1개에 40 layers × (K, V) 2 × 3,584 × 2 bytes = 573,440 bytes입니다. 이미지 1장(cond + uncond = 2 × 10,521 token)은 약 11.2 GiB가 필요합니다.
- [추론] 동시에 올린 이미지들의 KV가 KV pool에 다 들어가지 않아 서로를 밀어내고, 밀려난 앞부분을 다시 계산하는 시간 때문에 느려진 것으로 보입니다.
- [추론] N=1에서도 느린 것은 scale마다 SGLang 요청을 따로 넣고 결과를 받는 시간 때문으로 보입니다.

### 그림 확인 (같은 프롬프트, seed 0, 1장)

- [측정] SGLang-KV와 A의 비교: 같은 픽셀 비율 1.25 %, 평균 절대 차이 17.952(0~255).
- [측정] 원본 A끼리도 가상환경만 바꾸면(torch 2.14.0 vs 2.14.1) 같은 픽셀 비율 3.89 %, 평균 절대 차이 17.329였습니다. 그래서 픽셀 비교로는 구현이 맞는지 판단할 수 없습니다.
- [측정] 같은 코드(ver04)로 두 번 실행했을 때 SGLang-KV와 A의 비교값이 달랐습니다(1.66 %, 18.114 → 1.25 %, 17.952). 원본 A는 같은 가상환경에서 두 번 만들면 완전히 같았습니다. 그래서 SGLang-KV 쪽 계산이 실행마다 조금씩 다른 것으로 보입니다.
- Accuracy 이미지(프롬프트 100개)는 이 측정에서 만들지 않았습니다. 만들려면 실행할 때 `DO_ACC=1`을 주면 됩니다.

## 5. 폴더 구성

```
code/                       측정에 쓴 파일 그대로 (서버 ~/junyoung/src/servkv_ver04)
  run_servkv_ver04.sh       전체 실행: 준비 -> 그림 확인 -> A Throughput -> SGLang-KV Throughput (DO_ACC=1 이면 Accuracy 이미지도)
  serve_kv_ver04.py         SGLang 엔진(sgl.Engine)을 띄우고 요청을 넣는 client
  infsglkv/infinity_sglkv_ver04.py   SGLang 모델 파일 (원본 Infinity 모듈과 가중치를 불러 씀)
  a_orig_ver02.py           A: 원본 autoregressive_infer_cfg 로 1장씩
  tools_ver04.py            config.json 만들기, 그림 비교, 요약 표
deps/servmain_compat/compat/sitecustomize.py   torch 2.14 호환 패치 (load_sharded_checkpoint 만 고침)
deps/pfw_fw/pfw/            프롬프트 파일 (prompts64.txt = Throughput, imagereward_benchmark_prompts.json = Accuracy)
deps/pfw_fw/shim/           flash_attn 이 설치돼 있지 않을 때만 쓰는 대체 모듈
env/                        venv_sglang pip freeze, Infinity commit, GPU 정보
results/                    위 측정의 SUMMARY, STATUS, tp.json, 로그, 그림 확인용 1장
```

## 6. 실행 방법

필요한 것:

- 원본 Infinity 저장소: commit `env/infinity_commit.txt`. 그 안에 `weights/infinity_8b_weights`, `weights/infinity_vae_d56_f8_14_patchify.pth`, `weights/flan-t5-xl-official`가 있어야 합니다(HF FoundationVision/Infinity, google/flan-t5-xl).
- 가상환경 `venv_sglang` (sglang 1.0.0, torch 2.14.1+cu130). 패키지 목록은 `env/venv_sglang_freeze.txt`에 있습니다.
- `numactl` (스크립트가 `numactl --cpunodebind=0 --membind=0`으로 실행합니다).
- GPU 1장. 시작할 때 그 GPU의 메모리 사용량이 2,000 MiB 이하여야 합니다.

`WORK`는 Infinity 저장소(`$WORK/Infinity`)와 가상환경(`$WORK/venv_sglang`)이 있는 폴더입니다. 아래는 aigpu1123의 폴더 구조 그대로이고, 다르면 `WORK`만 바꾸면 됩니다.

```bash
cd infinity8b_sglang_ver01
WORK=$HOME/junyoung/infinity OLD=$PWD/deps/servmain_compat FW=$PWD/deps/pfw_fw ROOT=$PWD/run_result \
MFS=0.85 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 \
  bash code/run_servkv_ver04.sh
```

- 결과는 `run_result/`에 쌓입니다. `SUMMARY.txt`가 위 표입니다.
- Throughput만 다시 재려면 `NS`(예: `NS=1,2,4`)와 `XR`(반복 횟수)을 바꾸면 됩니다.
- aigpu1123에서 전체 실행(Throughput만)은 186분 걸렸습니다.
