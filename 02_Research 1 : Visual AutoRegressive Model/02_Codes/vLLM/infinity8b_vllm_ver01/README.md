# VAR-Infinity 8B on vLLM 0.34.0 (KV 관리 + Continuous Batching)

원본 Infinity-8B(가중치·층·식 그대로)를 vLLM 0.34.0 위에서 돌리고, Throughput을 원본 A(원본 코드, 1장씩 B=1)와 같은 실행 안에서 잰 코드와 결과입니다.
vLLM 소스와 원본 Infinity 코드는 고치지 않았습니다. vLLM에는 "외부 모델"로 등록해서 씁니다.

## 1. vLLM에서 쓴 기능

- **Continuous Batching**: 요청을 언제 몇 개씩 묶어 돌릴지는 vLLM scheduler가 정합니다. 동시 요청 수 상한은 우리가 두지 않았습니다.
- **PagedAttention KV block**: self-attention의 K/V는 vLLM의 `Attention` 층(40개)이 KV block에 저장하고 계산합니다. 원본의 `cached_k` / `cached_v`는 쓰지 않습니다.
- **Prefix caching**: 앞 scale까지의 K/V는 vLLM prefix cache에서 찾아 다시 쓰고, 이번 scale의 token만 새로 계산합니다(`enable_prefix_caching=True`).
- **KV cache 크기**: vLLM이 시작할 때 잰 중간 계산 메모리(peak activation)를 빼고 vLLM이 정합니다(`gpu_memory_utilization` 기본값).
- **attention backend**: `TRITON_ATTN`. 같은 구간 안의 token끼리 서로 보는 계산(PrefixLM bidirectional range, `mm_prefix_range_tensor`)을 지원하는 backend입니다.

## 2. 원본 Infinity를 vLLM 요청으로 바꾼 방법

- vLLM이 보는 요청 1개 = 이미지 1장의 한 줄(cond 또는 uncond)의 scale 1개입니다.
  - 요청의 입력 token 수 = scale 0부터 이번 scale까지의 token 합(`cum[si+1]`)입니다.
  - 요청은 token 1개만 내고 끝납니다(`max_tokens=1`).
  - 한 scale의 cond와 uncond 두 요청이 모두 끝나면, 원본 sampling 코드로 다음 scale 입력을 만들고 다음 scale 요청을 넣습니다.
- CFG는 원본 실행 인자대로 logits에서 섞습니다(`--cfg_insertion_layer 0`, cfg 3).
- 같은 scale 안 token끼리는 서로 다 보고, 앞 scale은 모두 봅니다(원본 SelfAttention과 같은 block-causal 계산).

### 우리가 vLLM 밖에서 넣은 처리 (판단이 들어간 곳)

1. **같은 scale 안에서 서로 보게 하는 구간은 우리 모델 파일이 채웁니다.** vLLM은 보통 이 구간(`attn_metadata.mm_prefix_range_tensor`)을 multimodal 입력에서 채웁니다. 우리 모델 파일은 forward 시작 때 13개 scale 구간을 직접 넣습니다(`infinity_vllmkv_ver03.py`).
2. **KV가 prefix cache에서 밀려나면 vLLM이 그 앞부분을 다시 계산합니다.** 우리 모델 파일은 vLLM이 보내 준 위치의 token 입력을 원본 식대로 다시 만들어 줍니다. 이미지를 버리지 않습니다.
3. **시작할 때 하는 측정용 forward는 실제 크기로 계산합니다.** 16,384 token의 40층, logits, VAE 복원 1장입니다. 이렇게 해야 vLLM이 중간 계산 메모리를 제대로 재고 KV 크기를 정합니다. 이전 버전은 이 forward를 0으로 돌려서 KV를 크게 잡았고, N=2에서 VAE 복원 중 OOM이 났습니다.
4. **chunked prefill은 껐습니다**(`enable_chunked_prefill=False`). 한 scale의 token이 한 번에 계산되어야 같은 scale 안에서 서로 볼 수 있기 때문입니다.

## 3. Throughput 정의

- Throughput = N장을 만드는 시간 / N [img/s].
- T5 텍스트 인코딩은 측정 전에 미리 합니다(측정에서 제외). VAE 복원은 측정에 포함합니다.
- T5 인코딩은 autocast 밖에서 합니다. transformers 5.19의 T5가 autocast 안에서 fp16 overflow를 냅니다.
- N=1,2,4,8,16,32,64,128, N마다 3번씩 잽니다. A도 같은 실행 안에서 같은 N으로 잽니다.
- seed 0, top_k 900, top_p 0.97, tau 1.0, cfg 3입니다.

## 4. 결과 (aigpu1123, NVIDIA RTX PRO 5000 Blackwell 48 GB, GPU 0, 2026-12-20 21:45 ~ 12-21 01:49)

`results/SUMMARY.txt` 원문:

```
   N |                 A |                      vLLM-KV | restarts(합)
   1 |   0.2792 ± 0.0004 |     0.2003 ± 0.0004 (0.718x) | 0
   2 |   0.2781 ± 0.0008 |     0.1390 ± 0.0002 (0.500x) | 0
   4 |   0.2759 ± 0.0005 |     0.0919 ± 0.0001 (0.333x) | 0
   8 |   0.2751 ± 0.0002 |     0.0832 ± 0.0002 (0.303x) | 0
  16 |   0.2744 ± 0.0008 |     0.0799 ± 0.0000 (0.291x) | 0
  32 |   0.2746 ± 0.0000 |     0.0787 ± 0.0000 (0.287x) | 0
  64 |   0.2744 ± 0.0001 |     0.0784 ± 0.0000 (0.286x) | 0
 128 |   0.2742 ± 0.0001 |     0.0783 ± 0.0001 (0.286x) | 0
```

- 단위는 img/s(평균 ± 표준편차, 3번)입니다. 괄호 안은 같은 N의 A 대비 배수입니다.
- `restarts` 열은 vLLM 실행에서는 세지 않는 값이라 항상 0입니다. vLLM 안에서 KV가 밀려나 다시 계산한 횟수는 이 표에 나오지 않습니다.

vLLM이 정한 메모리(`results/logs/chk_vllm.log`):

- peak activation 4.06 GiB
- `GPU KV cache size: 27,120 tokens, Maximum concurrency for 10,529 tokens per request: 2.58x`

### 해석

- [측정] vLLM-KV는 모든 N에서 A보다 느립니다. N=1에서 A의 0.718배이고, N≥16에서는 0.286~0.291배입니다.
- [계산] Infinity-8B의 KV는 token 1개에 40 layers × (K, V) 2 × 3,584 × 2 bytes = 573,440 bytes입니다. 이미지 1장(cond + uncond = 2 × 10,521 token)은 약 11.2 GiB가 필요합니다.
- [계산] vLLM이 정한 KV 27,120 token에는 이미지 약 1.3장분만 들어갑니다.
- [추론] N≥2에서는 동시에 올린 이미지들의 KV가 서로를 밀어내고, 밀려난 앞부분을 다시 계산하는 시간이 늘어 느려진 것으로 보입니다.
- [추론] N=1에서도 느린 것은 scale마다 vLLM 요청을 따로 넣고 결과를 받는 시간 때문으로 보입니다.

### 그림 확인 (같은 프롬프트, seed 0, 1장)

- [측정] vLLM-KV와 A의 비교: 같은 픽셀 비율 5.49 %, 평균 절대 차이 16.646(0~255).
- [측정] 원본 A끼리도 가상환경만 바꾸면(torch 2.14.0 vs 2.14.1) 같은 픽셀 비율 3.89 %, 평균 절대 차이 17.329였습니다. 그래서 픽셀 비교로는 구현이 맞는지 판단할 수 없습니다.
- Accuracy용 이미지(프롬프트 100개)는 A와 vLLM-KV 각각 100장을 만들었습니다. 아직 채점하지 않았고, 크기 때문에 이 압축 파일에는 넣지 않았습니다.

## 5. 폴더 구성

```
code/                       측정에 쓴 파일 그대로 (서버 ~/junyoung/src/vllmkv_ver03)
  run_vllmkv_ver03.sh       전체 실행: 준비 -> 그림 확인 -> A Throughput -> vLLM-KV Throughput -> Accuracy 이미지
  serve_vllm_kv_ver03.py    vLLM 엔진을 띄우고 요청을 넣는 client
  infvllmkv/infinity_vllmkv_ver03.py   vLLM 모델 파일 (원본 Infinity 모듈과 가중치를 불러 씀)
  a_orig_ver02.py           A: 원본 autoregressive_infer_cfg 로 1장씩
  tools_ver02.py            config.json 만들기, 그림 비교, 요약 표
deps/servmain_compat/compat/sitecustomize.py   torch 2.14 호환 패치 (load_sharded_checkpoint 만 고침)
deps/pfw_fw/pfw/            프롬프트 파일 (prompts64.txt = Throughput, imagereward_benchmark_prompts.json = Accuracy)
deps/pfw_fw/shim/           flash_attn 이 설치돼 있지 않을 때만 쓰는 대체 모듈
env/                        venv_vllm pip freeze, Infinity commit, GPU 정보
results/                    위 측정의 SUMMARY, STATUS, tp.json, 로그, 그림 확인용 1장
```

## 6. 실행 방법

필요한 것:

- 원본 Infinity 저장소: commit `env/infinity_commit.txt`. 그 안에 `weights/infinity_8b_weights`, `weights/infinity_vae_d56_f8_14_patchify.pth`, `weights/flan-t5-xl-official`가 있어야 합니다(HF FoundationVision/Infinity, google/flan-t5-xl).
- 가상환경 `venv_vllm` (vllm 0.34.0, torch 2.14.0+cu130). 패키지 목록은 `env/venv_vllm_freeze.txt`에 있습니다.
- `numactl` (스크립트가 `numactl --cpunodebind=0 --membind=0`으로 실행합니다).
- GPU 1장. 시작할 때 그 GPU의 메모리 사용량이 2,000 MiB 이하여야 합니다.

`WORK`는 Infinity 저장소(`$WORK/Infinity`)와 가상환경(`$WORK/venv_vllm`)이 있는 폴더입니다. 아래는 aigpu1123의 폴더 구조 그대로이고, 다르면 `WORK`만 바꾸면 됩니다.

```bash
cd infinity8b_vllm_ver01
WORK=$HOME/junyoung/infinity OLD=$PWD/deps/servmain_compat FW=$PWD/deps/pfw_fw ROOT=$PWD/run_result CUDA_VISIBLE_DEVICES=0 \
  bash code/run_vllmkv_ver03.sh
```

- 결과는 `run_result/`에 쌓입니다. `SUMMARY.txt`가 위 표입니다.
- Throughput만 다시 재려면 `NS`(예: `NS=1,2,4`)와 `XR`(반복 횟수)을 바꾸면 됩니다.
- aigpu1123에서 전체 실행은 244분 걸렸습니다.
