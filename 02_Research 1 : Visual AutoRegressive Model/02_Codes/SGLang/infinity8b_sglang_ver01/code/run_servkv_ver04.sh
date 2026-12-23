#!/usr/bin/env bash
# servkv_ver04: 원본 Infinity-8B 를 SGLang 1.0.0 의 KV 관리(RadixAttention, radix cache)와 continuous batching 위에서 돌려
#               Throughput 과 Accuracy 용 이미지를 A(원본 1장씩, 같은 가상환경 venv_sglang) 와 같은 실행 안에서 잰다.
# ver04: 밀려난 앞 scale 은 SGLang 이 이번 요청 안에서 다시 계산 (모델 파일이 custom mask 로 block-causal 을 줌).  기본은 Throughput 만 (DO_ACC=1 이면 Accuracy 이미지도).
# ver03: 앞 scale K/V 가 radix cache 에서 밀려나면 이미지를 버리지 않고 밀려난 scale 부터 다시 계산 (ver02 는 N=4 에서 처음부터 다시 하기를 끝없이 되풀이).
# ver02: T5 인코딩을 측정 전에 autocast 밖에서 (12/6 A 와 같은 정의: Throughput 에 T5 제외, VAE 포함).  ver01 은 A 의 T5 에서 fp16 overflow 로 멈춤.
# 고치지 않는 것: SGLang 소스, 원본 Infinity 코드·가중치, 기존 가상환경, 기존 결과.  새 결과는 ROOT 에만 쓴다.
# 순서: 0) 준비  1) 같은 그림 확인 (A 1장 vs SGLang-KV 1장)  2) A Throughput  3) SGLang-KV Throughput  4) A Accuracy 이미지  5) SGLang-KV Accuracy 이미지  6) 요약
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=${WORK:-$HOME/junyoung/infinity}
OLD=${OLD:-$HOME/junyoung/src/servmain_ver01}          # 12/6 의 compat (torch 2.14 호환용 sitecustomize) 를 그대로 쓴다
FW=${FW:-$WORK/pfw_fw}                                 # 프롬프트 파일과 flash_attn shim 위치 (12/6 과 같음)
NS=${NS:-1,2,4,8,16,32,64,128}; XR=${XR:-3}; NACC=${NACC:-100}; DO_ACC=${DO_ACC:-0}
MFS=${MFS:-}                                           # 비우면 SGLang 이 정한 mem_fraction_static
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
G=$CUDA_VISIBLE_DEVICES
ROOT=${ROOT:-$HOME/junyoung/results/1221_servkv_ver04_RTXPRO5000}
PY=$WORK/venv_sglang/bin/python
PIN="numactl --cpunodebind=0 --membind=0"
ARGS8B="--pn 1M --model_path weights/infinity_8b_weights --vae_type 14 --vae_path weights/infinity_vae_d56_f8_14_patchify.pth \
 --add_lvl_embeding_only_first_block 1 --use_bit_label 1 --model_type infinity_8b --rope2d_each_sa_layer 1 --rope2d_normalized_by_hw 2 \
 --use_scale_schedule_embedding 0 --sampling_per_bits 1 --text_encoder_ckpt weights/flan-t5-xl-official --text_channels 2048 \
 --apply_spatial_patchify 1 --h_div_w_template 1.0 --use_flex_attn 0 --cache_dir /dev/shm --checkpoint_type torch_shard --bf16 1 \
 --cfg 3 --tau 1.0 --seed 0"

cd "$WORK/Infinity" || exit 1
[ -e "$ROOT" ] && mv "$ROOT" "${ROOT}_old_$(date +%m%d_%H%M%S)"
mkdir -p "$ROOT/logs"
S=$ROOT/STATUS.txt; : > $S; : > $ROOT/SUMMARY.txt
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $S; }
for f in "$FW/pfw/prompts64.txt" "$FW/pfw/imagereward_benchmark_prompts.json" "$PY" "$OLD/compat/sitecustomize.py"; do
  [ -e "$f" ] || { say "FAIL: $f 가 없음"; exit 1; }; done
USED=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits)
[ "$USED" -gt 2000 ] && { say "FAIL: GPU $G 가 이미 ${USED} MiB 를 쓰고 있음"; exit 1; }
nvidia-smi -i $G --query-gpu=name,memory.total,clocks.max.sm,power.limit --format=csv,noheader | tee -a $S

PP="$HERE:$OLD/compat:$FW:$WORK/Infinity"
PYTHONPATH="$PP" "$PY" -c "import flash_attn,sys; sys.exit(0 if hasattr(flash_attn,'flash_attn_varlen_kvpacked_func') and not getattr(flash_attn,'__is_shim__',False) else 1)" 2>/dev/null \
  || PP="$PP:$FW/shim"
export PYTHONPATH="$PP"
export INF_ARGS="$ARGS8B" INF_SEED=0 INF_COMPAT=1 INF_NORM=orig
export INF_PROMPTS="$FW/pfw/imagereward_benchmark_prompts.json" INF_TP_PROMPTS="$FW/pfw/prompts64.txt"
"$PY" -c "import sglang, torch; print('sglang', sglang.__version__, 'torch', torch.__version__)" | tee -a $S
say "시작 (GPU $G, N=$NS x ${XR}번, Accuracy 이미지 $([ "$DO_ACC" = 1 ] && echo ${NACC}장 || echo 안 만듦), PYTHONPATH=$PYTHONPATH)"

MODEL=$ROOT/model; "$PY" "$HERE/tools_ver04.py" make_model "$MODEL" | tee -a $S
MFSARG=""; [ -n "$MFS" ] && MFSARG="--mem_fraction_static $MFS"
run() {   # $1 = 이름, 나머지 = 명령.  출력은 화면과 logs/<이름>.log 에 같이
  local name=$1; shift
  say "$name 시작"
  $PIN "$@" 2>&1 | tee "$ROOT/logs/$name.log"
  local rc=${PIPESTATUS[0]}
  [ $rc -eq 0 ] && say "$name 끝" || say "FAIL: $name (종료 코드 $rc, $ROOT/logs/$name.log)"
  return $rc
}

# 1) 같은 그림 확인: 같은 프롬프트(Accuracy 0번), seed 0
run chk_A        "$PY" "$HERE/a_orig_ver02.py"  --out "$ROOT/A"         --mode chk || exit 1
run chk_sglang   "$PY" "$HERE/serve_kv_ver04.py" --model "$MODEL" --out "$ROOT/sglang_kv" --mode chk $MFSARG || exit 1
"$PY" "$HERE/tools_ver04.py" cmp "$ROOT/A/chk/0000.png" "$ROOT/sglang_kv/chk/0000.png" | tee -a $S
# 2), 3) Throughput
run tp_A         "$PY" "$HERE/a_orig_ver02.py"  --out "$ROOT/A"         --mode tp --ns "$NS" --reps "$XR"
run tp_sglang    "$PY" "$HERE/serve_kv_ver04.py" --model "$MODEL" --out "$ROOT/sglang_kv" --mode tp --ns "$NS" --reps "$XR" $MFSARG
"$PY" "$HERE/tools_ver04.py" summary "$ROOT" | tee -a $S
cp "$ROOT/TP_SUMMARY.txt" "$ROOT/SUMMARY.txt" 2>/dev/null
# 4), 5) Accuracy 이미지 (채점은 따로)  (DO_ACC=1 일 때만)
if [ "$DO_ACC" = 1 ]; then
  run acc_A        "$PY" "$HERE/a_orig_ver02.py"  --out "$ROOT/A"         --mode acc --n_acc "$NACC"
  run acc_sglang   "$PY" "$HERE/serve_kv_ver04.py" --model "$MODEL" --out "$ROOT/sglang_kv" --mode acc --n_acc "$NACC" $MFSARG
  say "Accuracy 이미지: A $(ls $ROOT/A/acc 2>/dev/null | wc -l)장, SGLang-KV $(ls $ROOT/sglang_kv/acc 2>/dev/null | wc -l)장"
  { echo; grep -h "같은 픽셀" $S; echo "Accuracy 이미지: A $(ls $ROOT/A/acc 2>/dev/null | wc -l)장, SGLang-KV $(ls $ROOT/sglang_kv/acc 2>/dev/null | wc -l)장 (채점 전)"; } >> $ROOT/SUMMARY.txt
fi
say "전부 끝"
