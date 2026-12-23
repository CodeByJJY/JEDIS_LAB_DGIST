#!/bin/bash
# run_asyn_ver03.sh : 순위가 있는 3단 pipeline (pfwx.launch --pipe, --tiers) 을 Infinity-8B 전체 실행으로 잰다.
#   [준영 제안] GPU 위에는 올라갈 수 있는 최대한의 요청 연산이 올라간다.  용량이 모자라면 후순위 요청의 연산은 바로 내려오고, 빈자리는 바로 채운다.
#              step 으로 묶어 서로를 기다리게 하지 않는다.  빈자리는 "scale 마다 쓰는 자원이 정해져 있다" 는 점을 써서 표로 미리 안다.
#   ver03 (asyn_ver02 에서 바뀐 것): 엔진 실행 방식이 --prio 에서 --pipe 로 바뀌었다 (pfwx/pipe.py, pfwx/tiers.py 가 새 파일).
#     (1) 멈추는 단위가 scale 에서 block 으로  (2) 줄 수 한도 하나 대신 "지금 가장 무거운 늦은 연산 -> 옆에 얹어도 되는 것" 표
#     (3) 이른 scale 묶음은 그대로  (4) KV 공간을 크기별로 여러 종류 (S2 까지 / S5 까지 / S8 까지 / S10 또는 S11 까지 / 전체)
# 비교군 (한 번에 하나씩 차례로, 같은 GPU):
#   A         : 원본 Infinity 코드 그대로, B=1 (pfw.orig_sweep --orig_b 1).  모든 배수의 기준
#   D1-1      : 12/13 의 D1-1 그대로 (엔진 + Glue Kernel + q·k 준비 합치기, cap:R, step 으로 묶음)
#   PIPE10    : 3단 pipeline.  early = S0~S8 (여러 요청 묶음), mid = S9~S10, main = S11~S12 + VAE.  표 없음 (제한 없이 같이 돌림)
#   PIPE10-TA : PIPE10 + 표.  표 = "100 % - (지금 가장 무거운 늦은 연산의 Tensor Active) 안에 들어가는 것만 얹는다" 를 12/13 측정값으로 계산한 것
#   PIPE11    : 3단 pipeline.  mid = S9~S11, main = S12 + VAE.  표 없음
#   PIPE 는 모두 q·k 준비 합치기(--qkv_backend fused2)를 쓴다 (D1-1 과 같은 엔진 옵션).
# 측정: 0.5) 사전 점검 (PIPE10 N=4)   1) Throughput N=$NS, ${XR}번 (요청 N개가 모두 쌓여 있는 상태에서 시작)   2) Accuracy 프롬프트 100개 (A 는 12/13 acc100 의 그림)
#       3) nsys N=8 (kernel 이 같이 돈 시간.  A 는 kernel 을 한 줄로만 보내므로 기록하지 않는다)
# 결과: ~/junyoung/results/<날짜>_asyn_ver03_RTXPRO5000/REPORT.txt
# 사용: nohup bash ~/junyoung/src/asyn_ver03/run_asyn_ver03.sh > ~/junyoung/logs/asyn_ver03.log 2>&1 &
#       tail -F ~/junyoung/logs/asyn_ver03.log
# GPU: 기본 1번 (GPU 0번에서는 asyn_ver01 / ver02 가 돈다).  다른 번호는 GPU=0 을 앞에 붙인다.
# 이 스크립트는 파일을 지우지 않는다. 같은 날 다시 돌리면 예전 결과 폴더는 _old_<시각> 으로 이름만 바꾼다.
GPU=${GPU:-1}
export CUDA_VISIBLE_DEVICES=$GPU
WORK=${WORK:-$HOME/junyoung/infinity}
S=$(cd "$(dirname "$0")" && pwd)
R=$HOME/junyoung/results/$(date +%m%d)_asyn_ver03_RTXPRO5000
NS=${NS:-1,2,4,8,16,32,64,128,256}; XR=${XR:-2}; NPROMPT=${NPROMPT:-100}; CHUNK=${CHUNK:-16}; NUSE=${NUSE:-8}
K2=${K2:-64}; K5=${K5:-4}; K8=${K8:-2}            # KV 공간 수: S2 까지 / S5 까지 / S8 까지 (PIPE11 은 S8 까지를 1개만 둔다)
# 표 (PIPE10-TA).  key:mid_max:rows.  12/13 측정값으로 계산 (REPORT 에 계산 과정을 적는다)
TA=${TA:-"9:99:128,10:99:128,11:8:128,12:8:128,vae:10:32"}
# 한 단계가 이 시간[초]을 넘으면 그 단계만 끝내고 다음으로 간다 (새 실행 방식이 실제 GPU 에서 멈춰 서는 경우에 밤새 서 있지 않게)
TMO_TP=${TMO_TP:-7200}; TMO_S=${TMO_S:-1800}
GS=${GS:-"A D1-1 PIPE10 PIPE10-TA PIPE11"}
TITLE="asyn_ver03 (순위가 있는 3단 pipeline, A 포함, N=1~256)"
T0=$(date +%s)
FAILED=""

mm(){ [ -f ~/.mattermost_webhook ] && python3 - "$1" <<'PY'
import json, sys, urllib.request, os
url = open(os.path.expanduser('~/.mattermost_webhook')).read().strip()
req = urllib.request.Request(url, data=json.dumps({"text": sys.argv[1]}).encode(), headers={"Content-Type": "application/json"})
try: urllib.request.urlopen(req, timeout=10)
except Exception as e: print("mattermost 알림 실패:", e)
PY
}
SUM=/dev/null
say(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$SUM"; }
FAIL(){ say "FAIL: $*"; dcgmi profile --resume > /dev/null 2>&1; mm "[$(date +%H:%M)] ❌ 실패
1. 제목: $TITLE
2. GPU ${GPU}번
3. 사유: $*
4. 로그: $SUM"; exit 1; }
trap 'dcgmi profile --resume > /dev/null 2>&1; mm "[$(date +%H:%M)] ⛔ 중단
1. 제목: $TITLE
2. GPU ${GPU}번
3. 로그: $SUM"; exit 130' INT TERM

# ---- 0. 준비 확인 ----
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $GPU 2>/dev/null | tr -d ' ')
[ -n "$USED" ] || FAIL "nvidia-smi 로 GPU ${GPU}번 메모리를 읽지 못함"
[ "$USED" -lt 2000 ] || FAIL "GPU ${GPU}번에 다른 작업이 있음 (사용 중 ${USED} MiB). 끝난 뒤 다시 실행"
command -v nsys > /dev/null || FAIL "nsys 명령을 찾지 못함"
FW=""
for d in "$WORK/pfw_fw" "$WORK/pfw_fw_ver28" "$HOME/junyoung/src/pfw_ver28"; do
    if [ -f "$d/pfw/common.py" ] && grep -q "fused2" "$d/pfw/common.py" && [ -f "$d/shim/flash_attn/__init__.py" ]; then FW=$d; break; fi
done
[ -n "$FW" ] || FAIL "엔진 코드(ver25 이상)를 찾지 못함: $WORK/pfw_fw, $WORK/pfw_fw_ver28, ~/junyoung/src/pfw_ver28"
export FW
ENVSH=$(ls -d $HOME/junyoung/src/pfw_ver2*/aigpu/env.sh 2>/dev/null | tail -1)
[ -n "$ENVSH" ] || FAIL "env.sh 없음 (~/junyoung/src/pfw_ver2*/aigpu/env.sh)"
source "$ENVSH"
export PYTHONPATH="$S:$PYTHONPATH"                                            # pfwx (이 폴더의 코드).  pfw 의 파일은 고치지 않는다
cd "$WORK/Infinity" || FAIL "Infinity 폴더 없음: $WORK/Infinity"
VE="$WORK/venv_eval/bin/python"
"$VE" -c "import ImageReward" 2>/dev/null || FAIL "채점 환경($VE)에서 ImageReward 를 불러오지 못함"
for f in "$S/pfwx/launch.py" "$S/pfwx/pipe.py" "$S/pfwx/tiers.py" "$S/kernel_overlap_ver01.py" "$S/overlap_detail_ver01.py" "$S/nsys_usage_ver01.py" "$S/score_groups_ver03.py" "$S/asyn_report_ver03.py" "$FW/pfw/imagereward_benchmark_prompts.json"; do [ -f "$f" ] || FAIL "파일 없음: $f"; done
RT=${R_TRITON:-$(cat fw_tp/R_best_triton.txt 2>/dev/null)}
[ -n "$RT" ] || FAIL "fw_tp/R_best_triton.txt 없음 (D1-1 의 줄 수 한도). R_TRITON=5120 을 앞에 붙여 다시 실행"
read BIG SMALL SMALL_LAST < <(cat fw_tp/layout_best.txt 2>/dev/null || echo "1 -1 8")
SL="--slots $BIG --small_slots $SMALL --small_last ${SMALL_LAST:-8}"
D11=$(ls -d $HOME/junyoung/results/*_d11_ver01_RTXPRO5000 2>/dev/null | tail -1)
ACC=$(ls -d $HOME/junyoung/results/*_acc100_ver01_RTXPRO5000 2>/dev/null | tail -1)
[ -e "$R" ] && mv "$R" "${R}_old_$(date +%m%d_%H%M%S)"          # 예전 결과는 지우지 않고 이름만 바꾼다
mkdir -p "$R/tp" "$R/acc/img" "$R/usage" "$R/precheck"; SUM=$R/STATUS.txt; : > "$SUM"
python -c "import pfwx.launch, pfwx.pipe, pfwx.tiers, pfw.engine" > "$R/import_check.log" 2>&1 || FAIL "pfwx / pfw 를 불러오지 못함 ($(tail -1 "$R/import_check.log"))"
say "0 OK 준비: 엔진 코드 $FW, GPU ${GPU}번, D1-1 설정 = cap:$RT $SL, PIPE 의 KV 공간 = S2 까지 ${K2}개 / S5 까지 ${K5}개 / S8 까지 ${K8}개 / S10(또는 S11) 까지 1개 / 전체 1개, 표(TA) = $TA"
say "0 OK A 의 Throughput 은 이번 실행에서 잰다 (N=$NS).  A 의 그림(프롬프트 100개)을 읽는 곳: ${ACC:-없음 (여기서 만든다)}"
mm "[$(date +%H:%M)] ▶️ 시작
1. 제목: $TITLE
2. GPU ${GPU}번
3. 목적: 요청을 early / mid / main 세 차선으로 나눠 같이 돌리면 A 대비 Throughput 이 얼마나 오르는지, 그림(ImageReward)이 유지되는지, kernel 이 실제로 같이 도는지, 표(TA)가 맞는지
4. 비교군: $GS
5. N=$NS, ${XR}번씩
6. 예상 시간: 약 4시간 50분"

# 비교군마다: LO = pfwx.launch 의 옵션, LAY = KV 공간 배치, EX = 엔진 옵션
setg(){
    case $1 in
        A)        LO="";                                           LAY="";                                          EX="";;
        D1-1)     LO="";  LAY="$SL";  EX="--qkv_backend fused2";;
        PIPE10)    LO="--pipe 1 --tiers 2:$K2,5:$K5,10:1 --early_last 8 --rows $RT";              LAY="--slots 1 --small_slots $K8 --small_last 8"; EX="--qkv_backend fused2";;
        PIPE10-TA) LO="--pipe 1 --tiers 2:$K2,5:$K5,10:1 --early_last 8 --rows $RT --table $TA";  LAY="--slots 1 --small_slots $K8 --small_last 8"; EX="--qkv_backend fused2";;
        PIPE11)    LO="--pipe 1 --tiers 2:$K2,5:$K5,11:1 --early_last 8 --rows $RT";              LAY="--slots 1 --small_slots 1 --small_last 8";   EX="--qkv_backend fused2";;
        *) FAIL "모르는 비교군: $1";;
    esac
}
last(){ grep -v -i "warning" "$1" 2>/dev/null | grep -v "^\[pfwx\]" | tail -1 | cut -c1-300; }

# ---- 0.5 사전 점검: PIPE10 으로 이미지 4장 (여기서 실패하면 바로 멈춘다) ----
setg PIPE10
say "0.5 사전 점검 시작: PIPE10 으로 이미지 4장 (3~5분)"
timeout -k 30 $TMO_S $PIN python -m pfwx.launch $LO pfw.prune_bench $ARGS8B --norm_backend triton --cfgs "" $LAY $EX --policies cap:$RT --ns 4 --xreps 1 --out_dir "$R/precheck/out" > "$R/precheck/run.log" 2>&1
grep -q -E '^N=4 .*img/s' "$R/precheck/run.log" || FAIL "PIPE10 사전 점검 실패 ($R/precheck/run.log 마지막 줄: $(last "$R/precheck/run.log"))"
say "0.5 OK   $(grep -E '^N=4 ' "$R/precheck/run.log" | tail -1)"
say "0.5      $(grep -F '[pfwx] tiers: KV 공간' "$R/precheck/run.log" | tail -1)"
say "0.5      $(grep -F '[pfwx] pipe stats' "$R/precheck/run.log" | tail -1)"

# ---- 1. Throughput (요청 N개가 모두 쌓여 있는 상태에서 시작해서, N장이 다 나올 때까지의 시간) ----
NN=$(echo $NS | tr ',' '\n' | grep -c .)
OKG=""
for g in $GS; do
    setg $g; mkdir -p "$R/tp/$g"
    if [ "$g" = "A" ]; then
        say "1 Throughput A 시작 (N=$NS, ${XR}번씩.  원본 코드 B=1)"
        timeout -k 30 $TMO_TP $PIN python -m pfw.orig_sweep $ARGS8B --orig_b 1 --ns $NS --xreps $XR --out_dir "$R/tp/A/out" > "$R/tp/A/run.log" 2>&1
    else
        say "1 Throughput $g 시작 (N=$NS, ${XR}번씩.  $LO $LAY $EX)"
        timeout -k 30 $TMO_TP $PIN python -m pfwx.launch $LO pfw.prune_bench $ARGS8B --norm_backend triton --cfgs "" $LAY $EX --policies cap:$RT --ns $NS --xreps $XR --out_dir "$R/tp/$g/out" > "$R/tp/$g/run.log" 2>&1
    fi
    GOT=$(grep -c -E '^N=[0-9]+ .*img/s' "$R/tp/$g/run.log")
    if [ "$GOT" -eq "$NN" ]; then
        say "1 Throughput $g OK   $(grep -E '^N=[0-9]+ .*img/s' "$R/tp/$g/run.log" | tail -1)"; OKG="$OKG $g"
    elif [ "$GOT" -ge 1 ]; then
        say "1 Throughput $g 일부만 OK (N ${NN}개 중 ${GOT}개.  마지막 값: $(grep -E '^N=[0-9]+ .*img/s' "$R/tp/$g/run.log" | tail -1).  멈춘 곳: $(last "$R/tp/$g/run.log")).  값이 나온 N 까지를 쓴다"
        OKG="$OKG $g"; FAILED="$FAILED tp:$g(N일부)"
    else
        say "1 Throughput $g FAIL ($R/tp/$g/run.log 마지막 줄: $(last "$R/tp/$g/run.log")).  이 비교군의 Accuracy / nsys 는 건너뛴다"; FAILED="$FAILED tp:$g"
    fi
done

# ---- 2. Accuracy (프롬프트 100개, seed 0) ----
PJ=$R/acc/prompts$NPROMPT.json
python3 - "$FW/pfw/imagereward_benchmark_prompts.json" "$PJ" "$NPROMPT" <<'PY' || { say "2 FAIL: 프롬프트 파일을 만들지 못함"; FAILED="$FAILED acc:prompts"; }
import json, sys
d = json.load(open(sys.argv[1]))[:int(sys.argv[3])]
assert len(d) == int(sys.argv[3]), "프롬프트가 모자람"
json.dump(d, open(sys.argv[2], "w"), ensure_ascii=False, indent=1)
PY
SCORE=()
if [ -f "$PJ" ]; then
    if [ -n "$ACC" ] && [ -f "$ACC/img/A/orig/metadata.jsonl" ] && cmp -s "$PJ" "$ACC/prompts$NPROMPT.json"; then
        SCORE+=("A=$ACC/img/A/orig"); say "2 기준 A 의 그림: acc100 것을 씀 ($ACC/img/A/orig)"
        for g in B-4 D1-1; do [ -f "$ACC/img/$g/full/metadata.jsonl" ] && SCORE+=("$g=$ACC/img/$g/full"); done
    else
        say "2 그림 생성 A 시작 (acc100 의 A 그림이 없어서 여기서 만든다, 약 7분)"
        timeout -k 30 $TMO_S $PIN python -m pfw.gen_bench $ARGS8B --cfgs "" --n_samples 1 --chunk $CHUNK --bench_prompts "$PJ" --out_dir "$R/acc/img/A" --run orig > "$R/acc/gen_A.log" 2>&1
        if grep -q "DONE $NPROMPT images" "$R/acc/gen_A.log"; then SCORE+=("A=$R/acc/img/A/orig"); say "2 그림 생성 A OK"
        else say "2 그림 생성 A FAIL ($(last "$R/acc/gen_A.log"))"; FAILED="$FAILED acc:A"; fi
    fi
    for g in $OKG; do
        [ "$g" = "A" ] && continue                                              # A 의 그림은 바로 위에서 정했다
        [ "$g" = "D1-1" ] && [[ " ${SCORE[*]} " == *" D1-1="* ]] && continue    # D1-1 의 그림은 acc100 것이 있다
        setg $g
        say "2 그림 생성 $g 시작 (프롬프트 ${NPROMPT}개, seed 0, 한 번에 ${CHUNK}개)"
        timeout -k 30 $TMO_S $PIN python -m pfwx.launch $LO pfw.gen_bench $ARGS8B --cfgs "" --n_samples 1 --chunk $CHUNK --bench_prompts "$PJ" --out_dir "$R/acc/img/$g" --run full $LAY --norm_backend triton $EX --policy cap:$RT > "$R/acc/gen_$g.log" 2>&1
        if grep -q "DONE $NPROMPT images" "$R/acc/gen_$g.log" && [ -f "$R/acc/img/$g/full/metadata.jsonl" ]; then
            say "2 그림 생성 $g OK   $(grep -h DONE "$R/acc/gen_$g.log" | tail -1 | sed 's/ ->.*//')"; SCORE+=("$g=$R/acc/img/$g/full")
        else
            say "2 그림 생성 $g FAIL ($(last "$R/acc/gen_$g.log"))"; FAILED="$FAILED acc:$g"
        fi
    done
fi
if [[ "${SCORE[0]:-}" == A=* ]] && [ ${#SCORE[@]} -ge 2 ]; then
    say "2 채점 시작 (${#SCORE[@]}개 비교군, ImageReward + CLIP)"
    "$VE" "$S/score_groups_ver03.py" "$R/acc" "${SCORE[@]}" 2>&1 | grep -v -E "Warning|warn" > "$R/acc/score.log"
    [ -s "$R/acc/SUMMARY.txt" ] && say "2 채점 OK" || { say "2 채점 FAIL ($(tail -1 "$R/acc/score.log"))"; FAILED="$FAILED acc:score"; }
else
    say "2 채점 건너뜀: A 와 비교군 하나 이상의 그림이 필요함"; FAILED="$FAILED acc:score"
fi

# ---- 3. nsys (이미지 8장): kernel 이 같이 돈 시간 ----
USE=(); OVL=()
for g in $OKG; do
    [ "$g" = "A" ] && continue                                                 # A 는 kernel 을 한 줄(stream 1개)로만 보낸다. A 의 Usage 는 12/13 에 잰 표가 있다
    setg $g
    say "3 기록 $g 시작 (nsys, 이미지 ${NUSE}장)"
    dcgmi profile --pause > "$R/usage/dcgm_$g.log" 2>&1
    PFW_USAGE_LOG="$R/usage/mem_$g.log" timeout -k 60 $TMO_S nsys profile --trace=cuda --gpu-metrics-devices=$CUDA_VISIBLE_DEVICES --gpu-metrics-set=gb20x --gpu-metrics-frequency=10000 \
        --sample=none --cpuctxsw=none --force-overwrite=true -o "$R/usage/nsys_$g" \
        $PIN python -m pfwx.launch $LO pfw.prune_bench $ARGS8B --norm_backend triton --cfgs "" $LAY $EX --xreps 1 --policies cap:$RT --ns $NUSE --out_dir "$R/usage/out_$g" \
        > "$R/usage/run_$g.log" 2>&1
    dcgmi profile --resume >> "$R/usage/dcgm_$g.log" 2>&1
    if [ -f "$R/usage/nsys_$g.nsys-rep" ] && [ -s "$R/usage/mem_$g.log" ] && grep -q -E "^N=$NUSE .*img/s" "$R/usage/run_$g.log" \
       && nsys export --type=sqlite --force-overwrite=true --output="$R/usage/nsys_$g.sqlite" "$R/usage/nsys_$g.nsys-rep" > "$R/usage/export_$g.log" 2>&1; then
        say "3 기록 $g OK   $(grep -E '^N=' "$R/usage/run_$g.log" | tail -1)"
        USE+=("$g=memlog:$R/usage/nsys_$g.sqlite:$R/usage/mem_$g.log:$NUSE"); OVL+=("$g=$R/usage/nsys_$g.sqlite:$R/usage/mem_$g.log:$NUSE")
    else
        say "3 기록 $g FAIL ($(last "$R/usage/run_$g.log"))"; FAILED="$FAILED nsys:$g"
    fi
done
if [ ${#OVL[@]} -ge 1 ]; then
    say "3 표 만들기 시작 (GPU 를 쓰지 않음, 몇 분)"
    python3 "$S/kernel_overlap_ver01.py" "${OVL[@]}" > "$R/usage/overlap.txt" 2>&1 || { say "3 동시 실행 시간 표 FAIL ($(tail -1 "$R/usage/overlap.txt"))"; FAILED="$FAILED overlap"; }
    python3 "$S/overlap_detail_ver01.py" "${OVL[@]}" > "$R/usage/overlap_detail.txt" 2>&1 || { say "3 자세한 표 FAIL ($(tail -1 "$R/usage/overlap_detail.txt"))"; FAILED="$FAILED detail"; }
    : > "$R/usage/summary.txt"
    for u in "${USE[@]}"; do
        python3 "$S/nsys_usage_ver01.py" "$R/usage" "$u" >> "$R/usage/summary.txt" 2>&1 || { say "3 Usage 표 ${u%%=*} FAIL ($(tail -1 "$R/usage/summary.txt"))"; FAILED="$FAILED usage:${u%%=*}"; }
    done
fi

# ---- 4. 정리 ----
TA="$TA" python3 "$S/asyn_report_ver03.py" "$R" "${D11:-}" > "$R/REPORT.txt" 2>&1 || { say "4 정리 FAIL ($(tail -1 "$R/REPORT.txt"))"; FAILED="$FAILED report"; }
cat "$R/REPORT.txt" | tee -a "$SUM"
MIN=$(( ($(date +%s) - T0) / 60 ))
if [ -z "$FAILED" ]; then
    say "ALL DONE (${MIN}분). 표: $R/REPORT.txt"
    mm "[$(date +%H:%M)] ✅ 성공
1. 제목: $TITLE
2. GPU ${GPU}번, ${MIN}분
3. 결과 (A 대비 배수, N=${NS##*,}): $(grep -E "^\| ${NS##*,} \|" "$R/REPORT.txt" | sed -n '2p' | cut -c1-200)
4. 표: $R/REPORT.txt"
    exit 0
else
    say "끝났지만 실패한 단계가 있음:$FAILED (${MIN}분). 표: $R/REPORT.txt"
    mm "[$(date +%H:%M)] ❌ 일부 실패
1. 제목: $TITLE
2. GPU ${GPU}번, ${MIN}분
3. 실패한 단계:$FAILED
4. 표: $R/REPORT.txt"
    exit 1
fi
