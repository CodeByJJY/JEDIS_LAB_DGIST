#!/usr/bin/env bash
# ver02: 엔진 인자 오류(qkv_backend) 수정.  그림 생성이 하나라도 실패하면 채점 전에 멈춘다
# B-1 ~ B-4 의 Accuracy 를 N = $NS 마다 잰다 (ImageReward, CLIP).  run_notify 로 감싸서 GPU 1 에서 실행.  약 3.5~4시간.
# N = 엔진에 한꺼번에 넣는 요청 수 (Throughput 실험의 N 과 같은 조건).  N 에 따라 한 step 에 함께 묶이는 요청이 달라져서 그림이 달라질 수 있다.
# 설정은 어젯밤 Throughput / Accuracy 실험과 같다: 기존 venv, 엔진 ver24, KV 공간 구성과 한도는 fw_tp/ 의 값 (B-1 lutpct, B-2 cap, B-3/B-4 + Glue Kernel).
# 그림: ImageReward 프롬프트 100개 x 1장, 모든 비교군 모든 N 에서 seed 0.  마지막 묶음이 N개보다 적으면 채움 요청(채점 안 함)을 붙여 N개를 맞춘다.
# A 는 1장씩이라 N 과 관계가 없으므로 어젯밤 그림(pfw_out/fw_acc_seed0/A/orig)을 그대로 기준으로 쓴다.
# 확인 하나: N=1 이면 요청이 하나씩 계산되므로 B-1, B-2 (원본 norm) 는 A 와 같은 그림 100/100 이 나와야 한다.
# 이 스크립트는 파일을 지우지 않는다 (이전 결과 폴더는 _old_<날짜시각> 으로 이름을 바꿔 둔다).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=${WORK:-$HOME/junyoung/infinity}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
cd "$WORK/Infinity" || exit 1
source env.sh
source fw_common_ver01.sh
NS=${NS:-1,2,4,8,16,32,64,128}; GRPS=${GRPS:-"B-1 B-2 B-3 B-4"}
O=fw_acc_n; keep_old $O; mkdir -p $O
P=pfw_out/fw_acc_n; keep_old $P; mkdir -p $P
S=$O/STATUS.txt; : > $S
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $S; }
VE="$WORK/venv_eval/bin/python"
AREF=pfw_out/fw_acc_seed0/A/orig
[ -f $AREF/metadata.jsonl ] || { say "FAIL: A 의 그림이 없음 ($AREF)"; exit 1; }
LO=$(find_lut orig); LT=$(find_lut triton)
RO=$(cat fw_tp/R_best_orig.txt 2>/dev/null); RT=$(cat fw_tp/R_best_triton.txt 2>/dev/null)
PO=$(cat fw_tp/pct_best_orig.txt 2>/dev/null); PT=$(cat fw_tp/pct_best_triton.txt 2>/dev/null)
read BIG SMALL SMALL_LAST < <(cat fw_tp/layout_best.txt 2>/dev/null)
[ -n "$LO" ] && [ -n "$LT" ] && [ -n "$RO" ] && [ -n "$RT" ] && [ -n "$PO" ] && [ -n "$PT" ] && [ -n "${BIG:-}" ] \
    || { say "FAIL: fw_tp/ 의 설정값이 없음 (R: $RO/$RT, 한도: $PO/$PT, KV: ${BIG:-}/${SMALL:-})"; exit 1; }
SL="--slots $BIG --small_slots $SMALL --small_last ${SMALL_LAST:-8}"
OTHER=$(nvidia-smi --query-gpu=index,utilization.gpu --format=csv,noheader,nounits | awk -F', ' -v g=$CUDA_VISIBLE_DEVICES '$1!=g && $2>10 {print "GPU "$1" 사용률 "$2"%"}')
say "시작 (GPU $CUDA_VISIBLE_DEVICES, 비교군 $GRPS, N=$NS, B-1 lutpct:$PO, B-2 cap:$RO, B-3 lutpct:$PT, B-4 cap:$RT, KV 공간 $BIG+$SMALL)  ${OTHER:+(다른 GPU: $OTHER, Accuracy 는 영향 없음)}"
ARGS=("A=$AREF")
for g in $GRPS; do
    case $g in
        B-1) X="--norm_backend orig --lut $LO --policy lutpct:$PO";;
        B-2) X="--norm_backend orig --policy cap:$RO";;
        B-3) X="--norm_backend triton --lut $LT --policy lutpct:$PT";;
        B-4) X="--norm_backend triton --policy cap:$RT";;
        *) say "$g: 모르는 비교군 -> 건너뜀"; continue;;
    esac
    say "$g 시작: 그림 생성 (N=$NS)"
    $PIN python "$HERE/acc_by_n_ver02.py" $ARGS8B $SL $X --ns $NS --out_dir $P/$g > $O/gen_$g.log 2>&1
    n_ok=$(grep -c "DONE 100 images" $O/gen_$g.log)
    say "$g 그림 생성 끝: N $n_ok개 완료   $(grep -h 'DONE' $O/gen_$g.log | tail -1 | sed 's/ ->.*//')"
    [ "$n_ok" -gt 0 ] || { say "$g FAIL ($O/gen_$g.log 마지막 줄: $(tail -1 $O/gen_$g.log | cut -c1-200)) -> 여기서 멈춤"; exit 1; }
    for d in $P/$g/N*/; do [ -f $d/metadata.jsonl ] && ARGS+=("${g}_$(basename $d)=${d%/}"); done
done
say "채점 시작 (${#ARGS[@]}개 묶음 x 100장, ImageReward, CLIP)"
"$VE" "$HERE/score_groups_ver03.py" $O/score "${ARGS[@]}" 2>&1 | grep -v -i warn > $O/score.log
if [ -s $O/score/csv/2_score_summary.csv ]; then
    "$VE" "$HERE/acc_n_table_ver01.py" $O/score > $O/SUMMARY.txt 2>&1 && say "채점 OK" || say "표 만들기 FAIL ($O/SUMMARY.txt)"
else
    say "채점 FAIL ($O/score.log 마지막 줄: $(tail -1 $O/score.log | cut -c1-200))"
fi
R=$HOME/junyoung/results/$(date +%m%d)_fw_acc_n_RTXPRO5000
keep_old $R; mkdir -p $R/raw
cp -r $O/score/csv $O/SUMMARY.txt $O/STATUS.txt $R/ 2>/dev/null; cp $O/*.log $R/raw/ 2>/dev/null
cat > $R/README.txt <<EOF2
Accuracy, N 별: B-1 ~ B-4 x N = $NS  ($(date '+%Y-%m-%d %H:%M'), 기존 venv, 엔진 ver24, KV 공간 $BIG+$SMALL, B-1 lutpct:$PO, B-2 cap:$RO, B-3 lutpct:$PT, B-4 cap:$RT)
측정 스크립트: run_acc_by_n_ver02.sh / acc_by_n_ver02.py,  채점: score_groups_ver03.py,  표: acc_n_table_ver01.py
ImageReward 프롬프트 100개 x 1장, seed 0.  N = 엔진에 한꺼번에 넣는 요청 수 (마지막 묶음은 채점하지 않는 채움 요청으로 N개를 맞춤).  기준 A = 어젯밤 원본 1장씩 그림.
SUMMARY.txt = N x 비교군 표,  csv/ = 이미지별, 비교군별, 프롬프트별 점수.  그림 파일은 서버의 $PWD/$P 에 있다.
EOF2
( cd $(dirname $R) && tar czf $(basename $R).tgz $(basename $R) )
say "결과 폴더: $R"
say "ALL DONE"
