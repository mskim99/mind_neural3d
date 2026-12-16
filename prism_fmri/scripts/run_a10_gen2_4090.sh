#!/bin/bash
# A10 생성 일꾼 2판 (12-16): run_a10_gen_4090.sh와 같은 설정 · 같은 명령, 다른 점 두 가지
#  ① 세트(태그)마다 따로 띄움 (그 태그만 담은 runs json) — seed · 토큰 · 문장 · LoRA가 같으므로 물체마다 manual_seed(seed)로 시작해 형상 · 잡음이 같음
#  ② YIELD=1이면 태그 사이에서 로컬 평가의 텍스처 지표 요청($G/q/req_<세트>, done_<세트> 없음)을 비켜 줌(최대 90분) — tex.py가 남은 메모리 15 GB를 기다리기 때문
#  일감 = $G/queue2.txt ("<피험자> <seed>"), 1판 일꾼(queue.txt)이 지금 일을 끝낼 때까지는 GEN_LOCK(GPU별 같은 파일)에서 기다림
# 사용: GPU=0 YIELD=1 nohup bash run_a10_gen2_4090.sh > $W/prism_a10/logs/gen2_g0.log 2>&1 < /dev/null &
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=$GPU
G=$W/prism_a10; TR=$MG/repo/third_party/TRELLIS; TM=microsoft/TRELLIS-text-base; QF=$G/queue2.txt; Q=$G/q
CPU="taskset -c 5-9,15-19 nice -n 10 ionice -c2 -n7"; PY=$W/venv/bin/python; mkdir -p $G/logs $Q
export GEN_LOCK=$G/gen_gpu$GPU.lock
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
now() { date +%s; }; ts() { date '+%m-%d %H:%M:%S'; }
gpufree() { local t0=$(now); while [ -n "$(others_on_gpu)" ]; do [ $(( $(now) - t0 )) -gt 7200 ] && { echo "GPU $GPU에 다른 사람 2시간 — 멈춤 $(ts)"; exit 1; }; sleep 60; done; }
freegb() { df -BG $W | tail -1 | awk '{print $4}' | tr -d G; }
pending() { for r in $Q/req_*; do [ -e "$r" ] || continue; [ -f $Q/done_${r##*/req_} ] || return 0; done; return 1; }
yieldq() { [ "$YIELD" = 1 ] || return 0; local t0=$(now) w=0; while pending && [ $(( $(now) - t0 )) -lt 5400 ]; do [ $w = 0 ] && { echo "비켜 줌|$(ls $Q | tr '\n' ' ' | cut -c1-150)|$(ts)"; w=1; }; sleep 30; done; }
pop() { ( flock 8; l=$(grep -m1 -E '^[0-9]' $QF); [ -n "$l" ] && sed -i "0,/^$l\$/{//d}" $QF; echo "$l" ) 8> $G/queue.lock; }
echo "=== A10 생성 2판 GPU $GPU YIELD ${YIELD:-0} 시작 $(ts) (서버 시각, 실제 KST −45분) | 코드 $(cd $PR && git log -1 --format=%h) | 디스크 $(freegb) GB"
while true; do
  job=$(pop); [ -z "$job" ] && break
  read k SEED <<< "$job"
  case $k in
    1) TK=$W/prism_g28/feat/sub-0001/test/tokens; I=$W/prism_a4/in/s1; FT=$W/prism_g31/ft_off/ft_best.pt;;
    6) TK=$W/prism_g33/s6/test/tokens; I=$W/prism_g33/in/s6; FT=$W/prism_g33/s6/ft/ft_best.pt;;
    8) TK=$G/in/s8/tokens; I=$W/prism_g33/in/s8; FT=$W/prism_p16/in/s8/ft_best.pt;;
    *) echo "모르는 피험자 $k — 건너뜀"; continue;;
  esac
  S=$G/s${k}_$SEED; mkdir -p $S/runs
  for t in none br r384 cx cxsh; do
    [ $(ls $S/raw/$t/*/*.glb 2>/dev/null | wc -l) = 104 ] && { echo "GEN|s$k|seed $SEED|$t|이미 104|$(ts)"; continue; }
    [ $(freegb) -lt 3 ] && { echo "디스크 $(freegb) GB — 멈춤 (일감 $job 되돌림)"; ( flock 8; sed -i "1i $job" $QF ) 8> $G/queue.lock; exit 1; }
    $PY -c "import json,sys; R=json.load(open(sys.argv[1],encoding='utf-8')); json.dump({sys.argv[2]: R[sys.argv[2]]}, open(sys.argv[3],'w',encoding='utf-8'), ensure_ascii=False)" $G/in/s$k/runs_a10.json $t $S/runs/$t.json
    yieldq; gpufree; echo "GEN시작|s$k|seed $SEED|$t|LoRA $(md5sum $FT | cut -c1-8)|조향 $(md5sum $I/steer.json | cut -c1-8)|$(ts)"
    mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $TK --gen_names $G/in/s$k/names.txt --slat_text $I/prompt_text.json --steer_runs $S/runs/$t.json \
      --text_model $TM --ss_ft $FT --seed $SEED --out $S/raw > $S/gen_$t.log 2>&1
    grep -aE "빈 형상|Error|Traceback" $S/gen_$t.log | cut -c1-200 | head -3
    echo "GEN|s$k|seed $SEED|$t|$(ls $S/raw/$t/*/*.glb 2>/dev/null | wc -l) / 104|$(ts)"
  done
  n=$(ls $S/raw/*/*/*.glb 2>/dev/null | wc -l); [ $n = 520 ] && touch $S/GEN.done || echo "생성 수 안 맞음 s$k seed $SEED: $n / 520"
done
echo "=== A10_GEN2_GPU${GPU}_DONE $(ts) | 디스크 $(freegb) GB"
