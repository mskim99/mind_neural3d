#!/bin/bash
# A10 (12-16 총괄 인계, 사용자 확인 11:54 "1 ~ 4를 4090에서"): 피질에서 읽은 세밀함이 생성에 실리나 — 조향 세트 다섯 생성 (학습 없음)
#  세트(같은 토큰 · 문장 · seed · 형상 LoRA, 세밀함 α만 다름, 밝기 쌍 없음 = A-24와 같게): none · br(지금 머리) · r384(384 재회귀) · cx(피질) · cxsh(피질 범주 안 섞기)
#  입력 = $G/in/s<k>/runs_a10.json (로컬 a10_prep.py, 바탕 = prism_s3/s<k> 조향과 md5 같은 4090 사본)
#  생성 설정 = Base(G-31c · G-33 LoRA 끝까지 생성과 같은 명령, --slat_steer 대신 --steer_runs 한 번): 토큰 · 문장 · LoRA는 피험자별
#   s1: 토큰 prism_g28/feat/sub-0001/test/tokens · 문장 prism_a4/in/s1 · LoRA prism_g31/ft_off/ft_best.pt(83bb67fb)
#   s6: 토큰 prism_g33/s6/test/tokens · 문장 prism_g33/in/s6 · LoRA prism_g33/s6/ft/ft_best.pt
#   s8: 토큰 prism_a10/in/s8/tokens(5090 prism_g33/s8/test에서, md5 확인) · 문장 prism_g33/in/s8 · LoRA prism_p16/in/s8/ft_best.pt(e1a1d439 = 5090 g33/s8)
#  일감 = $G/queue.txt 한 줄에 "<피험자> <seed>" (위에서부터 꺼냄, 도는 중에 줄을 고쳐 순서 · 빼기 가능). GPU마다 한 개씩 띄움
#  결과 $G/s<k>_<seed>/raw/<태그>/<이름>/<이름>.glb, 520개면 GEN.done (로컬 평가가 이것을 봄)
# 사용: GPU=0 nohup bash run_a10_gen_4090.sh > $W/prism_a10/logs/gen_g0.log 2>&1 < /dev/null &
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=$GPU
G=$W/prism_a10; TR=$MG/repo/third_party/TRELLIS; TM=microsoft/TRELLIS-text-base; QF=$G/queue.txt
CPU="taskset -c 5-9,15-19 nice -n 10 ionice -c2 -n7"; mkdir -p $G/logs
export GEN_LOCK=$G/gen_gpu$GPU.lock
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
now() { date +%s; }; ts() { date '+%m-%d %H:%M:%S'; }
gpufree() { local t0=$(now); while [ -n "$(others_on_gpu)" ]; do [ $(( $(now) - t0 )) -gt 7200 ] && { echo "GPU $GPU에 다른 사람 2시간 — 멈춤 $(ts)"; exit 1; }; sleep 60; done; }
freegb() { df -BG $W | tail -1 | awk '{print $4}' | tr -d G; }
pop() { ( flock 8; l=$(grep -m1 -E '^[0-9]' $QF); [ -n "$l" ] && sed -i "0,/^$l\$/{//d}" $QF; echo "$l" ) 8> $G/queue.lock; }
echo "=== A10 생성 GPU $GPU 시작 $(ts) (서버 시각, 실제 KST −45분) | 코드 $(cd $PR && git log -1 --format=%h) | 디스크 $(freegb) GB"
while true; do
  job=$(pop); [ -z "$job" ] && break
  read k SEED <<< "$job"
  case $k in
    1) TK=$W/prism_g28/feat/sub-0001/test/tokens; I=$W/prism_a4/in/s1; FT=$W/prism_g31/ft_off/ft_best.pt;;
    6) TK=$W/prism_g33/s6/test/tokens; I=$W/prism_g33/in/s6; FT=$W/prism_g33/s6/ft/ft_best.pt;;
    8) TK=$G/in/s8/tokens; I=$W/prism_g33/in/s8; FT=$W/prism_p16/in/s8/ft_best.pt;;
    *) echo "모르는 피험자 $k — 건너뜀"; continue;;
  esac
  S=$G/s${k}_$SEED; mkdir -p $S
  [ $(freegb) -lt 3 ] && { echo "디스크 $(freegb) GB — 멈춤 (일감 $job 되돌림)"; ( flock 8; sed -i "1i $job" $QF ) 8> $G/queue.lock; exit 1; }
  gpufree; echo "GEN시작|s$k|seed $SEED|LoRA $(md5sum $FT | cut -c1-8)|조향 $(md5sum $I/steer.json | cut -c1-8)|$(ts)"
  mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $TK --gen_names $G/in/s$k/names.txt --slat_text $I/prompt_text.json --steer_runs $G/in/s$k/runs_a10.json \
    --text_model $TM --ss_ft $FT --seed $SEED --out $S/raw > $S/gen.log 2>&1
  grep -aE "형상 flow 미세조정|빈 형상|Error|Traceback" $S/gen.log | cut -c1-200 | sort | uniq -c | head -5
  n=$(ls $S/raw/*/*/*.glb 2>/dev/null | wc -l); for t in none br r384 cx cxsh; do echo "GEN|s$k|seed $SEED|$t|$(ls $S/raw/$t/*/*.glb 2>/dev/null | wc -l) / 104|$(ts)"; done
  [ $n = 520 ] && touch $S/GEN.done || echo "생성 수 안 맞음 s$k seed $SEED: $n / 520"
done
echo "=== A10_GEN_GPU${GPU}_DONE $(ts) | 디스크 $(freegb) GB"
