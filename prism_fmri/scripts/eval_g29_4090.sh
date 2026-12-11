#!/bin/bash
# G-29 (12-12 총괄 인계, 사용자 확인 04:17) 세트 평가 — G-28 평가(eval_g28_4090.sh)와 같은 방법, 끝까지 생성만 찢어짐 16개(G-7 g3_test16)로
#  세트 이름 = <학습 폴더>_<태그>  → --ss_ft $G/ft_<학습 폴더>/ft_<태그>.pt  (예: step12000_8000, r16_best)
#  MODE=ss   : 피험자 1 test 104 1단계 구조만 (가이던스 · 후보 고르기 없음, seed 42) → $G/ev/<세트>/ss/<uid>/occ.npy
#  MODE=full : 찢어짐 · 정성 16개를 끝까지 (외형 = 지금 모델 설정, 형상 단계만 바꿈) → $G/ev/<세트>/full/s3_b06/<uid>/<uid>.glb
# 사용: MODE=ss GPU=3 SETS="r16_best" bash eval_g29_4090.sh
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=$GPU
[ -z "$(others_on_gpu)" ] || { echo "GPU $GPU에 다른 사람 — 멈춤"; exit 1; }
G=$W/prism_g28; F=$G/feat/sub-0001/test; TR=$MG/repo/third_party/TRELLIS; CPU="taskset -c 5-9,15-19 nice -n 10 ionice -c2 -n7"
PT=$W/prism_p10/in/prompt_text.json; RUNS=$W/prism_a18/in/runs_s3_b06_0.6.json; TM=microsoft/TRELLIS-text-base; LIST=$G/lists/${LIST:-g3_test16.txt}
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
echo "=== G-29 eval $MODE [$SETS] GPU $GPU 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h)"
for s in $SETS; do
  E=$G/ev/$s; mkdir -p $E; k=${s%_*}; tag=${s##*_}; FT=(--ss_ft $G/ft_$k/ft_$tag.pt)
  [ -f $G/ft_$k/ft_$tag.pt ] || { echo "가중치 없음 $G/ft_$k/ft_$tag.pt"; continue; }
  if [ $MODE = ss ]; then
    mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $F/tokens "${FT[@]}" --ss_only 1 --seed 42 --out $E/ss 2>&1 | grep -aE "형상 flow 미세조정|GEN_DONE|빈 형상|Error|Traceback" | cut -c1-200
    echo "SS|$s|$(ls $E/ss/*/occ.npy 2>/dev/null | wc -l) / 104|$(date +%H:%M:%S)"
  else
    mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $F/tokens "${FT[@]}" --gen_names $LIST --slat_text $PT --steer_runs $RUNS --text_model $TM --seed 42 --save_occ 1 --out $E/full 2>&1 | grep -aE "형상 flow 미세조정|GEN_DONE|빈 형상|Error|Traceback" | cut -c1-200
    echo "FULL|$s|$(ls $E/full/s3_b06/*/*.glb 2>/dev/null | wc -l) / $(wc -l < $LIST)|$(date +%H:%M:%S)"
  fi
done
echo "=== G29_EVAL_${MODE}_DONE GPU $GPU $(date '+%m-%d %H:%M:%S')"
