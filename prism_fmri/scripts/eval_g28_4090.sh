#!/bin/bash
# G-28 ② 평가 (GPU 일만 — 점유 IoU · 덩어리 · 렌더는 로컬 PC): 피험자 1 test 104, 가이던스 · 후보 고르기 없이 seed 42 하나
#  세트: frz = 얼린 원본 + 지금 조건 토큰 / a_<tag> = ㉮ LoRA(EMA) + Mixed → 입력 맞춤 층 / b_<tag> = ㉯ LoRA(EMA) + 조건 토큰  (tag = best · 4000)
#  MODE=ss   SETS="frz a_best ...": 1단계 구조만 104 → $G/ev/<세트>/ss/<uid>/occ.npy
#  MODE=full SETS="frz a_best b_best": 정성 · 찢어짐 32개(G-7 16 + 나머지 범주 test 순서 앞 2개씩)를 끝까지 — 외형 = 지금 모델 설정(P-10 문장 + β 0.6 조향, seed 42), 형상 단계만 바꿈
#             → $G/ev/<세트>/full/s3_b06/<uid>/<uid>.glb (+ occ.npy)
# 사용: MODE=ss GPU=0 SETS="frz a_best a_4000" nohup bash eval_g28_4090.sh > $W/prism_g28/logs/ev_ss_g0.log 2>&1 < /dev/null &
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=$GPU
[ -z "$(others_on_gpu)" ] || { echo "GPU $GPU에 다른 사람 — 멈춤"; exit 1; }
G=$W/prism_g28; F=$G/feat/sub-0001/test; TR=$MG/repo/third_party/TRELLIS; CPU="taskset -c 5-9,15-19 nice -n 10 ionice -c2 -n7"
PT=$W/prism_p10/in/prompt_text.json; RUNS=$W/prism_a18/in/runs_s3_b06_0.6.json; TM=microsoft/TRELLIS-text-base
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
echo "=== G-28 eval $MODE [$SETS] GPU $GPU 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h)"
for s in $SETS; do
  E=$G/ev/$s; mkdir -p $E
  if [ $s = frz ]; then P=$F/tokens; FT=()
  else k=${s%%_*}; tag=${s#*_}; FT=(--ss_ft $G/ft_$k/ft_$tag.pt); P=$F/tokens
    if [ $k = a ]; then P=$E/cond; [ $(ls $P 2>/dev/null | wc -l) -ge 104 ] || mgpy $PR/v4_train.py adapt --ckpt $G/ft_a/lora_$tag.pt --data $F --out $P --trellis_repo $TR 2>&1 | grep -aE "ADAPT_DONE|Error"; fi
  fi
  if [ $MODE = ss ]; then
    mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $P "${FT[@]}" --ss_only 1 --seed 42 --out $E/ss 2>&1 | grep -aE "형상 flow 미세조정|GEN_DONE|빈 형상|Error|Traceback" | cut -c1-200
    echo "SS|$s|$(ls $E/ss/*/occ.npy 2>/dev/null | wc -l) / 104|$(date +%H:%M:%S)"
  else
    mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $P "${FT[@]}" --gen_names $G/lists/full32.txt --slat_text $PT --steer_runs $RUNS --text_model $TM --seed 42 --save_occ 1 --out $E/full 2>&1 | grep -aE "형상 flow 미세조정|GEN_DONE|빈 형상|Error|Traceback" | cut -c1-200
    echo "FULL|$s|$(ls $E/full/s3_b06/*/*.glb 2>/dev/null | wc -l) / $(wc -l < $G/lists/full32.txt)|$(date +%H:%M:%S)"
  fi
done
echo "=== G28_EVAL_${MODE}_DONE GPU $GPU $(date '+%m-%d %H:%M:%S')"
