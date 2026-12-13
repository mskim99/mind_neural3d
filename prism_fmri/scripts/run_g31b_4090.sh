#!/bin/bash
# G-31b (12-13 총괄 인계, 사용자 확인 02:14): 찢어짐 없는 LoRA(G-31 공식 방식 정답, ft_off/ft_best.pt = 4,000 step)로 피험자 1 test 104 끝까지 생성 — 새 학습 없음
#  설정 = G-27 관문 B2 얼린 원본 행(5090 run_g27.sh B2)과 같게: 토큰 prism_p10 피험자 1(4090 prism_g28/feat/sub-0001/test/tokens, md5 같음 확인),
#         문장 · 조향 prism_a4/in/s1/{prompt_text,steer}.json(md5 같음), TRELLIS-text-base, seed 42. 바뀌는 것은 --ss_ft 하나
#  104개를 반씩 GPU 0 · 3에 (HALF=a|b) → $G/g31b/glb_<HALF>/<uid>/<uid>.glb. 렌더 · 거리 지표는 로컬, yawsel · tex · CLIP은 stage_gpu_4090.sh
# 사용: HALF=a GPU=0 nohup bash run_g31b_4090.sh > $W/prism_g31/logs/g31b_gen_a.log 2>&1 < /dev/null &
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=$GPU
[ -z "$(others_on_gpu)" ] || { echo "GPU $GPU에 다른 사람 — 멈춤"; exit 1; }
G=$W/prism_g31; TOK=$W/prism_g28/feat/sub-0001/test/tokens; TR=$MG/repo/third_party/TRELLIS; I=$W/prism_a4/in/s1; CPU="taskset -c 5-9,15-19 nice -n 10 ionice -c2 -n7"
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
mkdir -p $G/g31b; L=$G/g31b/half_$HALF.txt
ls $TOK | sed 's/\.npy$//' | sort | awk -v h=$HALF '(h=="a" && NR%2==1) || (h=="b" && NR%2==0)' > $L
echo "=== G-31b 생성 $HALF GPU $GPU 시작 $(date '+%m-%d %H:%M:%S') (서버 시각, 실제 −45분) | $(wc -l < $L)개 | 코드 $(cd $PR && git log -1 --format=%h)"
mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $TOK --gen_names $L --slat_text $I/prompt_text.json --slat_steer $I/steer.json --text_model microsoft/TRELLIS-text-base \
  --ss_ft $G/ft_off/ft_best.pt --seed 42 --out $G/g31b/glb_$HALF 2>&1 | grep -aE "형상 flow 미세조정|GEN_DONE|빈 형상|Error|Traceback" | cut -c1-200
echo "GEN|$HALF|$(ls $G/g31b/glb_$HALF/*/*.glb 2>/dev/null | wc -l) / $(wc -l < $L)|$(date '+%m-%d %H:%M:%S')"
echo "=== G31B_GEN_${HALF}_DONE $(date '+%m-%d %H:%M:%S')"
