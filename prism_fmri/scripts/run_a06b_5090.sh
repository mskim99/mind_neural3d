#!/bin/bash
# A06 정정 (총괄 12-15 23:30: 사용자 최종 결정 12-09 17:02 β = 0.6, 인계의 β 1은 총괄 실수): 피험자 1 seed 42를 β 0.6으로 다시
#  조향 = steer_b06.json (steer_b1.json에서 밝기 갈래 alpha만 1.0 → 0.6, 구성은 prism_g20k/from4090/runs_s3_b06_0.6.json과 같음)
#  순서: ① 생성(Base와 같은 1단계 LoRA · 텍스트판 · 문장, 바뀌는 것은 조향 json) → ② 정성용 렌더(방향 = Base seed 42 yawsel, 평가 R2 0번 뷰와 같은 카메라 · 조명 · --metallic0, 빠진 것 없을 때까지 다시)
#   → ③ 8지표 대기열(같은 yawsel을 미리 넣어 12방위 렌더 건너뜀)
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=0
B=$W/prism_a06; I=$W/prism_s3/s1; TOK=$W/prism_p16/in/s1/tokens; FT1=$W/prism_p16/in/s1/ft_best.pt; TR=$MG/repo/third_party/TRELLIS; TM=microsoft/TRELLIS-text-base
V=/home/oem/jhj/fair_eval/fair_eval; BL=$W/tools/blender-4.2.3-linux-x64/blender
CPU="taskset -c 6-11,18-23 nice -n 10 ionice -c2 -n7"
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
ts() { date '+%m-%d %H:%M:%S'; }
S=42; O=$B/gen/b06_s$S; YS=$W/prism_a03/yaw/base_s42/yawsel.json
echo "=== A06 β 0.6 시작 $(ts) | 코드 $(cd $PR && git log -1 --format=%h)"
for try in 1 2 3 4 5; do [ $(ls $O/*/*.glb 2>/dev/null | wc -l) = 104 ] && break; wait_gpu_free a06b
  mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $TOK --ss_ft $FT1 --slat_text $I/prompt_text.json --slat_steer $B/in/steer_b06.json --text_model $TM --seed $S --save_occ 1 --out $O 2>&1 | grep -aE "미세조정|GEN_DONE|빈 형상|Error|Traceback" | cut -c1-160 | head -4
done
n=$(ls $O/*/*.glb 2>/dev/null | wc -l); echo "GEN|b06_s$S|$n / 104|$(ts)"; [ $n = 104 ] || { echo "생성 수 안 맞음 — 멈춤"; exit 1; }; touch $O/GEN.done
mkdir -p $B/yaw/b06_s$S; cp $YS $B/yaw/b06_s$S/yawsel.json
$CPU $W/venv/bin/python $PR/yaw_apply.py --glb $O --sel $YS --out $B/qual_glb_b06 | grep -o "YAWAPPLY_DONE [0-9]*개"
ls $B/qual_glb_b06/*/*.glb > $B/qual_list_b06.txt
for try in 1 2 3 4 5 6; do m=$(ls $B/qual_r0_b06/*/0.png 2>/dev/null | wc -l); [ $m -ge 104 ] && break
  $CPU $BL -b -t 6 -P $V/scripts/render.py -- --list $B/qual_list_b06.txt --out_root $B/qual_r0_b06 --res 1024 --light 8000 --camera_dist 1.5 --fov 56 --views 0:30 --metallic0 > $B/logs/qual_b06_$try.log 2>&1; done
echo "QUAL|b06_s$S|$(ls $B/qual_r0_b06/*/0.png | wc -l) / 104|$(ts)"; (cd $B && tar cf qual_r0_b06.tar qual_r0_b06)
echo "a06_b06_s$S|$O|$TOK|$B/yaw/b06_s$S|$O/GEN.done|$B/diag/b06_s$S|" > $B/jobs_b06.txt
cd $SD && JOBS=$B/jobs_b06.txt bash run_q5090.sh
echo "=== A06B_DONE $(ts)"
