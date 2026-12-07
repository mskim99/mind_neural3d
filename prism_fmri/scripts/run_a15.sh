#!/bin/bash
# A-15 (12-07, 5090 GPU 0, 총괄 인계 · 사용자 확인 16:52 "a-15도 돌려보자"): 얼린 형상 구조 위에서 외형 단계 조건만 바꿈 — 학습 없음, 1번 test 104 × 2세트
#  형상: 얼린 형상 생성기(--ss_ft 없음) + S-3 1번 토큰(prism_a4/in/tokens/s1) + seed 42 → A-12/A-13 얼린 세트와 같은 구조 (CD로 확인)
#  ㉡ pred : 외형 = 같은 예측 토큰을 그림 조건으로 (--slat_pred = 토큰 폴더, 이미지판 SLat flow, V-8 ㉢ 예측과 같은 경로)
#  ㉢ grey : 외형 = 흑백 정답 프레임 0 토큰 (A-14 prism_a14/dino_grey 그대로)
#  대조 ㉠ = A-13 얼린 세트(frz_base 조향 없음 · frz_rraw fMRI 세밀함 값), 새로 만들지 않음
#  방향 보정: A-13 얼린 형상 yawsel(prism_a13/yaw/yawsel.json, 같은 구조) → 진단 렌더 · 세밀함 → 8지표 + CLIP
#  P-6 ② 평가가 끝난 뒤 시작 (GPU 0 하나)
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_a15.sh > /home/oem/jhj/MinD-3D++/logs/a15.log 2>&1 < /dev/null & disown
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
A=$W/prism_a15; I=$W/prism_a4/in; PY=$W/venv/bin/python; TK=$I/tokens/s1; YS=$W/prism_a13/yaw/yawsel.json; DG=$W/prism_a14/dino_grey
F=/home/oem/jhj/fair_eval; V=$F/fair_eval; export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
cnt() { ls $1/*/*.glb 2>/dev/null | wc -l; }
echo "=== A-15 걸어 둠 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h)"
for f in $YS; do [ -f $f ] || { echo "없음 $f — 멈춤"; exit 1; }; done
[ $(ls $TK | wc -l) -eq 104 ] && [ $(ls $DG/*.npy | wc -l) -ge 104 ] || { echo "토큰 104 아님 — 멈춤"; exit 1; }
until grep -aqE "P6B_DONE|멈춤" $W/logs/p6b_eval.log 2>/dev/null || ! pgrep -f run_p6b_eval.sh > /dev/null; do sleep 60; done
echo "=== P-6 ② 끝 확인 → A-15 시작 $(date +%H:%M:%S)"
mkdir -p $A/gen $A/yawg $A/diag $A/react $A/clip
declare -A SP=([pred]=$TK [grey]=$DG)
for t in pred grey; do
  wait_gpu_free a15_$t; freewait 22000
  echo "GEN|$t|start|$(date +%H:%M:%S)"
  [ $(cnt $A/gen/$t) -ge 104 ] || mgpy $PR/trellis_tools.py gen --pred $TK --slat_pred ${SP[$t]} --seed 42 --out $A/gen/$t 2>&1 | grep -aE "GEN_DONE|형상 flow|Error|Traceback|없음"
  echo "GLB|$t|$(cnt $A/gen/$t)/104|$(date +%H:%M:%S)"
  [ $(cnt $A/gen/$t) -ge 104 ] || { echo "생성 모자람 $t — 건너뜀"; continue; }
done
for t in pred grey; do E=a15_s1_$t
  [ $(cnt $A/gen/$t) -ge 104 ] || continue
  [ $(cnt $A/yawg/$t) -ge 104 ] || $PY $PR/yaw_apply.py --glb $A/gen/$t --sel $YS --out $A/yawg/$t | grep -o "YAWAPPLY_DONE [0-9]*개"
  mgpy $PR/v8_diag_render.py --glb $A/yawg/$t --out $A/diag/$t 2>&1 | grep -aE "DONE|Error"
  $PY $PR/v8_react_feat.py --diag $A/diag --sets $t --out $A/react --workers 6 2>&1 | grep -aE "DONE|Error" | tail -1
  echo "EVAL|$t|start|$(date +%H:%M:%S)"
  [ -f $V/out/$E/values.txt ] || bash $V/run_eval.sh $E $A/yawg/$t glb 0 > $F/logs/eval_$E.log 2>&1
  mgpy $PR/d1_clip.py --out $A/clip --dirs $t=$V/out/$E/render_R2 2>&1 | grep -aE "CLIP_DONE|Error" | tail -1
  cp $V/out/$E/values.txt $A/values_$t.txt 2>/dev/null; cp $V/out/$E/dist_perobj.csv $A/dist_perobj_$t.csv 2>/dev/null
  echo "CV|$t | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/$E/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
done
(cd $W && tar cf $A/a15.tar prism_a15/react prism_a15/diag prism_a15/clip $(ls prism_a15/values_*.txt prism_a15/dist_perobj_*.csv))
echo "=== A15_DONE $(date +%H:%M:%S)"
