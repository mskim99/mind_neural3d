#!/bin/bash
# G-12 평가 (12-08, 5090 GPU 0, 총괄 인계 · 사용자 확인 12-07 22:17) — 생성 없음, run_g12_yawchk.sh(기준 격자 렌더 + 뷰 0 · 3 · 4 yawsel) 뒤
#  방향: 뷰 3 토큰(프레임 96, 자극 방위 +180°)의 기준 격자 yawsel 결과에서 180을 뺌 → 30° 격자 그대로, 부호와 무관, 추가 렌더 없음
#   뷰 0(OFF = 부호 확인 결과 ±71.25) · 뷰 4(±215.6)는 일치 확인용
#  → yaw_apply → 8지표 + CLIP → g12.tar (E-2 물체별 거리 · CLIP 같이)
# 사용: OFF=71.25 nohup bash .../run_g12_eval.sh > /home/oem/jhj/MinD-3D++/logs/g12_eval.log 2>&1 < /dev/null & disown
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
: ${OFF:?OFF 필요}
T=$W/prism_g12; IN=$T/in; GL=$IN/gen; PY=$W/venv/bin/python; Y=$T/yaw
F=/home/oem/jhj/fair_eval; V=$F/fair_eval; export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
cnt() { ls $1/*/*.glb 2>/dev/null | wc -l; }
echo "=== G-12 평가 시작 $(date '+%m-%d %H:%M:%S') | OFF $OFF | 코드 $(cd $PR && git log -1 --format=%h)"
mkdir -p $Y/final
Y=$Y OFF=$OFF $PY $PR/scripts/g12_yawfinal.py
wait_gpu_free g12
[ $(cnt $T/yawg) -ge 104 ] || $PY $PR/yaw_apply.py --glb $GL --sel $Y/final/yawsel.json --out $T/yawg | grep -o "YAWAPPLY_DONE.*"
E=g12_s1_6view; echo "EVAL|start|$(date +%H:%M:%S)"
[ -f $V/out/$E/values.txt ] || bash $V/run_eval.sh $E $T/yawg glb 0 > $F/logs/eval_$E.log 2>&1
mkdir -p $T/clip; mgpy $PR/d1_clip.py --out $T/clip --dirs g12=$V/out/$E/render_R2 2>&1 | grep -aE "CLIP_DONE|Error" | tail -1
cp $V/out/$E/values.txt $T/values_g12.txt; cp $V/out/$E/dist_perobj.csv $T/dist_perobj_g12.csv
cp $V/out/e2_s1_today/values.txt $T/values_e2.txt; cp $V/out/e2_s1_today/dist_perobj.csv $T/dist_perobj_e2.csv; cp $W/prism_e2/clip/e2.json $T/clip/e2.json
echo "CV|g12 | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/$E/values.txt | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
(cd $W && tar cf $T/g12.tar prism_g12/values_*.txt prism_g12/dist_perobj_*.csv prism_g12/yaw/*/yawsel.json prism_g12/clip prism_g12/in/iou.json prism_g12/in/diag.json) && (cd $V/out && tar rf $T/g12.tar $E/render_R2/*/0.png 2>/dev/null)
echo "=== G12_DONE $(date +%H:%M:%S)"
