#!/bin/bash
# G-12 평가 (12-08, 5090 GPU 0, 총괄 인계 · 사용자 확인 12-07 22:17) — 생성 없음, run_g12_yawchk.sh(부호 확인) 뒤
#  방향: 뷰 0 토큰(프레임 38)을 방위 OFF + 0 · 30 · … · 330(고도 30)에서 렌더한 12장과 맞춤 → 고른 칸 k가 곧 프레임 0 기준 방위 30k (기준 절차와 같은 30° 격자)
#   OFF = 부호 확인 결과(같은 방향 +71.25, 반대 −71.25). 뷰 3(+180°)은 기준 격자 렌더 결과에서 180을 빼서 일치율만 적음
#  → yaw_apply → 8지표 + CLIP → g12.tar (E-2 물체별 거리 · 렌더 같이)
# 사용: OFF=71.25 nohup bash .../run_g12_eval.sh > /home/oem/jhj/MinD-3D++/logs/g12_eval.log 2>&1 < /dev/null & disown
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
: ${OFF:?OFF 필요}
T=$W/prism_g12; IN=$T/in; GL=$IN/gen; PY=$W/venv/bin/python; Y=$T/yaw
F=/home/oem/jhj/fair_eval; V=$F/fair_eval; export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
cnt() { ls $1/*/*.glb 2>/dev/null | wc -l; }
echo "=== G-12 평가 시작 $(date '+%m-%d %H:%M:%S') | OFF $OFF | 코드 $(cd $PR && git log -1 --format=%h)"
wait_gpu_free g12
VW=$($PY -c "print(','.join('%.2f:30' % ((float('$OFF') + 30 * k) % 360) for k in range(12)))"); echo "VIEWS|$VW"
if [ ! -d $Y/render_off ] || [ $(ls $Y/render_off | wc -l) -lt 104 ]; then
  $FE_BLENDER -b -t 4 -P $V/scripts/render.py -- --list $Y/list.txt --out_root $Y/render_off --res 512 --light 8000 --camera_dist 1.5 --fov 56 --views $VW --metallic0 2>&1 | grep -E "FAIL" | head -5; fi
freewait 6000; mkdir -p $Y/final
mgpy $PR/trellis_tools.py yawsel --frames $Y/render_off --pred $IN/tokens_view0 --out $Y/final --nview 12 | grep -E "YAWSEL_DONE|Error|없음"
$PY - <<EOF
import json, collections
F = json.load(open('$Y/final/yawsel.json')); V3 = json.load(open('$Y/v3/yawsel.json'))
same = sum(int(F[u]['phi']) == int((V3[u]['phi'] - 180) % 360) for u in F)
near = sum(min(abs(F[u]['phi'] - (V3[u]['phi'] - 180) % 360) % 360, 360 - abs(F[u]['phi'] - (V3[u]['phi'] - 180) % 360) % 360) <= 30 for u in F)
print('일치|뷰 0(OFF 격자) vs 뷰 3 − 180: 같은 칸', same, '/', len(F), '· ±30° 안', near, '| 방위 분포', sorted(collections.Counter(int(F[u]['phi']) for u in F).items()))
EOF
[ $(cnt $T/yawg) -ge 104 ] || $PY $PR/yaw_apply.py --glb $GL --sel $Y/final/yawsel.json --out $T/yawg | grep -o "YAWAPPLY_DONE.*"
E=g12_s1_6view; echo "EVAL|start|$(date +%H:%M:%S)"
[ -f $V/out/$E/values.txt ] || bash $V/run_eval.sh $E $T/yawg glb 0 > $F/logs/eval_$E.log 2>&1
mkdir -p $T/clip; mgpy $PR/d1_clip.py --out $T/clip --dirs g12=$V/out/$E/render_R2 2>&1 | grep -aE "CLIP_DONE|Error" | tail -1
cp $V/out/$E/values.txt $T/values_g12.txt; cp $V/out/$E/dist_perobj.csv $T/dist_perobj_g12.csv
cp $V/out/e2_s1_today/values.txt $T/values_e2.txt; cp $V/out/e2_s1_today/dist_perobj.csv $T/dist_perobj_e2.csv; cp $W/prism_e2/clip/e2.json $T/clip/e2.json
echo "CV|g12 | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/$E/values.txt | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
(cd $W && tar cf $T/g12.tar prism_g12/values_*.txt prism_g12/dist_perobj_*.csv prism_g12/yaw/*/yawsel.json prism_g12/clip prism_g12/in/iou.json prism_g12/in/diag.json) && (cd $V/out && tar rf $T/g12.tar $E/render_R2/*/0.png 2>/dev/null)
echo "=== G12_DONE $(date +%H:%M:%S)"
