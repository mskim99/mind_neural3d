#!/bin/bash
# E-2 (12-07, 5090 GPU 0, 총괄 인계 · 사용자 확인 22:17): 4090에서 만든 오늘 모델(P-9 토큰 + 얼린 TRELLIS + 쌍 1 조향) 1번 test 104개를 기준 절차로 평가 — 생성 없음
#  A-15 평가가 끝나고 P-9 토큰 104개가 도착한 뒤 시작(GPU 0 하나). 방향 선택 = E-2 자체 토큰(비교 세트와 구조가 달라 yawsel 공유 안 함, 12-07 사용자 규칙)
#  ① sha256 ② 12방위 렌더 → yawsel → yaw_apply ③ 8지표 + CLIP → e2.tar (비교 세트 A-13 frz_rraw · A-4 s1_p1의 물체별 거리 · CLIP 같이 담음, 다시 재지 않음)
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_e2_eval.sh > /home/oem/jhj/MinD-3D++/logs/e2_eval.log 2>&1 < /dev/null & disown
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
T=$W/prism_e2; IN=$T/in; GL=$IN/gen; TK=$IN/tokens; PY=$W/venv/bin/python
F=/home/oem/jhj/fair_eval; V=$F/fair_eval; export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
cnt() { ls $1/*/*.glb 2>/dev/null | wc -l; }
echo "=== E-2 평가 걸어 둠 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h)"
until grep -aq "A15_DONE" $W/logs/a15.log 2>/dev/null || ! pgrep -f run_a15.sh > /dev/null; do sleep 60; done
echo "=== A-15 끝 확인 $(date +%H:%M:%S) — 토큰 기다림"
until [ $(ls $TK/*.npy 2>/dev/null | wc -l) -ge 104 ]; do sleep 60; done; sleep 30
echo "=== 토큰 104 확인 → E-2 시작 $(date +%H:%M:%S)"
echo "SHA|glb.sha256|$(cd $GL && sha256sum -c --quiet $IN/glb.sha256 2>&1 | wc -l)줄 불일치 / $(wc -l < $IN/glb.sha256)줄"
[ $(cnt $GL) -eq 104 ] || { echo "GLB 104 아님 — 멈춤"; exit 1; }
Y=$T/yaw; mkdir -p $Y $T/clip
wait_gpu_free e2
if [ ! -f $Y/yawsel.json ]; then ls $GL/*/*.glb > $Y/list.txt
  $FE_BLENDER -b -t 4 -P $V/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
    --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -5
  freewait 6000; mgpy $PR/trellis_tools.py yawsel --frames $Y/render --pred $TK --out $Y --nview 12 | grep -E "YAWSEL_DONE|Error|없음"; fi
[ -f $Y/yawsel.json ] || { echo "yawsel 없음 — 멈춤"; exit 1; }
[ $(cnt $T/yawg) -ge 104 ] || $PY $PR/yaw_apply.py --glb $GL --sel $Y/yawsel.json --out $T/yawg | grep -o "YAWAPPLY_DONE [0-9]*개"
E=e2_s1_today; echo "EVAL|start|$(date +%H:%M:%S)"
[ -f $V/out/$E/values.txt ] || bash $V/run_eval.sh $E $T/yawg glb 0 > $F/logs/eval_$E.log 2>&1
mgpy $PR/d1_clip.py --out $T/clip --dirs e2=$V/out/$E/render_R2 2>&1 | grep -aE "CLIP_DONE|Error" | tail -1
cp $V/out/$E/values.txt $T/values_e2.txt; cp $V/out/$E/dist_perobj.csv $T/dist_perobj_e2.csv
cp $V/out/a13_s1_frz_rraw/dist_perobj.csv $T/dist_perobj_a13_rraw.csv; cp $V/out/a13_s1_frz_rraw/values.txt $T/values_a13_rraw.txt; cp $W/prism_a13/clip/frz_rraw.json $T/clip/a13_rraw.json
cp $V/out/a4_s1_p1/dist_perobj.csv $T/dist_perobj_a4_p1.csv; cp $V/out/a4_s1_p1/values.txt $T/values_a4_p1.txt
echo "CV|e2 | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/$E/values.txt | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
(cd $W && tar cf $T/e2.tar prism_e2/values_*.txt prism_e2/dist_perobj_*.csv prism_e2/yaw/yawsel.json prism_e2/clip) && (cd $V/out && tar rf $T/e2.tar $E/render_R2/*/0.png a4_s1_p1/render_R2/*/0.png 2>/dev/null)
echo "=== E2_DONE $(date +%H:%M:%S)"
