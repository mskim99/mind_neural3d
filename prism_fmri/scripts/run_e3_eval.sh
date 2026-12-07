#!/bin/bash
# E-3 (12-08, 5090 GPU 0, 총괄 인계 · 사용자 확인 12-08 00:46): 4090에서 만든 "Perceptive 그대로(S-3)" 안 1번 test 104개를 E-2와 같은 기준 절차로 평가 — 생성 없음
#  P-10 평가가 끝난 뒤 시작(GPU 0 하나). 방향 선택 = E-3 자체 토큰(yawsel 공유 안 함, 12-07 사용자 규칙)
#  ① sha256 ② 12방위 렌더 → yawsel → yaw_apply ③ 8지표 + CLIP → e3.tar (세 안 비교 P-10 · E-2 · 참고 A-4의 값 · 물체별 거리 · CLIP 같이, 다시 재지 않음)
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_e3_eval.sh > /home/oem/jhj/MinD-3D++/logs/e3_eval.log 2>&1 < /dev/null & disown
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
T=$W/prism_e3; IN=$T/in; GL=$IN/gen; TK=$IN/tokens; PY=$W/venv/bin/python
F=/home/oem/jhj/fair_eval; V=$F/fair_eval; export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
cnt() { ls $1/*/*.glb 2>/dev/null | wc -l; }
echo "=== E-3 평가 걸어 둠 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h)"
until grep -aq "P10_DONE" $W/logs/p10_eval.log 2>/dev/null; do sleep 60; done
echo "=== P-10 끝 확인 → E-3 시작 $(date +%H:%M:%S)"
echo "SHA|tok.sha256|$(cd $IN && sha256sum -c --quiet $IN/tok.sha256 2>&1 | wc -l)줄 불일치 / $(wc -l < $IN/tok.sha256)줄"
echo "SHA|glb.sha256|$(cd $GL && sha256sum -c --quiet $IN/glb.sha256 2>&1 | wc -l)줄 불일치 / $(wc -l < $IN/glb.sha256)줄"
[ $(cnt $GL) -eq 104 ] || { echo "GLB 104 아님 — 멈춤"; exit 1; }
Y=$T/yaw; mkdir -p $Y $T/clip
wait_gpu_free e3
if [ ! -f $Y/yawsel.json ]; then ls $GL/*/*.glb > $Y/list.txt
  $FE_BLENDER -b -t 4 -P $V/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
    --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -5
  freewait 6000; mgpy $PR/trellis_tools.py yawsel --frames $Y/render --pred $TK --out $Y --nview 12 | grep -E "YAWSEL_DONE|Error|없음"; fi
[ -f $Y/yawsel.json ] || { echo "yawsel 없음 — 멈춤"; exit 1; }
[ $(cnt $T/yawg) -ge 104 ] || $PY $PR/yaw_apply.py --glb $GL --sel $Y/yawsel.json --out $T/yawg | grep -o "YAWAPPLY_DONE [0-9]*개"
E=e3_s1; echo "EVAL|start|$(date +%H:%M:%S)"
[ -f $V/out/$E/values.txt ] || bash $V/run_eval.sh $E $T/yawg glb 0 > $F/logs/eval_$E.log 2>&1
mgpy $PR/d1_clip.py --out $T/clip --dirs e3=$V/out/$E/render_R2 2>&1 | grep -aE "CLIP_DONE|Error" | tail -1
cp $V/out/$E/values.txt $T/values_e3.txt; cp $V/out/$E/dist_perobj.csv $T/dist_perobj_e3.csv; cp $V/out/p10_s1/values.txt $T/values_p10.txt; cp $V/out/p10_s1/dist_perobj.csv $T/dist_perobj_p10.csv; cp $W/prism_p10/clip/p10.json $T/clip/p10.json
cp $V/out/e2_s1_today/dist_perobj.csv $T/dist_perobj_e2.csv; cp $V/out/e2_s1_today/values.txt $T/values_e2.txt; cp $W/prism_e2/clip/e2.json $T/clip/e2.json
cp $V/out/a4_s1_p1/dist_perobj.csv $T/dist_perobj_a4_p1.csv; cp $V/out/a4_s1_p1/values.txt $T/values_a4_p1.txt
echo "CV|e3 | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/$E/values.txt | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
(cd $W && tar cf $T/e3.tar prism_e3/values_*.txt prism_e3/dist_perobj_*.csv prism_e3/yaw/yawsel.json prism_e3/clip prism_e3/in/iou.json) && (cd $V/out && tar rf $T/e3.tar $E/render_R2/*/0.png p10_s1/render_R2/*/0.png 2>/dev/null)
echo "=== E3_DONE $(date +%H:%M:%S)"
