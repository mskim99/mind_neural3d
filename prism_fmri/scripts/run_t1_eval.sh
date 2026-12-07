#!/bin/bash
# T-1 (12-07, 5090 GPU 0, 총괄 인계 · 사용자 확인 02:32): 4090에서 만든 1번 쌍 1 세트(prism_t1/in)를 5090의 FINAL-7 1번(A-4 쌍 1)과 같은 절차로 평가 — 생성 없음
#  A-14가 끝난 뒤 시작(GPU 0 하나, 총괄 순서 12-07 14:15)
#  ① sha256 대조 ② 방향 보정: 4090 GLB로 12방위 렌더 → yawsel(같은 S-3 1번 토큰) → yaw_apply
#     (A-4는 조향 없는 base 세트로 고른 방향을 쌍 1에 썼음. 4090에는 쌍 1만 있어 쌍 1로 고름 → A-4 방향과 갈린 물체 수를 따로 셈)
#  ③ 8지표(run_eval.sh) + CLIP 범주 → t1.tar
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_t1_eval.sh > /home/oem/jhj/MinD-3D++/logs/t1_eval.log 2>&1 < /dev/null & disown
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
T=$W/prism_t1; IN=$T/in; GL=$IN/gen/s1_p1/s1_p1; TK=$IN/inputs/tokens; PY=$W/venv/bin/python
F=/home/oem/jhj/fair_eval; V=$F/fair_eval; export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
cnt() { ls $1/*/*.glb 2>/dev/null | wc -l; }
echo "=== T-1 평가 걸어 둠 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h)"
until grep -aqE "A14_DONE|멈춤" $W/logs/a14.log 2>/dev/null || ! pgrep -f run_a14.sh > /dev/null; do sleep 60; done
echo "=== A-14 끝 확인 → T-1 시작 $(date +%H:%M:%S)"
M=$(find $T -name "*.sha256" | head -1)   # 4090이 넘긴 목록이 5090에 없으면(12-07 확인 때 없음) 5090 쪽 값을 적어 둠 → 4090 기록과 로컬에서 대조
if [ -n "$M" ]; then echo "SHA|$M|$(cd $IN && sha256sum -c --quiet $M 2>&1 | wc -l)줄 불일치"; else (cd $IN && find . -type f ! -path "./logs/*" | sort | xargs sha256sum) > $T/sha256_5090.txt; echo "SHA|목록 없음 → 5090 값 $(wc -l < $T/sha256_5090.txt)개 기록 · 목록 자체 $(sha256sum < $T/sha256_5090.txt | cut -c1-12)"; fi
[ $(cnt $GL) -eq 104 ] && [ $(ls $TK | wc -l) -eq 104 ] || { echo "GLB · 토큰 104 아님 — 멈춤"; exit 1; }
Y=$T/yaw; mkdir -p $Y $T/clip
wait_gpu_free t1
if [ ! -f $Y/yawsel.json ]; then ls $GL/*/*.glb > $Y/list.txt
  $FE_BLENDER -b -t 4 -P $V/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
    --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -5
  freewait 6000; mgpy $PR/trellis_tools.py yawsel --frames $Y/render --pred $TK --out $Y --nview 12 | grep -E "YAWSEL_DONE|Error|없음"; fi
[ -f $Y/yawsel.json ] || { echo "yawsel 없음 — 멈춤"; exit 1; }
[ $(cnt $T/yawg) -ge 104 ] || $PY $PR/yaw_apply.py --glb $GL --sel $Y/yawsel.json --out $T/yawg | grep -o "YAWAPPLY_DONE [0-9]*개"
E=t1_s1_p1_4090; echo "EVAL|start|$(date +%H:%M:%S)"
[ -f $V/out/$E/values.txt ] || bash $V/run_eval.sh $E $T/yawg glb 0 > $F/logs/eval_$E.log 2>&1
mgpy $PR/d1_clip.py --out $T/clip --dirs s1_p1_4090=$V/out/$E/render_R2 2>&1 | grep -aE "CLIP_DONE|Error" | tail -1
cp $V/out/$E/values.txt $T/values_4090.txt; cp $V/out/$E/dist_perobj.csv $T/dist_perobj_4090.csv; cp $V/out/a4_s1_p1/dist_perobj.csv $T/dist_perobj_5090.csv 2>/dev/null
cp $W/prism_a4/yaw/s1/yawsel.json $T/yawsel_5090_a4.json
echo "CV|4090 | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/$E/values.txt | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
(cd $W && tar cf $T/t1.tar prism_t1/values_4090.txt prism_t1/sha256_5090.txt prism_t1/dist_perobj_*.csv prism_t1/yaw/yawsel.json prism_t1/yawsel_5090_a4.json prism_t1/clip) && (cd $V/out && tar rf $T/t1.tar $E/render_R2/*/0.png a4_s1_p1/render_R2/*/0.png 2>/dev/null)
echo "=== T1_DONE $(date +%H:%M:%S)"
