#!/bin/bash
# FINAL-7 AP · APAC 5090 후처리 (12-06, 총괄 인계 261205 · 사용자 확인 12-05 22:23): 4090이 만든 GLB 648개(prism_final7/apac_in)를 방향 보정 → 지표
#  AP  (sub-0009, core test 104): 8지표(기본 번들 run_eval.sh, 7명 본 평가와 같은 계산) + CLIP 범주
#  APAC(sub-0011, 220): GT 렌더가 없어 형태 지표만(CD · EMD · FPD, shape_eval_list.sh — F-1 · 이전 APAC과 같은 계산)
#  방향 보정: base GLB 12방위 렌더 → yawsel(그 피험자 예측 토큰, GT 안 씀) → base · p1에 같은 회전 (FINAL-7 본 평가와 같음)
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_final7_apac_eval.sh > /home/oem/jhj/MinD-3D++/logs/final7_apac_eval.log 2>&1 < /dev/null & disown
# 진행: watch -n 1 'bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/status_final7_apac_eval.sh'
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
G=$W/prism_final7; I=$G/apac_in; PY=$W/venv/bin/python
F=/home/oem/jhj/fair_eval; V=$F/fair_eval; export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
cnt() { ls $1/*/*.glb 2>/dev/null | wc -l; }
declare -A S=([AP]=sub-0009 [APAC]=sub-0011) N=([AP]=104 [APAC]=220)
for X in AP APAC; do for c in base p1; do [ $(cnt $I/${X}_$c) -eq ${N[$X]} ] || { echo "GLB 모자람 ${X}_$c $(cnt $I/${X}_$c)/${N[$X]} — 멈춤"; exit 1; }; done
  [ $(ls $I/infer/${S[$X]}_as01_keep/tokens | wc -l) -eq ${N[$X]} ] || { echo "토큰 모자람 $X — 멈춤"; exit 1; }; done
[ -f $DR/annotations/apac_sub0011_list.txt ] || { echo "APAC 목록 없음 — 멈춤"; exit 1; }
echo "=== FINAL-7 AP·APAC 평가 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h)"
mkdir -p $G/yaw $G/yawg $G/clip
for X in AP APAC; do
  Y=$G/yaw/$X; TK=$I/infer/${S[$X]}_as01_keep/tokens; mkdir -p $Y
  if [ ! -f $Y/yawsel.json ]; then wait_gpu_free final7_$X; ls $I/${X}_base/*/*.glb > $Y/list.txt
    echo "YAW|$X|render|start|$(date +%H:%M:%S)"
    $FE_BLENDER -b -t 4 -P $V/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
      --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -5
    echo "YAW|$X|render $(find $Y/render -name '*.png' | wc -l)/$((${N[$X]} * 12))|$(date +%H:%M:%S)"
    freewait 6000; mgpy $PR/trellis_tools.py yawsel --frames $Y/render --pred $TK --out $Y --nview 12 | grep -E "YAWSEL_DONE|Error|없음"; fi
  [ -f $Y/yawsel.json ] || { echo "yawsel 없음 $X — 건너뜀"; continue; }
  for c in base p1; do t=${X}_$c; E=final7_$t
    [ $(cnt $G/yawg/$t) -ge ${N[$X]} ] || $PY $PR/yaw_apply.py --glb $I/$t --sel $Y/yawsel.json --out $G/yawg/$t | grep -o "YAWAPPLY_DONE [0-9]*개"
    echo "EVAL|$t|start|$(date +%H:%M:%S)"
    if [ $X = AP ]; then
      wait_gpu_free $E; [ -f $V/out/$E/values.txt ] || bash $V/run_eval.sh $E $G/yawg/$t glb 0 > $F/logs/eval_$E.log 2>&1
      mgpy $PR/d1_clip.py --out $G/clip --dirs $t=$V/out/$E/render_R2 2>&1 | grep -aE "CLIP_DONE|Error" | tail -1
    else [ -f $V/out/$E/values.txt ] || bash $SD/shape_eval_list.sh $E $G/yawg/$t $DR/annotations/apac_sub0011_list.txt; fi
    cp $V/out/$E/values.txt $G/values_$t.txt 2>/dev/null
    echo "CV|$t | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s|dist\|n_objects' $V/out/$E/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"; done; done
(cd $W && tar cf $G/final7_apac.tar prism_final7/values_AP*.txt prism_final7/yaw/AP/yawsel.json prism_final7/yaw/APAC/yawsel.json $(ls -d prism_final7/clip 2>/dev/null) prism_final7/apac_in/infer prism_final7/apac_in/json)
echo "=== FINAL7_APAC_DONE $(date +%H:%M:%S)"
