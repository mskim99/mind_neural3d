#!/bin/bash
# AB-3a (12-11 00:13 사용자 "해봐 일단"): Appearance 기여를 세밀함 진단으로 — 진단 렌더(nvdiffrast, 조명 없음) → 반응 특징(band_hi)
#  세트: base = a18_s3_b06 (기준, yawg) · noA · noP · noS (AB-3 yawg). 학습 · 생성 없음. GPU 0
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_ab3a.sh > /home/oem/jhj/MinD-3D++/logs/ab3a.log 2>&1 < /dev/null & disown
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
PY=$W/venv/bin/python; A=$W/prism_ab3; mkdir -p $A/diag $A/react
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
[ -z "$(others_on_gpu)" ] || { echo "GPU $CUDA_VISIBLE_DEVICES에 다른 사람 — 멈춤"; exit 1; }
declare -A SRC=([base]=$W/prism_a18/yawg_s3_b06 [noA]=$A/yawg_noA [noP]=$A/yawg_noP [noS]=$A/yawg_noS)
echo "=== AB-3a 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h)"
for t in base noA noP noS; do
  echo "SET|$t|GLB $(ls ${SRC[$t]}/*/*.glb | wc -l)|$(date +%H:%M:%S)"
  [ "$(ls $A/diag/$t/*/5.png 2>/dev/null | wc -l)" -ge 104 ] || mgpy $PR/v8_diag_render.py --glb ${SRC[$t]} --out $A/diag/$t 2>&1 | grep -aE "DONE|Error"
done
$PY $PR/v8_react_feat.py --diag $A/diag --sets base,noA,noP,noS --out $A/react --workers 6 2>&1 | grep -aE "DONE|Error" | tail -2
(cd $W && tar cf $A/ab3a.tar prism_ab3/react prism_ab3/diag)
echo "=== AB3A_DONE $(date '+%m-%d %H:%M:%S')"
