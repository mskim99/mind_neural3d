#!/bin/bash
# FINAL-7 s8 방향 선택 다시 (12-06 01:38 yawsel CUDA OOM — s8_p1 생성 · 8지표 렌더와 겹침). s8_p1 생성이 끝난 뒤 렌더 → yawsel → s8_base 방향 보정 · 진단 · 세밀함
# s8_p1 post()는 yawsel.json을 기다리고 있다가 이어서 돈다. s8_base.done은 이미 있음(가짜) → 여기서 yawg를 채움 (evalq가 s8_base에 닿기 전, 4시간 넘게 여유)
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
G=$W/prism_final7; PY=$W/venv/bin/python; SB=$W/prism_branch/subs/s3; F=/home/oem/jhj/fair_eval; V=$F/fair_eval; FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
s=8; t=s8_base; Y=$G/yaw/s8
until grep -aq "GLB|s8_p1" $W/logs/final7.log; do sleep 60; done; echo "s8_p1 생성 끝 $(date +%H:%M:%S)"
ls $G/gen/$t/*/*.glb > $Y/list.txt; echo "list $(wc -l < $Y/list.txt)"
$FE_BLENDER -b -t 4 -P $V/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
  --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -5
echo "render $(ls $Y/render | wc -l) 폴더 · png $(ls $Y/render/*/*.png 2>/dev/null | wc -l)"
freewait 12000; mgpy $PR/trellis_tools.py yawsel --frames $Y/render --pred $SB/sub-0008_keep/tokens --out $Y --nview 12 | grep -E "YAWSEL_DONE|Error|없음"
[ -f $Y/yawsel.json ] || { echo "yawsel 또 실패 — 멈춤"; exit 1; }
$PY $PR/yaw_apply.py --glb $G/gen/$t --sel $Y/yawsel.json --out $G/yawg/$t | grep -o "YAWAPPLY_DONE [0-9]*개"
mgpy $PR/v8_diag_render.py --glb $G/yawg/$t --out $G/diag/$t 2>&1 | grep -aE "DONE|Error"
$PY $PR/v8_react_feat.py --diag $G/diag --sets $t --out $G/react --workers 6 2>&1 | grep -aE "DONE|Error" | tail -1
echo "=== FIX_S8_DONE $(date +%H:%M:%S) yawg $(ls $G/yawg/$t/*/*.glb | wc -l)"
