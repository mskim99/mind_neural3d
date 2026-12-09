#!/bin/bash
# G-19 완성 생성 26개(qual26, 4090이 보냄) 정성 렌더 (12-09): s0 · s0.01 · s0.02, 세트마다 자기 토큰 12방위 yawsel(1단계가 달라서 각자, 같은 절차)
#  → 768 해상도 방위 0 · 90(고도 30) — G-17 정성과 같은 카메라. GT 렌더는 prism_g17/qr_gt 재사용. GPU 0만, G-19f가 끝난 뒤 시작
# 사용: nohup bash .../run_g19_full26.sh > /home/oem/jhj/MinD-3D++/logs/g19_full26.log 2>&1 < /dev/null &
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
PY=$W/venv/bin/python; V=/home/oem/jhj/fair_eval/fair_eval; BL=$W/tools/blender-4.2.3-linux-x64/blender; F=$W/prism_g19/full26
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
until grep -q G19F_DONE $W/logs/g19f.log; do sleep 30; done
echo "=== G-19 full26 렌더 시작 $(date '+%m-%d %H:%M:%S')"
(cd $F && sha256sum -c glb.sha256 --quiet && echo "SHA OK $(wc -l < glb.sha256)")
for s in s0 s0.01 s0.02; do
  ls $F/$s/*.glb > $F/l12_$s.txt
  $BL -b -t 4 -P $V/scripts/render.py -- --list $F/l12_$s.txt --out_root $F/r12_$s --res 512 --light 8000 --camera_dist 1.5 --fov 56 --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -3
  mgpy $PR/trellis_tools.py yawsel --frames $F/r12_$s --pred $W/prism_g17/tok --out $F/yaw_$s --nview 12 2>&1 | grep -E "YAWSEL_DONE|Error"
  mkdir -p $F/flat_$s; for g in $F/$s/*.glb; do u=$(basename $g .glb); mkdir -p $F/flat_$s/$u; ln -sfn $g $F/flat_$s/$u/$u.glb; done
  $PY $PR/yaw_apply.py --glb $F/flat_$s --sel $F/yaw_$s/yawsel.json --out $F/yawg_$s | grep -o "YAWAPPLY_DONE [0-9]*개"
  ls $F/yawg_$s/*/*.glb > $F/lq_$s.txt
  $BL -b -t 4 -P $V/scripts/render.py -- --list $F/lq_$s.txt --out_root $F/qr_$s --res 768 --light 8000 --camera_dist 1.5 --fov 56 --views 0:30,90:30 --metallic0 2>&1 | grep -E "FAIL|RENDER_DONE"
  echo "SET $s $(ls $F/qr_$s | wc -l) / 26 $(date +%H:%M:%S)"
done
echo "=== G19_FULL26_DONE $(date +%H:%M:%S)"
