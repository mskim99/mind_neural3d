#!/bin/bash
# 12-14 5090 평가 대기열 (P-16 · G-34 · A-24): 세 체인이 GPU 0에서 겹쳐 Blender가 중간에 죽고(렌더 빠짐) 생성이 OOM → 평가는 이 대기열 하나가 한 세트씩
#  세트마다: 방향 보정 12방위 렌더(빠진 물체가 없을 때까지 최대 4번, render.py는 끝난 물체 건너뜀) → yawsel(잠금) → yaw_apply → 8지표(run_eval.sh, values.txt가 나올 때까지 최대 3번 — 렌더도 이어서) → CLIP(잠금)
#  yawsel · CLIP · 진단 렌더는 생성 · tex.py와 같은 잠금 파일(gpu_heavy.lock). 설정 · 계산은 run_p16_5090.sh eval · run_a24_5090.sh와 같음
#  작업 줄 = "이름|GLB 폴더|토큰 폴더|방향 보정 폴더|기다릴 파일|추가(a24: 진단 렌더 출력 폴더)|가져올 yawsel.json" — 기다릴 파일이 생길 때까지 기다림
# 사용: JOBS=<작업 목록 파일> nohup bash run_q5090.sh > $W/prism_p16/logs/q.log 2>&1 < /dev/null & disown
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=0
PY=$W/venv/bin/python; F=/home/oem/jhj/fair_eval; V=$F/fair_eval
export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
CPU="taskset -c 6-11,18-23 nice -n 10 ionice -c2 -n7"; LK=$W/gpu_heavy.lock
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
glk() { ( flock 9; "$@" ) 9>$LK; }
ts() { date '+%m-%d %H:%M:%S'; }
missing() { local n=0; for g in $(cat $1); do u=$(basename $(dirname $g)); [ $(ls $2/$u/*.png 2>/dev/null | wc -l) -ge $3 ] || n=$((n + 1)); done; echo $n; }
echo "=== 평가 대기열 시작 $(ts) | 코드 $(cd $PR && git log -1 --format=%h) | 작업 $(grep -c . $JOBS)"
while IFS='|' read -r E O T Y WAITF EXTRA YSRC; do
  [ -z "$E" ] && continue; [ "${E:0:1}" = "#" ] && continue
  [ -f $W/prism_p16/qdone/$E ] && { echo "SKIP|$E"; continue; }
  until [ -z "$WAITF" ] || [ -e "$WAITF" ]; do sleep 120; done
  echo "SET|$E|$(ls $O/*/*.glb 2>/dev/null | wc -l) GLB|$(ts)"
  mkdir -p $Y; [ -n "$YSRC" ] && [ ! -f $Y/yawsel.json ] && cp $YSRC $Y/yawsel.json   # A-24: 다섯 세트가 형상 단계를 공유 → br 세트의 yawsel 하나
  ls $O/*/*.glb > $Y/list.txt; [ $(wc -l < $Y/list.txt) = 104 ] || { echo "GLB 수 안 맞음 $E — 건너뜀"; continue; }
  if [ ! -f $Y/yawsel.json ]; then
    for try in 1 2 3 4; do m=$(missing $Y/list.txt $Y/render 12); [ $m = 0 ] && break; echo "YAWRENDER|$E|빠진 $m|$try"
      $CPU $FE_BLENDER -b -t 4 -P $V/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
        --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -3; done
    m=$(missing $Y/list.txt $Y/render 12); [ $m = 0 ] || { echo "방향 보정 렌더 빠짐 $m — 건너뜀 $E"; continue; }
    for try in 1 2 3; do wait_gpu_free $E; glk mgpy $PR/trellis_tools.py yawsel --frames $Y/render --pred $T --out $Y --nview 12 | grep -E "YAWSEL_DONE|Error|없음"; [ -f $Y/yawsel.json ] && break; sleep 120; done
  fi
  n=$($PY -c "import json;print(len(json.load(open('$Y/yawsel.json'))))" 2>/dev/null); [ "$n" = 104 ] || { echo "yawsel $n개 — 건너뜀 $E"; continue; }
  [ $(ls $Y/glb/*/*.glb 2>/dev/null | wc -l) = 104 ] || $CPU $PY $PR/yaw_apply.py --glb $O --sel $Y/yawsel.json --out $Y/glb | grep -o "YAWAPPLY_DONE [0-9]*개"
  for try in 1 2 3; do [ -f $V/out/$E/values.txt ] && break; wait_gpu_free $E; $CPU bash $V/run_eval.sh $E $Y/glb glb 0 > $F/logs/eval_$E.log 2>&1 || echo "EVAL실패|$E|$try|$(tail -1 $F/logs/eval_$E.log | cut -c1-120)"; done
  nobj=$(grep -E "^R2\|n_objects" $V/out/$E/values.txt 2>/dev/null | awk '{print $2}')
  echo "CV|$E | n $nobj | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/$E/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(ts)"
  [ "$nobj" = 104 ] || { echo "8지표 실패 $E — 건너뜀"; continue; }
  case $E in a24_*) CD_=$(dirname $Y)/clip; s=${E##*_};; g34_*) CD_=$W/prism_g34/clip; s=$E;; *) CD_=$W/prism_p16/clip; s=$E;; esac
  glk mgpy $PR/d1_clip.py --out $CD_ --dirs $s=$V/out/$E/render_R2 2>&1 | grep -aE "CLIP_DONE|Error"
  if [ -n "$EXTRA" ]; then [ "$(ls $EXTRA/*/5.png 2>/dev/null | wc -l)" -ge 104 ] || glk mgpy $PR/v8_diag_render.py --glb $Y/glb --out $EXTRA 2>&1 | grep -aE "DONE|Error"; fi
  mkdir -p $W/prism_p16/qout/$E; cp $V/out/$E/values.txt $V/out/$E/dist_perobj.csv $Y/yawsel.json $W/prism_p16/qout/$E/; cp $CD_/$s.json $W/prism_p16/qout/$E/clip.json
  (cd $V/out && tar cf $W/prism_p16/qout/$E/render0.tar $E/render_R2/*/0.png)
  mkdir -p $W/prism_p16/qdone; touch $W/prism_p16/qdone/$E; echo "OUT|$E|$(ts)"
done < $JOBS
echo "=== Q5090_DONE $(ts)"
