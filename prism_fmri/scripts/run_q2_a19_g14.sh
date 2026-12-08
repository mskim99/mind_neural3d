#!/bin/bash
# A-19 · G-14 평가 줄 2 (12-08 13:5x — A-19 인계: 형상이 바뀌었을 수 있어 A-19도 자기 토큰 yawsel. 이전 줄 run_q_a19_g14.sh를 대체)
# (이전 설명) 평가 줄 (12-08, 5090 GPU 0, 총괄 순서 지시 13:51): A-18 세 세트 → A-19 → G-14 세 세트, 한 번에 하나씩
#  A-19가 G-14 세트보다 먼저 와 있으면 A-19 먼저(방향 = P-10 yawsel, 형상 단계 같음). G-14는 세트마다 기준 절차 yawsel(자기 토큰, 없으면 P-10 토큰)
#  run_g14_eval.sh(이전 대기 스크립트)가 살아 있으면 겹치지 않게 기다림(그 스크립트는 사용자가 끔)
# 사용: nohup bash .../run_q_a19_g14.sh > /home/oem/jhj/MinD-3D++/logs/q2_a19_g14.log 2>&1 < /dev/null & disown
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
PY=$W/venv/bin/python; F=/home/oem/jhj/fair_eval; V=$F/fair_eval
export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
YS_P10=$W/prism_p10/yaw/yawsel.json
ready() { local S=$1 G=$1; [ -d $S/gen ] && G=$S/gen; [ $(ls $G/*/*.glb 2>/dev/null | wc -l) -ge 104 ] || return 1; ls $S/*.sha256 2>/dev/null | grep -qi glb; }
# evalset <T 루트> <세트 폴더> <평가 이름> <p10|own>
evalset() { local T=$1 S=$2 E=$3 MODE=$4 s=$(basename $2) G=$2; [ -d $S/gen ] && G=$S/gen; mkdir -p $T/out $T/clip
  local SH=$(ls $S/*.sha256 | grep -i glb | head -1); local bad=$(cd $G && sha256sum -c --quiet $SH 2>&1 | wc -l)
  echo "SET|$E|GLB $(ls $G/*/*.glb | wc -l)|sha 불일치 $bad줄|$(date +%H:%M:%S)"; [ $bad -eq 0 ] || { echo "SET|$E|sha 불일치 — 건너뜀"; touch $T/out/$s.done; return; }
  wait_gpu_free $E; local YSEL=$YS_P10
  if [ $MODE = own ]; then local Y=$T/yaw_$s TK=$S/tokens; [ -d $TK ] || TK=${TK_FALLBACK:-$W/prism_p10/in/tokens}; mkdir -p $Y; echo "SET|$E|토큰 $TK"
    if [ ! -f $Y/yawsel.json ]; then ls $G/*/*.glb > $Y/list.txt
      $FE_BLENDER -b -t 4 -P $V/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
        --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -5
      freewait 6000; mgpy $PR/trellis_tools.py yawsel --frames $Y/render --pred $TK --out $Y --nview 12 | grep -E "YAWSEL_DONE|Error|없음"; fi
    [ -f $Y/yawsel.json ] || { echo "SET|$E|yawsel 없음 — 건너뜀"; return; }; YSEL=$Y/yawsel.json; cp $YSEL $T/out/yawsel_$s.json; fi
  [ $(ls $T/yawg_$s/*/*.glb 2>/dev/null | wc -l) -ge 104 ] || $PY $PR/yaw_apply.py --glb $G --sel $YSEL --out $T/yawg_$s | grep -o "YAWAPPLY_DONE [0-9]*개"
  [ -f $V/out/$E/values.txt ] || bash $V/run_eval.sh $E $T/yawg_$s glb 0 > $F/logs/eval_$E.log 2>&1
  mgpy $PR/d1_clip.py --out $T/clip --dirs $s=$V/out/$E/render_R2 2>&1 | grep -aE "CLIP_DONE|Error" | tail -1
  cp $V/out/$E/values.txt $T/out/values_$s.txt; cp $V/out/$E/dist_perobj.csv $T/out/dist_perobj_$s.csv
  $PY $SD/a17_lstat.py $V/out/$E/render_R2 --json $T/out/L_$s.json
  echo "CV|$E | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/$E/values.txt | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
  touch $T/out/$s.done; local B=$(basename $T)
  (cd $W && tar cf $T/${E}.tar $B/out $B/clip $(ls -d $B/in/$s/*.json 2>/dev/null)) && (cd $V/out && tar rf $T/${E}.tar $E/render_R2/*/0.png)
  echo "=== SET_DONE $E $(date +%H:%M:%S)"; }
echo "=== A-19 · G-14 줄 2 걸어 둠 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h)"
until [ $(ls $W/prism_a18/out/*.done 2>/dev/null | wc -l) -ge 3 ]; do sleep 60; done
while pgrep -f 'run_g14_eval.sh|run_q_a19_g14.sh' > /dev/null; do sleep 60; done
echo "=== A-18 세 세트 끝 · 이전 G-14 대기 스크립트 없음 확인 $(date +%H:%M:%S)"
A19=$W/prism_a19/in/a19; G14=$W/prism_g14
while :; do
  a19_done=0; [ -f $W/prism_a19/out/a19.done ] && a19_done=1
  g_done=$(ls $G14/out/*.done 2>/dev/null | wc -l)
  [ $a19_done = 1 ] && [ $g_done -ge 3 ] && break
  if [ $a19_done = 0 ] && ready $A19; then [ -d $A19/tokens ] || ls -d $W/prism_a19/in/tokens >/dev/null 2>&1 || { echo "A-19 토큰 없음 — 기다림"; sleep 60; continue; }
    TK_FALLBACK=$W/prism_a19/in/tokens evalset $W/prism_a19 $A19 a19_s1 own; continue; fi
  did=0
  for S in $G14/in/*/; do S=${S%/}; s=$(basename $S); [ -f $G14/out/$s.done ] && continue; ready $S || continue
    evalset $G14 $S g14_$s own; did=1; break; done   # 한 세트 뒤 A-19가 왔는지 다시 봄
  [ $did = 1 ] || sleep 60
done
echo "=== Q2_A19_G14_DONE $(date +%H:%M:%S)"
