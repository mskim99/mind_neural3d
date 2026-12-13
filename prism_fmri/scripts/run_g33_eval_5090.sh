#!/bin/bash
# G-33 5090 몫 평가 체인: run_g33_5090.sh가 끝까지 생성한 세트(GEN_<세트>.done)를 차례로 방향 보정(세트마다 각자, yawsel --pred = 그 피험자 test 토큰 12방위) → 8지표(run_eval.sh) → CLIP 범주
#  G-27 B2 · G-32 B2와 같은 절차. 순서: s7 frz → s7 lora → s8 frz → s8 lora. 생성이 안 끝났으면 기다림, STOP_lora면 lora 건너뜀
# 사용: nohup bash run_g33_eval_5090.sh > $W/prism_g33/logs/eval_5090.log 2>&1 < /dev/null & disown
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh > /dev/null || exit 1
G=$W/prism_g33; PY=$W/venv/bin/python
F=/home/oem/jhj/fair_eval; V=$F/fair_eval; export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
ts() { date '+%m-%d %H:%M:%S'; }
echo "=== G-33 평가 체인 시작 $(ts) | 코드 $(cd $PR && git log -1 --format=%h)"
for k in 7 8; do for c in frz lora; do
  S=$G/s$k; O=$S/glb_$c; Y=$S/yaw_$c; E=g33_s${k}_$c
  until [ -f $S/GEN_$c.done ] || { [ $c = lora ] && [ -f $S/STOP_lora ]; }; do sleep 60; done
  [ -f $S/STOP_lora ] && [ $c = lora ] && { echo "SKIP|$E|STOP_lora"; continue; }
  mkdir -p $Y; ls $O/*/*.glb > $Y/list.txt
  if [ ! -f $Y/yawsel.json ]; then
    $FE_BLENDER -b -t 4 -P $V/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
      --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -5
    wait_gpu_free g33yaw; freewait 8000; mgpy $PR/trellis_tools.py yawsel --frames $Y/render --pred $S/test/tokens --out $Y --nview 12 | grep -E "YAWSEL_DONE|Error|없음"
  fi
  [ -f $Y/yawsel.json ] || { echo "yawsel 실패 $E — 멈춤"; exit 1; }
  $PY $PR/yaw_apply.py --glb $O --sel $Y/yawsel.json --out $Y/glb | grep -o "YAWAPPLY_DONE [0-9]*개"
  wait_gpu_free g33eval; [ -f $V/out/$E/values.txt ] || bash $V/run_eval.sh $E $Y/glb glb 0 > $F/logs/eval_$E.log 2>&1
  echo "CV|$E | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/$E/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(ts)"
  freewait 6000; mgpy $PR/d1_clip.py --out $G/clip --dirs $E=$V/out/$E/render_R2 2>&1 | grep -aE "CLIP_DONE|Error"
  mkdir -p $G/out/s$k; cp $V/out/$E/values.txt $G/out/s$k/values_$c.txt; cp $V/out/$E/dist_perobj.csv $G/out/s$k/dist_perobj_$c.csv; cp $Y/yawsel.json $G/out/s$k/yawsel_$c.json; cp $G/clip/$E.json $G/out/s$k/clip_$c.json
  (cd $V/out && tar cf $G/out/s$k/render0_$c.tar $E/render_R2/*/0.png) && echo "OUT|$E|$(ts)"
done; done
echo "=== G33_EVAL_DONE $(ts)"
