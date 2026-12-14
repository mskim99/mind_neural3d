#!/bin/bash
# P-16 5090: 6:6(피험자 6 대각, 4090 GLB) 방향 보정 12방위 렌더가 102 / 104 폴더(한 폴더는 1뷰)만 만들어져 yawsel 101개 → 빠진 물체만 다시 렌더해 yawsel을 다시 고르고 p16_x6_6b로 다시 잼
#  eval_c 체인이 끝난 뒤(P16_eval_DONE) 실행. 렌더 · 계산 설정은 run_p16_5090.sh eval과 같음
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=0
G=$W/prism_p16; X=$G/x6_6; O=$G/in/s6/glb_lora; Y=$X/yaw2; PY=$W/venv/bin/python; T=$G/in/s6/tokens; E=p16_x6_6b
F=/home/oem/jhj/fair_eval; V=$F/fair_eval; export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
CPU="taskset -c 6-11,18-23 nice -n 10 ionice -c2 -n7"; LK=$W/gpu_heavy.lock
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
glk() { ( flock 9; "$@" ) 9>$LK; }
until grep -q P16_eval_DONE $G/logs/eval_c.log; do sleep 120; done
mkdir -p $Y/render; : > $Y/list_missing.txt
for g in $O/*/*.glb; do u=$(basename $(dirname $g)); if [ $(ls $X/yaw/render/$u/*.png 2>/dev/null | wc -l) -ge 12 ]; then ln -sfn $X/yaw/render/$u $Y/render/$u; else echo $g >> $Y/list_missing.txt; fi; done
echo "다시 렌더 $(wc -l < $Y/list_missing.txt)개 $(date +%H:%M:%S)"
$CPU $FE_BLENDER -b -t 4 -P $V/scripts/render.py -- --list $Y/list_missing.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
  --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -5
echo "렌더 폴더 $(ls $Y/render | wc -l) · 12뷰 미만 $(for d in $Y/render/*; do [ $(ls $d/*.png | wc -l) -lt 12 ] && echo $d; done | wc -l)"
wait_gpu_free p16fix; glk mgpy $PR/trellis_tools.py yawsel --frames $Y/render --pred $T --out $Y --nview 12 | grep -E "YAWSEL_DONE|Error|없음"
[ -f $Y/yawsel.json ] || { echo "yawsel 실패 — 멈춤"; exit 1; }
$CPU $PY $PR/yaw_apply.py --glb $O --sel $Y/yawsel.json --out $Y/glb | grep -o "YAWAPPLY_DONE [0-9]*개"
wait_gpu_free p16fix; [ -f $V/out/$E/values.txt ] || $CPU bash $V/run_eval.sh $E $Y/glb glb 0 > $F/logs/eval_$E.log 2>&1
echo "CV|$E | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/$E/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(date '+%m-%d %H:%M:%S')"
glk mgpy $PR/d1_clip.py --out $G/clip --dirs $E=$V/out/$E/render_R2 2>&1 | grep -aE "CLIP_DONE|Error"
mkdir -p $G/out/$E; cp $V/out/$E/values.txt $V/out/$E/dist_perobj.csv $Y/yawsel.json $G/out/$E/; cp $G/clip/$E.json $G/out/$E/clip.json
(cd $V/out && tar cf $G/out/$E/render0.tar $E/render_R2/*/0.png) && echo "OUT|$E|$(date '+%m-%d %H:%M:%S')"
echo "=== P16_FIX66_DONE $(date '+%m-%d %H:%M:%S')"
