#!/bin/bash
# A-13 (12-05, 5090 GPU 0, 사용자 확인 16:49 "일단 돌려봐"): 원래(얼린) 형상 생성기 + fMRI로 읽은 세밀함 값 — 세밀함이 오르나, 8지표는 얼마나 잃나
#  세트 2개 (1번 test 104개, S-3 토큰 · 같은 문장 · seed 42):
#   frz_base = 얼린 형상 · 조향 없음 (A-12에서 생성한 GLB 그대로 씀)
#   frz_rraw = 얼린 형상 · A-11 r_raw 세밀함 값 (피질 원 신호 · 커널 릿지 예측, mix_r_raw.json 그대로) — 문서 방식 두 문장 임베딩 보간
#  방향 보정: 얼린 형상용 yawsel을 A-4와 같은 방법으로 새로 만듦 (frz_base GLB를 12방위 렌더 → 예측 토큰과 가장 비슷한 방위, GT 안 씀). 외형만 바꾸므로 frz_rraw도 같은 yawsel
#  두 세트 모두: 방향 보정 → 진단 렌더 · 반응 특징(세밀함) → 8지표(공정평가 번들 run_eval.sh) + CLIP 범주
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_a13.sh > /home/oem/jhj/MinD-3D++/logs/a13.log 2>&1 < /dev/null & disown
# 진행: watch -n 1 'bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/status_a13.sh'
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
A=$W/prism_a13; G=$W/prism_a4; I=$G/in; PY=$W/venv/bin/python; TM=microsoft/TRELLIS-text-base; mkdir -p $A/gen $A/yaw $A/yawg $A/diag $A/react $A/clip
TK=$I/tokens/s1; PT=$I/s1/prompt_text.json; MX=$W/prism_a11/mix_r_raw.json; B0=$W/prism_a12/gen/frz_base
F=/home/oem/jhj/fair_eval; V=$F/fair_eval; export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
cnt() { ls $1/*/*.glb 2>/dev/null | wc -l; }
for f in $PT $MX; do [ -f $f ] || { echo "없음 $f — 멈춤"; exit 1; }; done
[ -d $TK ] || { echo "없음 $TK — 멈춤"; exit 1; }
[ $(cnt $B0) -ge 104 ] || { echo "frz_base GLB $(cnt $B0)/104 — 멈춤"; exit 1; }
echo "=== A-13 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h)"
# ① 생성 frz_rraw (얼린 형상 = --ss_ft 없음)
if [ $(cnt $A/gen/frz_rraw) -lt 104 ]; then
  wait_gpu_free a13_gen; freewait 22000
  echo "GEN|frz_rraw|start|$(date +%H:%M:%S)"
  (cd $W/run && mgpy $PR/trellis_tools.py gen --pred $TK --slat_text $PT --slat_mix $MX --text_model $TM --out $A/gen/frz_rraw > $A/gen/frz_rraw.log 2>&1)
  grep -aE "GEN_DONE|임베딩 보간|형상 flow|Error|Traceback" $A/gen/frz_rraw.log | head -4
fi
echo "GLB|frz_rraw|$(cnt $A/gen/frz_rraw)/104|$(date +%H:%M:%S)"
# ② 얼린 형상용 방향 선택 (A-4 run_a4.sh post()와 같은 렌더 · yawsel)
Y=$A/yaw
if [ ! -f $Y/yawsel.json ]; then ls $B0/*/*.glb > $Y/list.txt
  echo "YAW|render|start|$(date +%H:%M:%S)"
  $FE_BLENDER -b -t 4 -P $V/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
    --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -5
  freewait 6000; (cd $W/run && mgpy $PR/trellis_tools.py yawsel --frames $Y/render --pred $TK --out $Y --nview 12) | grep -E "YAWSEL_DONE|Error|없음"
fi
[ -f $Y/yawsel.json ] || { echo "yawsel 없음 — 멈춤"; exit 1; }
# ③ 세트마다: 방향 보정 → 진단 렌더 · 세밀함 → 8지표 · CLIP
for t in frz_base frz_rraw; do
  src=$A/gen/$t; [ $t = frz_base ] && src=$B0; E=a13_s1_$t
  [ $(cnt $A/yawg/$t) -ge 104 ] || $PY $PR/yaw_apply.py --glb $src --sel $Y/yawsel.json --out $A/yawg/$t | grep -o "YAWAPPLY_DONE [0-9]*개"
  mgpy $PR/v8_diag_render.py --glb $A/yawg/$t --out $A/diag/$t 2>&1 | grep -aE "DONE|Error"
  $PY $PR/v8_react_feat.py --diag $A/diag --sets $t --out $A/react --workers 6 2>&1 | grep -aE "DONE|Error" | tail -1
  echo "EVAL|$t|start|$(date +%H:%M:%S)"
  [ -f $V/out/$E/values.txt ] || bash $V/run_eval.sh $E $A/yawg/$t glb 0 > $F/logs/eval_$E.log 2>&1
  mgpy $PR/d1_clip.py --out $A/clip --dirs $t=$V/out/$E/render_R2 2>&1 | grep -aE "CLIP_DONE|Error" | tail -1
  cp $V/out/$E/values.txt $A/values_$t.txt 2>/dev/null
  echo "CV|$t | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/$E/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
  echo "SET_DONE|$t|$(date +%H:%M:%S)"
done
cp $MX $A/mix_r_raw.json
(cd $W && tar cf $A/a13.tar prism_a13/react prism_a13/diag prism_a13/clip prism_a13/values_*.txt prism_a13/yaw/yawsel.json prism_a13/mix_r_raw.json prism_a13/gen/frz_rraw.log)
echo "=== A13_DONE $(date +%H:%M:%S)"
