#!/bin/bash
# G-1c (12-01 사용자 확인 16:32, 5090 GPU 0, 학습 없음): G-1 미세조정을 덜 적용하면 외형 손해(PSNR)가 줄고 형상 이득은 남나
#  피험자 1 · 6 test 104, G-1b와 같은 원래 경로(gen --pred, F-3 예측 토큰 · seed 42 · 외형 문장 · 조향 α prism_f3/steer_sNN.json)
#  ㉮ mix05: --ss_ft ft_4000.pt --ss_ft_mix 0.5 (미세조정한 192개 키만 θ = 0.5 θ원래 + 0.5 θ미세조정)   ㉯ s2000: --ss_ft ft_2000.pt
#  → 방향 보정(12방위 → yawsel) → 평가 번들 8지표(yaw_g1c<조건>_sNN) → CLIP 생성 범주. 비교 = 같은 5090의 F-3 조향 있음 · G-1b
#  G-1d 생성(GPU)이 끝나면 생성 시작, 뒤처리(CPU 렌더)는 G-1d가 다 끝난 뒤
# 사용: nohup bash run_g1c.sh > $W/logs/g1c.log 2>&1 < /dev/null & disown   (진행: watch -n 1 bash status_g1c.sh)
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
G=$W/prism_g1c; PY=$W/venv/bin/python; C=$W/prism_full/eval_ausvp_app_v384; TM=microsoft/TRELLIS-text-base; EV="01 06"
F=/home/oem/jhj/fair_eval; V=$F/fair_eval; export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home
declare -A OPT=([mix05]="--ss_ft $W/prism_g1/ft/ft_4000.pt --ss_ft_mix 0.5" [s2000]="--ss_ft $W/prism_g1/ft/ft_2000.pt")
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
for f in $W/prism_g1/ft/ft_4000.pt $W/prism_g1/ft/ft_2000.pt; do [ -f $f ] || { echo "없음 $f — 멈춤"; exit 1; }; done
until grep -q "=== 뒤처리" $W/logs/g1d.log 2>/dev/null; do sleep 60; done
echo "=== G-1c 생성 시작 $(date '+%m-%d %H:%M') | 코드 $(cd $PR && git log --oneline -1 | cut -c1-40)"
wait_gpu_free g1c; mkdir -p $G
for n in $EV; do for c in mix05 s2000; do o=$G/$c/s$n/glb
  [ $(ls $o/*/*.glb 2>/dev/null | wc -l) -ge 104 ] || mgpy $PR/trellis_tools.py gen --pred $C/infer/s$n/sub-00${n}_keep/tokens --slat_text $C/text/s$n/prompt.json --slat_steer $W/prism_f3/steer_s$n.json --text_model $TM --out $o ${OPT[$c]} 2>&1 | grep -aE "GEN_DONE|형상 flow|조향|Error|Traceback"
  echo "GLB|$c|s$n|$(ls $o/*/*.glb 2>/dev/null | wc -l)|$(date +%H:%M:%S)"; done; done
until grep -q G1D_DONE $W/logs/g1d.log 2>/dev/null; do sleep 60; done; echo "=== 뒤처리 $(date +%H:%M:%S)"
for n in $EV; do I=$C/infer/s$n/sub-00${n}_keep; for c in mix05 s2000; do Y=$G/$c/s$n/yaw; E=yaw_g1c${c}_s$n; mkdir -p $Y
  if [ ! -f $Y/yawsel.json ]; then ls $G/$c/s$n/glb/*/*.glb > $Y/list.txt
    $FE_BLENDER -b -t 4 -P $V/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
      --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -5
    freewait 6000; mgpy $PR/trellis_tools.py yawsel --frames $Y/render --pred $I/tokens --out $Y --nview 12 | grep -E "YAWSEL_DONE|Error|없음"; fi
  [ $(ls $Y/glb/*/*.glb 2>/dev/null | wc -l) -ge 104 ] || $PY $PR/yaw_apply.py --glb $G/$c/s$n/glb --sel $Y/yawsel.json --out $Y/glb | grep -o "YAWAPPLY_DONE [0-9]*개"
  [ -f $V/out/$E/values.txt ] || bash $V/run_eval.sh $E $Y/glb glb 0 > $F/logs/eval_$E.log 2>&1
  echo "CV|$c|s$n | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/$E/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"; done; done
D=""; for n in $EV; do for c in mix05 s2000; do D="$D g1c_${c}_s$n=$V/out/yaw_g1c${c}_s$n/render_R2"; done; done
mgpy $PR/d1_clip.py --out $W/d1_clip --dirs $D 2>&1 | grep -aE "CLIP_DONE|ALL_DONE|Error"
echo "=== G1C_DONE $(date +%H:%M:%S)"
