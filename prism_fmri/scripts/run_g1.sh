#!/bin/bash
# G-1 (11-30 사용자 확인 18:48, 5090 GPU 0): TRELLIS 형상 단계(이미지판 L sparse structure flow) cross-attention만 "F-3 예측 토큰 → GT 3D 형상"으로 미세조정
#  ① F-3 모델(prism_full/ausvp_app_v384, 고정)로 7명 × 학습 물체 1,300 예측 토큰 (infer_prism.py --split train)
#  ② GT 형상 잠재 1,403개 (v4_train.py encz, 좌표 (x, −z, y)) + 되돌린 IoU 확인 (iouz)
#  ③ 짧은 확인 50 step (bs 4 × 누적 2, 메모리 · 손실) → 4,000 step (V-4 1단계 설정: lr 1e-5 · 토큰 잡음 0.36 · 조건 버림 0.1), 학습 물체 10 % 검증용으로 뺌
#  ④ 피험자 1 · 6 test 104: 형상 잠재(미세조정) → 외형 = F-3와 같은 텍스트판 "a {예측 범주}" + Variational 조향 α(prism_f3/steer_sNN.json) → 방향 보정 → 기준 번들 8지표
#  ⑤ CLIP 생성 범주 판정 (d1_clip.py, CPU) — D-1과 같은 분류기
#  STAGE=all | post (학습 건너뜀), STEPS · BS · ACCUM 바꿀 수 있음. 메모리가 안 되면 SMOKE에서 멈춤
# 사용: nohup bash run_g1.sh > $W/logs/g1.log 2>&1 < /dev/null & disown   (진행: watch -n 1 bash status_g1.sh)
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
STAGE=${STAGE:-all}; G=$W/prism_g1; PY=$W/venv/bin/python; C=$W/prism_full/eval_ausvp_app_v384; CK=$W/prism_full/ausvp_app_v384/model_final.pt
STEPS=${STEPS:-4000}; BS=${BS:-4}; ACCUM=${ACCUM:-2}; TM=microsoft/TRELLIS-text-base; SUBS7="01 02 03 05 06 07 08"; EV="01 06"
F=/home/oem/jhj/fair_eval; V=$F/fair_eval; export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
mkdir -p $G; echo "=== G-1 시작 $(date '+%m-%d %H:%M') | step $STEPS · bs $BS × $ACCUM | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음 ("$5")"}') | 모델 $(md5sum < $CK | cut -c1-8) | 코드 $(cd $PR && git log --oneline -1 | cut -c1-50)"
for n in $EV; do for f in $C/infer/s$n/sub-00${n}_keep/tokens $C/text/s$n/prompt.json $W/prism_f3/steer_s$n.json; do [ -e $f ] || { echo "없음 $f — 멈춤"; exit 1; }; done; done
wait_gpu_free g1
# ---- ① 학습 물체 예측 토큰 (7명)
cd $W/run
for n in $SUBS7; do d=$G/infer_train/sub-00${n}_keep
  [ $(ls $d/tokens 2>/dev/null | wc -l) -ge 1300 ] || $PY $PR/infer_prism.py --repo $W/MinD-3D --data_root $DR --ckpt $CK --subs sub-00$n --split train --out $G/infer_train > $W/logs/g1_infer_s$n.log 2>&1
  echo "INFER|s$n train|토큰 $(ls $d/tokens 2>/dev/null | wc -l) | $(grep -aoE '범주 정확도 [0-9.]+' $W/logs/g1_infer_s$n.log 2>/dev/null | tail -1) | $(date +%H:%M:%S)"
done
# ---- ② GT 형상 잠재 + 되돌린 IoU
mgpy $PR/v4_train.py encz --tgt $TGT --out $G/zgt | grep -aE "ENCZ_DONE|Error|Traceback"
mgpy $PR/v4_train.py iouz --tgt $TGT --out $G/zgt --limit 64 | grep -aE "IOUZ_DONE|Error|Traceback"
DATA=$(for n in $SUBS7; do printf "%s," $G/infer_train/sub-00${n}_keep; done)
# ---- ③ 짧은 확인 → 4,000 step
if [ $STAGE = all ]; then
  if [ ! -f $G/smoke/OK ]; then
    mgpy $PR/v4_train.py train --cond tok --data $DATA --z $G/zgt --out $G/smoke --steps 50 --bs $BS --accum $ACCUM --hold 0.1 --val_every 50 --save 50 > $W/logs/g1_smoke.log 2>&1
    if grep -q TRAIN_DONE $W/logs/g1_smoke.log; then touch $G/smoke/OK; echo "SMOKE OK | $(grep -aE '^\[train tok\]' $W/logs/g1_smoke.log | tail -1)"
    else echo "SMOKE 실패 — 멈춤"; grep -aE "OutOfMemory|Error|Traceback" $W/logs/g1_smoke.log | tail -3; exit 1; fi
  fi
  [ -f $G/ft/ft_$STEPS.pt ] || { echo "=== 학습 $(date +%H:%M:%S)"; mgpy $PR/v4_train.py train --cond tok --data $DATA --z $G/zgt --out $G/ft --steps $STEPS --bs $BS --accum $ACCUM --hold 0.1 --save $((STEPS / 2)),$STEPS > $W/logs/g1_train.log 2>&1; }
  echo "TRAIN|$(grep -aE '^\[train tok\]' $W/logs/g1_train.log | tail -1)"; grep -aE "Error|Traceback" $W/logs/g1_train.log | tail -2
fi
[ -f $G/ft/ft_$STEPS.pt ] || { echo "체크포인트 없음 — 멈춤"; exit 1; }
# ---- ④ 평가 (피험자 1 · 6)
for n in $EV; do S=sub-00$n; I=$C/infer/s$n/${S}_keep; O=$G/gen/s$n; E=yaw_g1_s$n; Y=$G/yaw_s$n; mkdir -p $O $Y
  echo "=== s$n 형상 · 외형 $(date +%H:%M:%S)"
  mgpy $PR/v4_train.py genz --cond tok --ckpt $G/ft/ft_$STEPS.pt --data $I --out $O/z | grep -aE "GENZ_DONE|Error|Traceback"
  [ $(ls $O/glb/*/*.glb 2>/dev/null | wc -l) -ge 104 ] || mgpy $PR/trellis_tools.py gen --ss_z $O/z --slat_text $C/text/s$n/prompt.json --slat_steer $W/prism_f3/steer_s$n.json --text_model $TM --out $O/glb 2>&1 | grep -aE "GEN_DONE|조향|Error|없음"
  echo "GLB|s$n|$(ls $O/glb/*/*.glb 2>/dev/null | wc -l)|$(date +%H:%M:%S)"
  if [ ! -f $Y/yawsel.json ]; then ls $O/glb/*/*.glb > $Y/list.txt
    $FE_BLENDER -b -t 4 -P $V/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
      --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -5
    freewait 6000; mgpy $PR/trellis_tools.py yawsel --frames $Y/render --pred $I/tokens --out $Y --nview 12 | grep -E "YAWSEL_DONE|Error|없음"; fi
  [ $(ls $Y/glb/*/*.glb 2>/dev/null | wc -l) -ge 104 ] || $PY $PR/yaw_apply.py --glb $O/glb --sel $Y/yawsel.json --out $Y/glb | grep -o "YAWAPPLY_DONE [0-9]*개"
  [ -f $V/out/$E/values.txt ] || bash $V/run_eval.sh $E $Y/glb glb 0 > $F/logs/eval_$E.log 2>&1
  echo "CV|g1_s$n | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/$E/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
done
# ---- ⑤ CLIP 생성 범주 (CPU)
mgpy $PR/d1_clip.py --out $W/d1_clip --dirs g1_s01=$V/out/yaw_g1_s01/render_R2 g1_s06=$V/out/yaw_g1_s06/render_R2 f3st_s01=$V/out/yaw_f3st_s01/render_R2 f3st_s06=$V/out/yaw_f3st_s06/render_R2 2>&1 | grep -aE "CLIP_DONE|ALL_DONE|Error"
echo "=== G1_DONE $(date +%H:%M:%S)"
