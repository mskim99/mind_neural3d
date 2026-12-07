#!/bin/bash
# G-7 (12-07, 5090 GPU 0, 총괄 인계 · 사용자 확인 02:08 "G-7 5090 ㄱ", 값 확인 11:5x): 형상 단계 미세조정의 학습 방식을 바꾸면 찢어짐 없이 이득이 남나
#  지금 방식 = ft_A (G-2, Pro6000): cross-attention + norm2 전체, lr 1e-5, 실제 묶음 8, 4,000 step, 토큰 잡음 0.36, 조건 버림 0.1, 학습 물체 10 % 검증, seed 1, S-3 7명 학습 토큰
#  ㉮ lora : cross-attention Q · V 투영에만 LoRA r = α = 64 (B = 0 시작), 나머지 고정, lr 1e-4 (사용자 확인)
#  ㉯ mix  : 대상 층 그대로(lr 1e-5), 묶음마다 절반 = 자극 프레임 0 DINOv2 토큰 ↔ 같은 GT (잡음 없음, 조건 버림 같음) (사용자 확인)
#  둘 다 5090 메모리로 묶음 4 × 누적 2 (= 8, ft_A 8 × 1과 같은 크기)
#  a : ① S-3 7명 학습 토큰(추론만) ② 짧은 확인 50 step × 2 ③ ㉮ → ㉯ 4,000 step ④ G-6과 같은 16개(g3/g3_test16.txt) — 점유 · 생성 · 방향 보정 · 뷰 0 → g7a.tar
#  b <lora|mix> : 1번 test 104개(기준 모델 설정: S-3 토큰 · 같은 문장 · 쌍 1 조향 · seed 42) → 방향 보정 → 8지표 → CLIP → g7b_<방식>.tar
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_g7.sh a > /home/oem/jhj/MinD-3D++/logs/g7a.log 2>&1 < /dev/null & disown
# 진행: watch -n 1 'bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/status_g7.sh'
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
G=$W/prism_g7; I=$W/prism_a4/in; PY=$W/venv/bin/python; TM=microsoft/TRELLIS-text-base; L=$PR/g3; mkdir -p $G
CK=$W/prism_full/aup_app_v384_noshapehead_semblock_nopatch_bank/model_final.pt; Z=$W/prism_v4/zgt; SUBS7="1 2 3 5 6 7 8"
TK=$I/tokens/s1; PT=$I/s1/prompt_text.json; ST=$I/s1/steer.json; STEPS=${STEPS:-4000}
F=/home/oem/jhj/fair_eval; V=$F/fair_eval; export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
declare -A OPT=([lora]="--lora_r 64 --lora_alpha 64 --lr 1e-4" [mix]="--mix_img 1 --lr 1e-5")
yawfix() {   # G-6과 같음
  local O=$1 Y=$2; mkdir -p $Y; ls $O/*/*.glb > $Y/list.txt
  if [ ! -f $Y/yawsel.json ]; then
    $FE_BLENDER -b -t 4 -P $V/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
      --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -5
    freewait 8000; mgpy $PR/trellis_tools.py yawsel --frames $Y/render --pred $TK --out $Y --nview 12 | grep -E "YAWSEL_DONE|Error|없음"
  fi
  [ -f $Y/yawsel.json ] || { echo "yawsel 실패 $Y — 멈춤"; exit 1; }
  $PY $PR/yaw_apply.py --glb $O --sel $Y/yawsel.json --out $Y/glb | grep -o "YAWAPPLY_DONE [0-9]*개"; }
echo "=== G-7 $1 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h) | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음 ("$5")"}')"
for f in $CK $ST $PT $L/g3_test16.txt; do [ -f $f ] || { echo "없음 $f — 멈춤"; exit 1; }; done
[ $(ls $Z/*.npy | wc -l) -ge 1403 ] || { echo "zgt 모자람 — 멈춤"; exit 1; }
if [ "$1" = a ]; then
  wait_gpu_free g7a; cd $W/run
  for k in $SUBS7; do d=$G/infer_train/sub-000${k}_keep   # ① (G-2 ①과 같은 명령)
    [ $(ls $d/tokens 2>/dev/null | wc -l) -ge 1300 ] || $PY $PR/infer_prism.py --repo $W/MinD-3D --data_root $DR --ckpt $CK --subs sub-000$k --split train --perceptive keep --out $G/infer_train > $W/logs/g7_infer_s$k.log 2>&1
    echo "INFER|s0$k train|토큰 $(ls $d/tokens 2>/dev/null | wc -l) | $(grep -aoE '범주 정확도 [0-9.]+' $W/logs/g7_infer_s$k.log 2>/dev/null | tail -1) | $(date +%H:%M:%S)"
    [ $(ls $d/tokens 2>/dev/null | wc -l) -ge 1300 ] || { echo "학습 토큰 모자람 s0$k — 멈춤"; exit 1; }
  done
  DATA=$(for k in $SUBS7; do printf "%s," $G/infer_train/sub-000${k}_keep; done)
  for m in lora mix; do   # ② · ③
    if [ ! -f $G/smoke_$m/OK ]; then
      mgpy $PR/v4_train.py train --cond tok --data $DATA --z $Z --out $G/smoke_$m --steps 50 --bs 4 --accum 2 --hold 0.1 --val_every 50 --save 50 ${OPT[$m]} > $W/logs/g7_smoke_$m.log 2>&1
      grep -q TRAIN_DONE $W/logs/g7_smoke_$m.log && { touch $G/smoke_$m/OK; echo "SMOKE|$m OK | $(grep -aE '^\[train\]' $W/logs/g7_smoke_$m.log | cut -c1-260) | $(grep -aE '^\[train ' $W/logs/g7_smoke_$m.log | tail -1 | cut -c1-200)"; } || { echo "SMOKE|$m 실패 — 멈춤"; grep -aE "OutOfMemory|Error|Traceback" $W/logs/g7_smoke_$m.log | tail -3; exit 1; }
    fi
  done
  for m in lora mix; do
    echo "TRAIN|$m|start|$(date +%H:%M:%S)"
    [ -f $G/ft_$m/ft_$STEPS.pt ] || mgpy $PR/v4_train.py train --cond tok --data $DATA --z $Z --out $G/ft_$m --steps $STEPS --bs 4 --accum 2 --hold 0.1 --save $((STEPS / 2)),$STEPS ${OPT[$m]} > $W/logs/g7_train_$m.log 2>&1
    echo "TRAIN|$m|end|$(grep -aE '^\[train ' $W/logs/g7_train_$m.log | tail -1 | cut -c1-200)|$(date +%H:%M:%S)"; grep -aE "Error|Traceback" $W/logs/g7_train_$m.log | tail -2
    [ -f $G/ft_$m/ft_$STEPS.pt ] || { echo "체크포인트 없음 $m — 멈춤"; exit 1; }
  done
  for m in lora mix; do O=$G/a/$m; X="--ss_ft $G/ft_$m/ft_$STEPS.pt"   # ④ G-6 ㉮와 같은 16개 절차
    wait_gpu_free g7a_$m; freewait 22000
    [ $(ls $O/ss/occ 2>/dev/null | wc -l) -ge 16 ] || mgpy $PR/trellis_tools.py ss --pred $TK --names $L/g3_test16.txt --ss_noise cpu --bs 1 --seed 42 $X --out $O/ss 2>&1 | grep -aE "SS_DONE|형상 flow|Error|Traceback"
    [ $(ls $O/glb/*/*.glb 2>/dev/null | wc -l) -ge 16 ] || mgpy $PR/trellis_tools.py gen --pred $TK --gen_names $L/g3_test16.txt --slat_text $PT --slat_steer $ST \
      --text_model $TM $X --seed 42 --out $O/glb 2>&1 | grep -aE "GEN_DONE|형상 flow|Error|Traceback|없음"
    yawfix $O/glb $O/yaw
    ls $O/yaw/glb/*/*.glb > $O/list_v0.txt
    $FE_BLENDER -b -t 4 -P $V/scripts/render.py -- --list $O/list_v0.txt --out_root $O/render --res 1024 --light 8000 --camera_dist 1.5 --fov 56 --views 0:30 --metallic0 2>&1 | grep -E "FAIL|DONE" | tail -1
    echo "COND|$m | 점유 $(ls $O/ss/occ | wc -l)/16 · GLB $(ls $O/glb/*/*.glb | wc -l)/16 · 렌더 $(ls $O/render | wc -l)/16 | $(date +%H:%M:%S)"
  done
  cd $W && tar cf $G/g7a.tar $(for m in lora mix; do echo prism_g7/a/$m/ss/occ prism_g7/a/$m/render prism_g7/a/$m/yaw/yawsel.json prism_g7/ft_$m/train_log.csv prism_g7/ft_$m/val_uids.json; done)
  echo "=== G7A_DONE $(date +%H:%M:%S) | $(ls -la $G/g7a.tar | awk '{print $5}')"
elif [ "$1" = a16 ]; then   # 12-07 13:56 사용자: ㉯ 멈춤 → 학습 없이 지정한 방식의 16개 확인만 (a의 ④와 같은 명령)
  m=$2; [ -n "${OPT[$m]}" ] && [ -f $G/ft_$m/ft_$STEPS.pt ] || { echo "방식 확인: $m — 멈춤"; exit 1; }
  O=$G/a/$m; X="--ss_ft $G/ft_$m/ft_$STEPS.pt"; wait_gpu_free g7a16_$m; freewait 22000
  [ $(ls $O/ss/occ 2>/dev/null | wc -l) -ge 16 ] || mgpy $PR/trellis_tools.py ss --pred $TK --names $L/g3_test16.txt --ss_noise cpu --bs 1 --seed 42 $X --out $O/ss 2>&1 | grep -aE "SS_DONE|형상 flow|Error|Traceback"
  [ $(ls $O/glb/*/*.glb 2>/dev/null | wc -l) -ge 16 ] || mgpy $PR/trellis_tools.py gen --pred $TK --gen_names $L/g3_test16.txt --slat_text $PT --slat_steer $ST     --text_model $TM $X --seed 42 --out $O/glb 2>&1 | grep -aE "GEN_DONE|형상 flow|Error|Traceback|없음"
  yawfix $O/glb $O/yaw
  ls $O/yaw/glb/*/*.glb > $O/list_v0.txt
  $FE_BLENDER -b -t 4 -P $V/scripts/render.py -- --list $O/list_v0.txt --out_root $O/render --res 1024 --light 8000 --camera_dist 1.5 --fov 56 --views 0:30 --metallic0 2>&1 | grep -E "FAIL|DONE" | tail -1
  echo "COND|$m | 점유 $(ls $O/ss/occ | wc -l)/16 · GLB $(ls $O/glb/*/*.glb | wc -l)/16 · 렌더 $(ls $O/render | wc -l)/16 | $(date +%H:%M:%S)"
  cd $W && tar cf $G/g7a_$m.tar prism_g7/a/$m/ss/occ prism_g7/a/$m/render prism_g7/a/$m/yaw/yawsel.json prism_g7/ft_$m/train_log.csv prism_g7/ft_$m/val_uids.json
  echo "=== G7A16_DONE $m $(date +%H:%M:%S) | $(ls -la $G/g7a_$m.tar | awk '{print $5}')"
elif [ "$1" = b ]; then
  m=$2; [ -n "${OPT[$m]}" ] && [ -f $G/ft_$m/ft_$STEPS.pt ] || { echo "방식 확인: $m — 멈춤"; exit 1; }
  X="--ss_ft $G/ft_$m/ft_$STEPS.pt"; O=$G/b_$m; E=g7${m}_s01
  wait_gpu_free g7b; freewait 22000
  [ $(ls $O/glb/*/*.glb 2>/dev/null | wc -l) -ge 104 ] || mgpy $PR/trellis_tools.py gen --pred $TK --slat_text $PT --slat_steer $ST --text_model $TM \
    $X --seed 42 --out $O/glb 2>&1 | grep -aE "GEN_DONE|형상 flow|Error|Traceback|없음"
  yawfix $O/glb $O/yaw
  [ -f $V/out/$E/values.txt ] || bash $V/run_eval.sh $E $O/yaw/glb glb 0 > $F/logs/eval_$E.log 2>&1
  echo "CV|$E | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/$E/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
  mgpy $PR/d1_clip.py --out $G/clip --dirs $E=$V/out/$E/render_R2 2>&1 | grep -aE "CLIP_DONE|ALL_DONE|Error"
  mgpy $PR/v8_diag_render.py --glb $O/yaw/glb --out $G/diag/$m 2>&1 | grep -aE "DONE|Error"
  cd $W && tar cf $G/g7b_$m.tar -C / $V/out/$E/values.txt $(ls $V/out/$E/dist_perobj.csv 2>/dev/null) $G/clip $G/diag/$m 2>/dev/null
  echo "=== G7B_DONE $m $(date +%H:%M:%S) | $(ls -la $G/g7b_$m.tar | awk '{print $5}')"
else echo "사용: run_g7.sh a | run_g7.sh a16 <lora|mix> | run_g7.sh b <lora|mix>"; exit 1; fi
