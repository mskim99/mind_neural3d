#!/bin/bash
# A54 2단계 (총괄 "2단계 시작" 뒤에만): 새 앞단(A52 피험자 1) 모델, 새 사람 AP(피험자 9) 104개 끔 · 켬 — 생성 → 형상(CD · EMD · FPD) 먼저 → 밝기 후처리 + 8지표
#  생성 = A52와 같은 인자(시드 42, 문장 "a {예측 category}", 모듈 없음, 형상 LoRA = ft_best.pt). 토큰은 AP · APAC 둘 다 만듦(APAC 생성은 4090)
# 사용: START=1 VAR=<P1a|P1b|P2|P1a_P2> setsid -f bash run_a54_ap.sh > logs/ap.log   (CHECK=1이면 입력만 확인하고 끝)
SD=$(cd "$(dirname "$0")/.." && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
A=$W/prism_a54; B=$A/from4090/prism_a52/sub-0001; D=$A/s2; TR=$MG/repo/third_party/TRELLIS; PY=$W/venv/bin/python; DR=$W/data/fMRI-Shape; FT=$B/ft/ft_best.pt
F=/home/oem/jhj/fair_eval; export FE=$F/fair_eval FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=6
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
ts() { date '+%m-%d %H:%M:%S'; }
case $VAR in P1a|P1b|P2|P1a_P2) ;; *) echo "VAR 없음 — 멈춤"; exit 1;; esac
chk() { [ "$(md5sum < $1 | cut -c1-8)" = $2 ] || { echo "md5 다름 $1 — 멈춤"; exit 1; }; }
chk $B/enc/model_final.pt aace5404; chk $PR/prism.py edafa4b0; chk $FT $(grep ' ./prism_a52/sub-0001/ft/ft_best.pt' $A/from4090/MD5.txt | cut -c1-8)
echo "=== A54 AP $(ts) | 코드 $(tr '\n' ' ' < $A/code/COMMIT) | 켬 = $VAR | 인코더 aace5404 · LoRA $(md5sum < $FT | cut -c1-8) | GPU 0 다른 작업: $(others_on_gpu | tr '\n' ' ')"
[ -n "$CHECK" ] && { echo "확인만 하고 끝"; exit 0; }
[ "$START" = 1 ] || { echo "START=1 아님 — 멈춤"; exit 1; }
mkdir -p $D/logs $D/q
# ① 조건 토큰
if [ ! -f $D/tok/dump.json ]; then wait_gpu_free a54_tok
  (cd $W/MinD-3D && OMP_NUM_THREADS=4 $PY $PR/a54_align.py --repo $W/MinD-3D --data_root $DR --ckpt $B/enc/model_final.pt --prism $PR --tgt $W/data/shape_targets --enc $W/weights/LEA_Visual_UKB/ukb_encoder.pt \
    --mode dump --variant $VAR --units ap:sub-0009:core_test_list,apac:sub-0011:apac_sub0011_list --out $D/tok 2>&1 | grep -aE "DUMP|Error|Traceback"); fi
[ -f $D/tok/dump.json ] || { echo "토큰 실패 — 멈춤"; exit 1; }
grep -q "\"variant\": \"$VAR\"" $D/tok/dump.json || { echo "토큰의 방식이 $VAR가 아님 — 멈춤"; exit 1; }
for u in ap_off ap_on apac_off apac_on; do $PY $PR/text_prompts.py --comp $D/tok/$u/components.npz --out $D/tok/$u/prompt_text.json > /dev/null; done
echo "TOK|$(for u in ap_off ap_on apac_off apac_on; do echo -n "$u $(ls $D/tok/$u/tokens | wc -l) "; done)|$(ts)"
# ② 평가 줄 (세트마다 하나, 생성이 끝나면): 12방위 → 방향 → 형상 지표 → 밝기 후처리 + 8지표
ev() { local c=$1 O=$D/gen/$1 Y=$D/yaw/$1 NM=A54_ap_$1; mkdir -p $Y
  until [ -f $D/q/$c.gen ] || [ -f $D/q/$c.fail ]; do sleep 20; done; [ -f $D/q/$c.fail ] && return
  ls $O/*/*.glb > $Y/list.txt
  for try in 1 2; do [ $(ls $Y/render/*/11.png 2>/dev/null | wc -l) -ge 104 ] && break; wait_gpu_free a54_yaw
    $FE_BLENDER -b -t 6 -P $FE/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 > $D/logs/yawrender_$c.log 2>&1; done
  [ -f $Y/yawsel.json ] || { wait_gpu_free a54_yaw; mgpy $PR/trellis_tools.py yawsel --trellis_repo $TR --frames $Y/render --pred $D/tok/ap_$c/tokens --out $Y --nview 12 > $D/logs/yawsel_$c.log 2>&1; }
  [ -f $Y/yawsel.json ] || { echo "EV|$c|방향 고르기 실패|$(ts)"; return; }
  $PY $PR/yaw_apply.py --glb $O --sel $Y/yawsel.json --out $Y/glb > /dev/null
  FE_SKIP_TEX=1 bash $FE/run_eval.sh ${NM}_shape $Y/glb glb 0 > $D/logs/shape_$c.log 2>&1
  echo "SHAPE|$c|$(grep -E '^(CD|EMD|FPD)	' $FE/out/${NM}_shape/values.txt | tr -s ' \t\n' ' ')|$(ts)"; touch $D/q/$c.shape
  AD=$D/pp/$c NM=$NM bash $SD/a15/run_a15.sh base 9 $O $Y/yawsel.json 2>&1 | grep -aE "^(IT|EVAL|===)"
  echo "FULL|$c|$(grep -aE '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)	' $FE/out/$NM/values.txt | tr -s ' \t\n' ' ')|GT $(cat $FE/out/$NM/gt.txt)|$(ts)"; touch $D/q/$c.done; }
rm_marks=$(ls $D/q/*.fail 2>/dev/null); [ -z "$rm_marks" ] || { echo "지난 실패 표시 있음: $rm_marks — 멈춤"; exit 1; }
ev off > $D/logs/ev_off.log 2>&1 & ev on > $D/logs/ev_on.log 2>&1 &
# ③ 생성 (한 줄로)
for c in off on; do O=$D/gen/$c; mkdir -p $O
  for try in 1 2 3; do [ $(ls $O/*/*.glb 2>/dev/null | wc -l) = 104 ] && break; wait_gpu_free a54_gen
    mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $D/tok/ap_$c/tokens --slat_text $D/tok/ap_$c/prompt_text.json --text_model microsoft/TRELLIS-text-base --seed 42 --ss_ft $FT --save_occ 1 --save_slat 1 --out $O >> $D/logs/gen_$c.log 2>&1; done
  n=$(ls $O/*/*.glb 2>/dev/null | wc -l); echo "GEN|$c|$n / 104|$(ts)"; [ $n = 104 ] && touch $D/q/$c.gen || touch $D/q/$c.fail; done
wait; cat $D/logs/ev_off.log $D/logs/ev_on.log | grep -aE "^(SHAPE|FULL|EV)"; echo "=== A54_AP_END $(ts)"
