#!/bin/bash
# A66 (방식 변경 12-24 12:13): 7명 학습 모델에서 새 피험자를 피험자 1에만 맞춘 토큰(fit1) → AP(104) → APAC(220) 생성 → 방향 고르기 → 형상 지표(CD · EMD · FPD)만. 전부 GPU 0
#  생성 인자 = A54와 같음(시드 42, 문장 "a {예측 category}", 모듈 · 조향 · 밝기 후처리 없음), 형상 LoRA = A55 피험자 1 ft_best.pt. 끔은 만들지 않음(A54 값)
#  A54 APAC 끔 · 켬 GLB(로컬에서 잰 것)는 chk_apac/{off,on}에 두면 같은 5090에서 거리 지표를 다시 잼(대조)
# 사용: START=1 setsid -f bash run_a66_fit1.sh > logs/run.log
SD=$(cd "$(dirname "$0")/.." && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R0=$W/prism_a66; A=$R0/fit1; TR=$MG/repo/third_party/TRELLIS; PY=$W/venv/bin/python; AN=$W/data/fMRI-Shape/annotations; FT=$W/prism_a55/ft/ft_best.pt; SHAPE=$W/mind_neural3d/prism_fmri/scripts/shape_eval_list.sh
F=/home/oem/jhj/fair_eval; export FE=$F/fair_eval FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
ts() { date '+%m-%d %H:%M:%S'; }
[ "$(md5sum < $FT | cut -c1-8)" = 9d1d6efd ] || { echo "LoRA md5 다름 — 멈춤"; exit 1; }
[ "$START" = 1 ] || { echo "START=1 아님 — 멈춤"; exit 1; }
[ "$(ls $A/tok/ap_on1/tokens | wc -l)$(ls $A/tok/apac_on1/tokens | wc -l)" = 104220 ] || { echo "토큰 부족 — 멈춤"; exit 1; }
mkdir -p $A/logs $A/q; exec 9> $R0/run.lock; echo "기다림(앞 작업 끝날 때까지) $(ts)"; flock 9; wait_gpu_free a66
echo "=== A66 시작 $(ts) | LoRA 9d1d6efd · 피험자 1에만 맞춤 | GPU 0 다른 작업: $(others_on_gpu | tr '\n' ' ')"; mkdir -p $A/logs $A/q
lst() { [ $1 = ap ] && echo $AN/core_test_list.txt || echo $AN/apac_sub0011_list.txt; }
VW=$(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g')
ev() { local k=0 c=$1 N=$2 O=$A/gen/$1 Y=$A/yaw/$1 NM=A66_$1_on1; mkdir -p $Y
  while :; do   # 생성이 끝난 물체부터 12방위 렌더 (쓰는 중인 파일을 피하려고 1분 지난 것만)
    d=0; [ -f $A/q/$c.gen ] && d=1; [ -f $A/q/$c.fail ] && return
    find $O -name '*.glb' $([ $d = 1 ] || echo "-mmin +1") 2>/dev/null | while read g; do u=$(basename $(dirname $g)); [ -f $Y/render/$u/11.png ] || echo $g; done | sort > $Y/list.txt
    if [ -s $Y/list.txt ]; then $FE_BLENDER -b -t 6 -P $FE/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 --views $VW --metallic0 >> $A/logs/yawrender_$c.log 2>&1; else sleep 20; fi
    [ $(ls $Y/render/*/11.png 2>/dev/null | wc -l) = $N ] && break; [ $d = 1 ] && { k=$((k+1)); [ $k -gt 3 ] && { echo "EV|$c|렌더 부족|$(ts)"; return; }; }; done
  [ -f $Y/yawsel.json ] || { wait_gpu_free a66_yaw; mgpy $PR/trellis_tools.py yawsel --trellis_repo $TR --frames $Y/render --pred $A/tok/${c}_on1/tokens --out $Y --nview 12 > $A/logs/yawsel_$c.log 2>&1; }
  [ -f $Y/yawsel.json ] || { echo "EV|$c|방향 고르기 실패|$(ts)"; return; }
  $PY $PR/yaw_apply.py --glb $O --sel $Y/yawsel.json --out $Y/glb > /dev/null; bash $SHAPE $NM $Y/glb $(lst $c) | tail -1
  grep -q "^FPD	" $FE/out/$NM/values.txt && echo "SHAPE|$c|$(ts)" || echo "EV|$c|형상 지표 실패|$(ts)"; }
chk() { for s in off on; do [ -d $R0/chk_apac/$s ] && bash $SHAPE A54_apac_${s}_chk5090 $R0/chk_apac/$s $(lst apac) 220 | tail -1; done; }
(ev ap 104; ev apac 220; chk) & E=$!
for c in ap apac; do O=$A/gen/$c; mkdir -p $O; N=$(wc -l < $(lst $c))
  for try in 1 2 3; do [ $(ls $O/*/*.glb 2>/dev/null | wc -l) = $N ] && break; wait_gpu_free a66_gen
    mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $A/tok/${c}_on1/tokens --slat_text $A/tok/${c}_on1/prompt_text.json --text_model microsoft/TRELLIS-text-base --seed 42 --ss_ft $FT --save_occ 1 --save_slat 1 --out $O >> $A/logs/gen_$c.log 2>&1; done
  n=$(ls $O/*/*.glb 2>/dev/null | wc -l); echo "GEN|$c|$n / $N|$(ts)"; [ $n = $N ] && touch $A/q/$c.gen || touch $A/q/$c.fail; done
wait $E; echo "=== A66_END $(ts)"
