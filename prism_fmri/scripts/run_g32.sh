#!/bin/bash
# G-32 (12-13, 총괄 인계 · 사용자 확인 11:49): G-27 GT 그림 조건 LoRA와 설정은 같고 정답만 공식 방식 점유(prism_g31occ/voxels_official, 실내 포함)로 바꿔 재학습
#  enc   : 공식 점유 → 형상 VAE 인코더 → $G/zgt (v4_train.py encz) + 복원 IoU 64개 (iouz)
#  train : G-27과 같은 LO(조건 = 자극 프레임 6장 dino 토큰 $G27/gtv, r 32, lr 1e-4, 4,000 step, EMA 0.999, 같은 나눔), --z만 $G/zgt
#  A     : 정답 그림 토큰 1단계 104 + G-7 16개 끝까지 생성 (얼린 원본 · G-27 LoRA는 prism_g27/A 그대로 씀)
#  B     : 피험자 1 fMRI 토큰 1단계 104 + 같은 16개 끝까지 생성 (얼린 · G-27 LoRA 16개는 prism_g27/B2 104개 안에 같은 seed로 있음)
#  iou   : g29_iou.py — GT 두 종류(점 20만 GT · 공식 GT) × 얼린 · G-27 · G-32
#  rend  : 찢어짐 세기용 16개 4방위 렌더 (A · B × 얼린 · G-27 · G-32, 방향 보정 없음, G-27 찢어짐과 같은 카메라)
#  B2    : (찢어짐 통과 시) fMRI 토큰 104 끝까지 생성 → 방향 보정 → 8지표 → CLIP
# 사용: nohup bash .../scripts/run_g32.sh enc train A B iou rend > /home/oem/jhj/MinD-3D++/logs/g32.log 2>&1 < /dev/null & disown
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
G=$W/prism_g32; G27=$W/prism_g27; TGT=$W/data/shape_targets; PY=$W/venv/bin/python; L=$PR/g3
I=$W/prism_a4/in/s1; PT=$I/prompt_text.json; ST=$I/steer.json; TM=microsoft/TRELLIS-text-base; TOK1=$W/prism_p10/in/tokens
OCC=$W/prism_g31occ/voxels_official; TL=$DR/annotations/core_test_list.txt
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
LO="--cond tok --z $G/zgt --lora_r 32 --lora_alpha 32 --lr 1e-4 --bs 4 --accum 2 --p_uncond 0.1 --ema 0.999 --gt_views $G27/gtv --train_uids $G27/lists/train_uids.txt --val_uids $G27/lists/val_uids.txt --val_view 0 --save_best 1 --seed 1"
CK=$G/ft/ft_best.pt
F=/home/oem/jhj/fair_eval; V=$F/fair_eval; export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
yawfix() {   # G-27 B2와 같음
  local O=$1 Y=$2; mkdir -p $Y; ls $O/*/*.glb > $Y/list.txt
  if [ ! -f $Y/yawsel.json ]; then
    $FE_BLENDER -b -t 4 -P $V/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
      --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -5
    freewait 8000; mgpy $PR/trellis_tools.py yawsel --frames $Y/render --pred $TOK1 --out $Y --nview 12 | grep -E "YAWSEL_DONE|Error|없음"
  fi
  [ -f $Y/yawsel.json ] || { echo "yawsel 실패 $Y — 멈춤"; exit 1; }
  $PY $PR/yaw_apply.py --glb $O --sel $Y/yawsel.json --out $Y/glb | grep -o "YAWAPPLY_DONE [0-9]*개"; }
mkdir -p $G
echo "=== G-32 $* 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h) | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음"}')"
for st in "$@"; do case $st in
enc)
  mkdir -p $G/tgt $G/zgt; [ -e $G/tgt/voxels ] || ln -s $OCC $G/tgt/voxels
  wait_gpu_free g32enc; freewait 8000
  mgpy $PR/v4_train.py encz --tgt $G/tgt --out $G/zgt 2>&1 | grep -aE "ENCZ_DONE|Error|Traceback"
  mgpy $PR/v4_train.py iouz --tgt $G/tgt --out $G/zgt --limit 64 2>&1 | grep -aE "IOUZ_DONE|Error|Traceback"
  ;;
train)
  wait_gpu_free g32train; freewait 23000
  [ -f $G/ft/ft_4000.pt ] || mgpy $PR/v4_train.py train $LO --out $G/ft --steps 4000 --val_every 500 --save 2000,4000 > $W/logs/g32_train.log 2>&1
  grep -aE "^\[val\]|val [0-9]|최저|TRAIN_DONE|Error|Traceback" $W/logs/g32_train.log | grep -v "val nan" | cut -c1-200; cat $G/ft/best.json
  [ -f $CK ] || { echo "ft_best 없음 — 멈춤"; exit 1; }
  ;;
A|B)
  wait_gpu_free g32$st; freewait 22000
  [ $st = A ] && P=$TGT/dino || P=$TOK1
  [ $(ls $G/$st/ss/occ 2>/dev/null | wc -l) -ge 104 ] || mgpy $PR/trellis_tools.py ss --pred $P --names $G27/lists/test_uids.txt --ss_noise cpu --bs 1 --seed 42 --ss_ft $CK --out $G/$st/ss 2>&1 | grep -aE "SS_DONE|형상 flow|Error|Traceback" | cut -c1-160
  [ $(ls $G/$st/glb/*/*.glb 2>/dev/null | wc -l) -ge 16 ] || mgpy $PR/trellis_tools.py gen --pred $P --gen_names $L/g3_test16.txt --slat_text $PT --slat_steer $ST --text_model $TM --seed 42 --save_occ 1 --ss_ft $CK --out $G/$st/glb 2>&1 | grep -aE "GEN_DONE|Error|Traceback|없음"
  echo "SS|$st|$(ls $G/$st/ss/occ | wc -l)/104 · GEN16 $(ls $G/$st/glb/*/*.glb | wc -l)/16|$(date +%H:%M:%S)"
  ;;
iou)
  mgpy $PR/g29_iou.py $G/iouA.json $TL $TGT/voxels $OCC frz=$G27/A/frz/ss/occ g27=$G27/A/ft/ss/occ g32=$G/A/ss/occ | sed 's/^/IOU_A|/'
  mgpy $PR/g29_iou.py $G/iouB.json $TL $TGT/voxels $OCC frz=$G27/B/frz/ss/occ g27=$G27/B/ft/ss/occ g32=$G/B/ss/occ | sed 's/^/IOU_B|/'
  ;;
rend)
  U16=$(tr -d '\r' < $L/g3_test16.txt)
  for k in A_frz:$G27/A/frz/glb A_g27:$G27/A/ft/glb A_g32:$G/A/glb B_frz:$G27/B2/frz/glb B_g27:$G27/B2/ft/glb B_g32:$G/B/glb; do
    n=${k%%:*}; d=${k#*:}; mkdir -p $G/rend; : > $G/rend/list_$n.txt
    for u in $U16; do ls $d/$u/*.glb 2>/dev/null | head -1 >> $G/rend/list_$n.txt; done
    $FE_BLENDER -b -t 4 -P $V/scripts/render.py -- --list $G/rend/list_$n.txt --out_root $G/rend/$n --res 512 --light 8000 --camera_dist 1.5 --fov 56 --views 0:30,90:30,180:30,270:30 --metallic0 2>&1 | grep -aE "FAIL" | head -3
    echo "REND|$n|$(wc -l < $G/rend/list_$n.txt) 목록 · $(ls $G/rend/$n | wc -l) 렌더|$(date +%H:%M:%S)"
  done
  cd $W && tar cf $G/g32.tar prism_g32/iouA.json prism_g32/iouB.json prism_g32/rend prism_g32/ft/train_log.csv prism_g32/ft/best.json prism_g32/A/glb prism_g32/B/glb && echo "TAR|$G/g32.tar|$(du -h $G/g32.tar | cut -f1)"
  ;;
B2)
  O=$G/B2/g32; E=g32B2_g32_s1
  wait_gpu_free g32B2; freewait 22000
  [ $(ls $O/glb/*/*.glb 2>/dev/null | wc -l) -ge 104 ] || mgpy $PR/trellis_tools.py gen --pred $TOK1 --slat_text $PT --slat_steer $ST --text_model $TM --ss_ft $CK --seed 42 --out $O/glb 2>&1 | grep -aE "GEN_DONE|형상 flow|Error|Traceback|없음"
  echo "GEN104|g32|$(ls $O/glb/*/*.glb | wc -l)/104|$(date +%H:%M:%S)"
  yawfix $O/glb $O/yaw
  [ -f $V/out/$E/values.txt ] || bash $V/run_eval.sh $E $O/yaw/glb glb 0 > $F/logs/eval_$E.log 2>&1
  echo "CV|$E | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/$E/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
  mgpy $PR/d1_clip.py --out $G/B2/clip --dirs $E=$V/out/$E/render_R2 2>&1 | grep -aE "CLIP_DONE|Error"
  mkdir -p $G/B2/out; cp $V/out/$E/values.txt $G/B2/out/values_g32.txt; cp $V/out/$E/dist_perobj.csv $G/B2/out/dist_perobj_g32.csv; cp $O/yaw/yawsel.json $G/B2/out/yawsel_g32.json
  (cd $V/out && tar cf $G/g32B2.tar $E/render_R2/*/0.png $E/values.txt) && (cd $W && tar rf $G/g32B2.tar prism_g32/B2/out prism_g32/B2/clip) && echo "TAR|$G/g32B2.tar"
  ;;
*) echo "모르는 단계 $st"; exit 1;;
esac; echo "STAGE_DONE|$st|$(date +%H:%M:%S)"; done
echo "=== G32_DONE $* $(date +%H:%M:%S)"
