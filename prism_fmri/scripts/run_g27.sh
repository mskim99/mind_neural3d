#!/bin/bash
# G-27 (12-12, 총괄 인계 · 사용자 확인 00:09): TRELLIS 형상 단계(구조 flow)를 GT 그림 조건으로 LoRA 튜닝 — 조건에 fMRI를 쓰지 않음
#  prep  : 학습 · 검증 목록(g27_prep.py) + 자극 영상 프레임 0 · 32 · 64 · 96 · 128 · 160(shape_targets/frames/<uid>/0..5.png, 영상에 있는 프레임만)의 dino 토큰 → $G/gtv/<k>/<uid>.npy
#  smoke : 30 step / train : 4,000 step — cross-attention Q · V LoRA r = α = 32(B = 0 시작), lr 1e-4, 묶음 4 × 누적 2, EMA 0.999, 500 step마다 검증(EMA, 프레임 0 고정) → ft_best.pt
#  A     : 관문 A — test 104에 정답 프레임 0 토큰(shape_targets/dino) → 1단계(seed 42, CPU noise, bs 1) 얼린 · 튜닝 → IoU · 자기 GT 비율 · 덩어리 + G-7 16개 끝까지 생성(외형 = G-7과 같은 피험자 1 문장 · 조향)
#  B     : 관문 B — 피험자 1 지금 모델 토큰(P-10, prism_p10/in/tokens) → 1단계 얼린 · 튜닝 → IoU · 자기 GT 비율(범주 맞힘만 따로)
#  B2    : (12-12 04:15 사용자 "관문 B 해 보고 정량 정성") 같은 토큰 · 문장 · 조향 · seed 42로 test 104 끝까지 생성 얼린 · 튜닝 → 각자 방향 보정 → 8지표 → CLIP
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_g27.sh prep smoke train A > /home/oem/jhj/MinD-3D++/logs/g27.log 2>&1 < /dev/null & disown
# 진행: watch -n 1 'bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/status_g27.sh'
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
G=$W/prism_g27; TGT=$W/data/shape_targets; Z=$W/prism_v4/zgt; PY=$W/venv/bin/python; L=$PR/g3
I=$W/prism_a4/in/s1; PT=$I/prompt_text.json; ST=$I/steer.json; TM=microsoft/TRELLIS-text-base; TOK1=$W/prism_p10/in/tokens
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
LO="--cond tok --z $Z --lora_r 32 --lora_alpha 32 --lr 1e-4 --bs 4 --accum 2 --p_uncond 0.1 --ema 0.999 --gt_views $G/gtv --train_uids $G/lists/train_uids.txt --val_uids $G/lists/val_uids.txt --val_view 0 --save_best 1 --seed 1"
CK=${CK:-$G/ft/ft_best.pt}; TAG=${TAG:-ft}
F=/home/oem/jhj/fair_eval; V=$F/fair_eval; export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
yawfix() {   # G-7과 같음 (토큰 = TOK1)
  local O=$1 Y=$2; mkdir -p $Y; ls $O/*/*.glb > $Y/list.txt
  if [ ! -f $Y/yawsel.json ]; then
    $FE_BLENDER -b -t 4 -P $V/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
      --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -5
    freewait 8000; mgpy $PR/trellis_tools.py yawsel --frames $Y/render --pred $TOK1 --out $Y --nview 12 | grep -E "YAWSEL_DONE|Error|없음"
  fi
  [ -f $Y/yawsel.json ] || { echo "yawsel 실패 $Y — 멈춤"; exit 1; }
  $PY $PR/yaw_apply.py --glb $O --sel $Y/yawsel.json --out $Y/glb | grep -o "YAWAPPLY_DONE [0-9]*개"; }
echo "=== G-27 $* 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h) | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음"}')"
for st in "$@"; do case $st in
prep)
  $PY $PR/g27_prep.py $DR/annotations $Z $G/lists || { echo "목록 실패 — 멈춤"; exit 1; }
  wait_gpu_free g27prep; freewait 8000
  for k in 0 1 2 3 4 5; do
    mgpy $PR/trellis_tools.py dino --frames $TGT/frames --view $k --out $G/gtv/$k 2>&1 | grep -aE "DINO_DONE|cond shape|Error|Traceback"
    echo "DINO|프레임 $k|$(ls $G/gtv/$k | grep -c npy)|$(date +%H:%M:%S)"
  done
  $PY - $G/gtv/0 $TGT/dino $G/lists <<'P'
import sys, numpy as np
a, b, d = sys.argv[1:4]; U = [l.strip() for f in ('test_uids.txt', 'train_uids.txt') for l in open(f'{d}/{f}') if l.strip()][::40]
x = [(np.load(f'{a}/{u}.npy').astype(np.float32), np.load(f'{b}/{u}.npy').astype(np.float32)) for u in U]
print('CHK|프레임 0 새 토큰 vs 기존 dino', len(U), '개 | 최대 절댓값 차', max(float(np.abs(p - q).max()) for p, q in x), '| cos 최소', min(float((p * q).sum() / np.linalg.norm(p) / np.linalg.norm(q)) for p, q in x), flush=True)
P
  ;;
smoke)
  wait_gpu_free g27smoke; freewait 23000
  mgpy $PR/v4_train.py train $LO --out $G/smoke --steps 30 --val_every 30 --save 30 > $W/logs/g27_smoke.log 2>&1
  grep -aE "^\[G-27\]|^\[train\]|^\[train |^\[val\]|최저|TRAIN_DONE|Error|Traceback" $W/logs/g27_smoke.log | cut -c1-300
  grep -q TRAIN_DONE $W/logs/g27_smoke.log || { echo "스모크 실패 — 멈춤"; exit 1; }
  ;;
train)
  wait_gpu_free g27train; freewait 23000
  [ -f $G/ft/ft_4000.pt ] || mgpy $PR/v4_train.py train $LO --out $G/ft --steps 4000 --val_every 500 --save 2000,4000 > $W/logs/g27_train.log 2>&1
  grep -aE "^\[val\]|val [0-9]|최저|TRAIN_DONE|Error|Traceback" $W/logs/g27_train.log | grep -v "val nan" | cut -c1-200; cat $G/ft/best.json
  [ -f $CK ] || { echo "ft_best 없음 — 멈춤"; exit 1; }
  ;;
A)
  wait_gpu_free g27A; freewait 22000
  for c in frz ft; do X=; [ $c = ft ] && X="--ss_ft $CK"
    [ $(ls $G/A/$c/ss/occ 2>/dev/null | wc -l) -ge 104 ] || mgpy $PR/trellis_tools.py ss --pred $TGT/dino --names $G/lists/test_uids.txt --ss_noise cpu --bs 1 --seed 42 $X --out $G/A/$c/ss 2>&1 | grep -aE "SS_DONE|형상 flow|Error|Traceback"
  done
  mgpy $PR/g27_iou.py $G/A/iou.json $DR/annotations/core_test_list.txt $TGT/voxels frz=$G/A/frz/ss/occ ft=$G/A/ft/ss/occ
  for c in frz ft; do X=; [ $c = ft ] && X="--ss_ft $CK"
    [ $(ls $G/A/$c/glb/*/*.glb 2>/dev/null | wc -l) -ge 16 ] || mgpy $PR/trellis_tools.py gen --pred $TGT/dino --gen_names $L/g3_test16.txt --slat_text $PT --slat_steer $ST --text_model $TM --seed 42 --save_occ 1 $X --out $G/A/$c/glb 2>&1 | grep -aE "GEN_DONE|형상 flow|Error|Traceback|없음"
    echo "GEN16|$c|$(ls $G/A/$c/glb/*/*.glb | wc -l)/16|$(date +%H:%M:%S)"
  done
  cd $W && tar cf $G/g27A.tar prism_g27/A/iou.json prism_g27/A/*/glb prism_g27/A/*/ss/occ prism_g27/ft/train_log.csv prism_g27/ft/best.json prism_g27/lists && echo "TAR|$G/g27A.tar|$(du -h $G/g27A.tar | cut -f1)"
  ;;
B)
  wait_gpu_free g27B; freewait 22000
  for c in frz ft; do X=; [ $c = ft ] && X="--ss_ft $CK"
    [ $(ls $G/B/$c/ss/occ 2>/dev/null | wc -l) -ge 104 ] || mgpy $PR/trellis_tools.py ss --pred $TOK1 --names $G/lists/test_uids.txt --ss_noise cpu --bs 1 --seed 42 $X --out $G/B/$c/ss 2>&1 | grep -aE "SS_DONE|형상 flow|Error|Traceback"
  done
  mgpy $PR/g27_iou.py $G/B/iou.json $DR/annotations/core_test_list.txt $TGT/voxels --comp $G/in/s1_components.npz frz=$G/B/frz/ss/occ ft=$G/B/ft/ss/occ
  cd $W && tar cf $G/g27B.tar prism_g27/B/iou.json prism_g27/B/*/ss/occ && echo "TAR|$G/g27B.tar"
  ;;
B2)
  for c in frz $TAG; do X=; [ $c != frz ] && X="--ss_ft $CK"; O=$G/B2/$c; E=g27B2_${c}_s1
    wait_gpu_free g27B2; freewait 22000
    [ $(ls $O/glb/*/*.glb 2>/dev/null | wc -l) -ge 104 ] || mgpy $PR/trellis_tools.py gen --pred $TOK1 --slat_text $PT --slat_steer $ST --text_model $TM $X --seed 42 --out $O/glb 2>&1 | grep -aE "GEN_DONE|형상 flow|Error|Traceback|없음"
    echo "GEN104|$c|$(ls $O/glb/*/*.glb | wc -l)/104|$(date +%H:%M:%S)"
    yawfix $O/glb $O/yaw
    [ -f $V/out/$E/values.txt ] || bash $V/run_eval.sh $E $O/yaw/glb glb 0 > $F/logs/eval_$E.log 2>&1
    echo "CV|$E | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/$E/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
    mgpy $PR/d1_clip.py --out $G/B2/clip --dirs $E=$V/out/$E/render_R2 2>&1 | grep -aE "CLIP_DONE|Error"
    mkdir -p $G/B2/out; cp $V/out/$E/values.txt $G/B2/out/values_$c.txt; cp $V/out/$E/dist_perobj.csv $G/B2/out/dist_perobj_$c.csv; cp $O/yaw/yawsel.json $G/B2/out/yawsel_$c.json
  done
  (cd $V/out && tar cf $G/g27B2.tar g27B2_*_s1/render_R2/*/0.png g27B2_*_s1/values.txt) && (cd $W && tar rf $G/g27B2.tar prism_g27/B2/out prism_g27/B2/clip) && echo "TAR|$G/g27B2.tar"
  ;;
*) echo "모르는 단계 $st"; exit 1;;
esac; echo "STAGE_DONE|$st|$(date +%H:%M:%S)"; done
echo "=== G27_DONE $* $(date +%H:%M:%S)"
