#!/bin/bash
# A55 (총괄 인계 12-23, 사용자 확인 11:50): 새 앞단(front=none) 인코더를 7명 데이터로 20,000 step 함께 학습 → 피험자 1 LoRA → 생성(시드 42, 모듈 없음) → 8지표
#  인자 = A52 sub-0001 args.txt에서 subs · stop_step · 경로만 바꿈. LoRA · 생성 = run_a52_4090.sh와 같은 인자. 평가 = 방향 고르기(자기 토큰) → run_a15.sh base (밝기 후처리 3회, 고친 GT R2fix)
# 사용: GPU=<번호> bash run_a55.sh   (CHECK=1이면 입력만 확인하고 끝). 시작할 때 그 GPU에 다른 사람 프로세스가 있으면 멈춤
: "${GPU:?GPU 번호를 정해 주세요}"; export GPU CUDA_DEVICE_ORDER=PCI_BUS_ID
SD=$(cd "$(dirname "$0")/.." && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=$GPU PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
renice -n 15 -p $$ > /dev/null   # A54 AP 평가(nice 10)보다 뒤로
A=$W/prism_a55; S=sub-0001; O52=$W/prism_a54/from4090/prism_a52/$S; DR=$W/data/fMRI-Shape; TGT=$W/data/shape_targets; TR=$MG/repo/third_party/TRELLIS; PY=$W/venv/bin/python; NM=A55_s1
F=/home/oem/jhj/fair_eval; export FE=$F/fair_eval FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=6
mkdir -p $A/logs $A/enc $A/tok $A/check $A/gen $A/yaw
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
ts() { date '+%m-%d %H:%M:%S'; }
exec 7> $A/run.lock; flock -n 7 || { echo "이미 돌고 있음 — 멈춤"; exit 1; }
echo "=== A55 시작 $(ts) | 코드 $(tr '\n' ' ' < $A/code/COMMIT) | GPU $CUDA_VISIBLE_DEVICES"
[ "$(md5sum < $PR/prism.py | cut -c1-8) $(md5sum < $PR/train_prism.py | cut -c1-8)" = "edafa4b0 a9a433d7" ] || { echo "모델 코드 md5가 A52와 다름 — 멈춤"; exit 1; }
sed "s#/home/jhj/neuro3d_work/jhj/#/home/oem/jhj/#; s#/prism_a52/$S/#/prism_a55/#; s#^--subs=.*#--subs=sub-0001,sub-0002,sub-0003,sub-0005,sub-0006,sub-0007,sub-0008#; s#^--stop_step=.*#--stop_step=20000#" $O52/enc/args.txt > $A/enc/args.txt
echo "ARGDIFF|$(diff <(sed 's#/home/jhj/neuro3d_work/jhj/#/home/oem/jhj/#' $O52/enc/args.txt) $A/enc/args.txt | grep '^>' | tr '\n' ' ')"
[ "$(diff <(sed 's#/home/jhj/neuro3d_work/jhj/#/home/oem/jhj/#' $O52/enc/args.txt) $A/enc/args.txt | grep -c '^>')" = 3 ] || { echo "인자 차이가 셋이 아님 — 멈춤"; exit 1; }
o=$(others_on_gpu); [ -z "$o" ] || { echo "GPU $CUDA_VISIBLE_DEVICES에 다른 사람 작업 — 띄우지 않음: $o"; exit 1; }
[ -n "$CHECK" ] && { echo "확인만 하고 끝"; exit 0; }
# ① 인코더
if [ ! -f $A/enc/model_final.pt ]; then
  (cd $W/MinD-3D && export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 && $PY $PR/train_prism.py $(cat $A/enc/args.txt) > $A/logs/enc.log 2>&1)
  [ -f $A/enc/model_final.pt ] || { echo "인코더 학습 실패 $(ts) — $(grep -a -m2 -E 'Error|Traceback' $A/logs/enc.log)"; exit 1; }
fi
echo "ENC|끝 $(ts) | $(grep -a '^\[val\]' $A/logs/enc.log | tail -1 | cut -c1-300)"
# ② 확인 · 토큰 · 문장
[ -f $A/check/s1.json ] || (cd $W/MinD-3D && $PY $PR/a28_enc_check.py $A/enc/model_final.pt $DR $W/MinD-3D $TGT $S $A/check/s1.json 2>&1 | grep -aE "A28_ENC|Error|Traceback")
[ $(ls $A/tok/test/tokens 2>/dev/null | wc -l) = 104 ] && [ $(ls $A/tok/train/tokens 2>/dev/null | wc -l) = 1300 ] || \
  (cd $W/MinD-3D && $PY $PR/g33_feat.py $A/enc/model_final.pt $DR $W/MinD-3D $S $A/tok/train $A/tok/test 2>&1 | grep -aE "G33_FEAT|Error|Traceback")
[ -f $A/tok/comp/${S}_keep/components.npz ] || (cd $W/MinD-3D && $PY $PR/infer_prism.py --repo $W/MinD-3D --data_root $DR --ckpt $A/enc/model_final.pt --out $A/tok/comp --subs $S --split test --save_tokens 0 2>&1 | grep -aE "Error|Traceback" | tail -2)
$PY $PR/text_prompts.py --comp $A/tok/comp/${S}_keep/components.npz --out $A/tok/prompt_text.json > /dev/null
echo "TOK|train $(ls $A/tok/train/tokens | wc -l) · test $(ls $A/tok/test/tokens | wc -l) · 문장 $($PY -c "import json; print(len(json.load(open('$A/tok/prompt_text.json'))))")|$(ts)"
[ $(ls $A/tok/test/tokens | wc -l) = 104 ] && [ $(ls $A/tok/train/tokens | wc -l) = 1300 ] && [ -s $A/tok/prompt_text.json ] || { echo "토큰 · 문장 부족 — 멈춤"; exit 1; }
# ③ LoRA (A52와 같은 인자, 정답 z_off는 4090 prism_g31/z_off와 1,299개 해시 같음)
if [ ! -f $A/ft/ft_best.pt ]; then wait_gpu_free a55_lora
  mgpy $PR/v4_train.py train --cond tok --lora_r 64 --lora_alpha 64 --data $A/tok/train --z $W/prism_g33/z_off --train_list $W/prism_g28/lists/train_uids.txt --val_list $W/prism_g28/lists/val_uids.txt \
    --bs 4 --accum 2 --lr 1e-4 --lr_new 1e-4 --tok_noise 0 --p_uncond 0.1 --seed 1 --ema 0.999 --trellis_repo $TR --steps 4000 --val_every 500 --save_best 1 --save "" --out $A/ft > $A/logs/lora.log 2>&1
  [ -f $A/ft/ft_best.pt ] && grep -aq TRAIN_DONE $A/logs/lora.log || { echo "LoRA 실패 $(ts) — $(grep -a -m2 -E 'Error|Traceback' $A/logs/lora.log)"; exit 1; }
fi
echo "LORA|끝 $(ts) | 검증 최저 $(cat $A/ft/best.json)"
# ④ 생성
O=$A/gen/s42
for try in 1 2 3; do [ $(ls $O/*/*.glb 2>/dev/null | wc -l) = 104 ] && break; wait_gpu_free a55_gen
  mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $A/tok/test/tokens --slat_text $A/tok/prompt_text.json --text_model microsoft/TRELLIS-text-base --seed 42 --ss_ft $A/ft/ft_best.pt --save_occ 1 --save_slat 1 --out $O >> $A/logs/gen.log 2>&1; done
n=$(ls $O/*/*.glb 2>/dev/null | wc -l); echo "GEN|$n / 104|$(ts)"; [ $n = 104 ] || exit 1
# ⑤ 방향 고르기 → 밝기 후처리 · 8지표
Y=$A/yaw; ls $O/*/*.glb > $Y/list.txt
for try in 1 2; do [ $(ls $Y/render/*/11.png 2>/dev/null | wc -l) -ge 104 ] && break; wait_gpu_free a55_yaw
  $FE_BLENDER -b -t 6 -P $FE/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 > $A/logs/yawrender.log 2>&1; done
[ -f $Y/yawsel.json ] || { wait_gpu_free a55_yaw; mgpy $PR/trellis_tools.py yawsel --trellis_repo $TR --frames $Y/render --pred $A/tok/test/tokens --out $Y --nview 12 > $A/logs/yawsel.log 2>&1; }
[ -f $Y/yawsel.json ] || { echo "방향 고르기 실패 — 멈춤"; exit 1; }
AD=$A/pp NM=$NM bash $SD/a15/run_a15.sh base 1 $O $Y/yawsel.json 2>&1 | grep -aE "^(===|IT|EVAL)"
echo "FULL|$(grep -aE '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)	' $FE/out/$NM/values.txt | tr -s ' \t\n' ' ')|GT $(cat $FE/out/$NM/gt.txt)"; echo "=== A55_END $(ts)"
