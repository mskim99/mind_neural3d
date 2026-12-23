#!/bin/bash
# A57 (총괄 인계 12-23, 사용자 14:48 · 14:50 "1번에 수동으로"): A55의 7명 인코더 그대로(재학습 없음) → 피험자 한 명의 토큰 · LoRA 4,000 step · 생성(시드 42) → 8지표. 인자 = run_a55.sh의 ②~⑤와 같고 피험자만 바꿈
#  한 번에 한 명. 생성이 끝나면 다음 피험자를 올려도 됨(평가는 eval.lock으로 한 번에 하나, 메모리가 모자라면 기다림)
# 사용: GPU=1 bash run_a57.sh 2     (입력만 확인: CHECK=1 bash run_a57.sh 2)
[ -n "$CHECK" ] || : "${GPU:?GPU 번호를 정해 주세요}"; k=${1:?피험자 번호를 주세요}
[ -n "$GPU" ] && export GPU; export CUDA_DEVICE_ORDER=PCI_BUS_ID
SD=$(cd "$(dirname "$0")/.." && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=$GPU PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
renice -n 15 -p $$ > /dev/null
R=$W/prism_a57; S=sub-000$k; A=$R/$S; NM=A57_s$k; ENC=$W/prism_a55/enc/model_final.pt; DR=$W/data/fMRI-Shape; TGT=$W/data/shape_targets; TR=$MG/repo/third_party/TRELLIS; PY=$W/venv/bin/python
F=/home/oem/jhj/fair_eval; export FE=$F/fair_eval FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=6
mkdir -p $R/logs $A/logs $A/tok $A/check $A/gen $A/yaw
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
ts() { date '+%m-%d %H:%M:%S'; }
wait_mem() { until [ "$(nvidia-smi -i $GPU --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 20; done; }   # 앞 피험자의 텍스처 지표(약 13 GB) 등과 겹쳐 메모리가 모자라지 않게
exec 7> $R/run.lock; flock -n 7 || { echo "앞 피험자의 LoRA · 생성이 아직 돌고 있음 — 멈춤"; exit 1; }
echo "=== A57 시작 $(ts) | 피험자 $k | 코드 $(tr '\n' ' ' < $(dirname $PR)/COMMIT) | GPU ${GPU:-확인만}"
[ "$(md5sum < $PR/prism.py | cut -c1-8) $(md5sum < $PR/trellis_tools.py)" = "edafa4b0 $(md5sum < $W/prism_a55/code/prism_fmri/trellis_tools.py)" ] || { echo "모델 · 생성 코드가 A55와 다름 — 멈춤"; exit 1; }
[ "$(md5sum < $ENC | cut -d' ' -f1)" = 3206d83c433d888658c07601478ab04b ] || { echo "인코더 md5가 인계와 다름 — 멈춤"; exit 1; }
[ $(ls $W/prism_g33/z_off | wc -l) -ge 1299 ] && [ -s $W/prism_g28/lists/train_uids.txt ] && [ -s $W/prism_g28/lists/val_uids.txt ] && [ -d $TR ] && [ -d $DR ] || { echo "재료 없음 — 멈춤"; exit 1; }
[ -n "$CHECK" ] && { echo "확인만 하고 끝"; exit 0; }
grep -aq '^GEN|104 / 104' $W/prism_a55/logs/run.log || { echo "피험자 1 생성이 아직 안 끝남 — 멈춤"; exit 1; }
o=$(others_on_gpu); [ -z "$o" ] || { echo "GPU $GPU에 다른 사람 작업 — 띄우지 않음: $o"; exit 1; }
# ① 토큰 · 문장
cd $W/MinD-3D
[ -f $A/check/s$k.json ] || $PY $PR/a28_enc_check.py $ENC $DR $W/MinD-3D $TGT $S $A/check/s$k.json 2>&1 | grep -aE "A28_ENC|Error|Traceback"
[ $(ls $A/tok/test/tokens 2>/dev/null | wc -l) = 104 ] && [ $(ls $A/tok/train/tokens 2>/dev/null | wc -l) = 1300 ] || $PY $PR/g33_feat.py $ENC $DR $W/MinD-3D $S $A/tok/train $A/tok/test 2>&1 | grep -aE "G33_FEAT|Error|Traceback"
[ -f $A/tok/comp/${S}_keep/components.npz ] || $PY $PR/infer_prism.py --repo $W/MinD-3D --data_root $DR --ckpt $ENC --out $A/tok/comp --subs $S --split test --save_tokens 0 2>&1 | grep -aE "Error|Traceback" | tail -2
$PY $PR/text_prompts.py --comp $A/tok/comp/${S}_keep/components.npz --out $A/tok/prompt_text.json > /dev/null; cd $R
[ $(ls $A/tok/test/tokens | wc -l) = 104 ] && [ $(ls $A/tok/train/tokens | wc -l) = 1300 ] && [ -s $A/tok/prompt_text.json ] || { echo "토큰 · 문장 부족 — 멈춤"; exit 1; }
echo "TOK|피험자 $k|$(ts)"
# ② LoRA
if ! grep -aq TRAIN_DONE $A/logs/lora.log 2>/dev/null; then wait_gpu_free a57_lora; until flock -n $W/gpu_heavy.lock true; do sleep 10; done; wait_mem 23500   # 앞 피험자의 텍스처 지표(잠금을 쥔 채 메모리를 천천히 씀)가 끝난 뒤에 시작
  mgpy $PR/v4_train.py train --cond tok --lora_r 64 --lora_alpha 64 --data $A/tok/train --z $W/prism_g33/z_off --train_list $W/prism_g28/lists/train_uids.txt --val_list $W/prism_g28/lists/val_uids.txt \
    --bs 4 --accum 2 --lr 1e-4 --lr_new 1e-4 --tok_noise 0 --p_uncond 0.1 --seed 1 --ema 0.999 --trellis_repo $TR --steps 4000 --val_every 500 --save_best 1 --save "" --out $A/ft > $A/logs/lora.log 2>&1
  [ -f $A/ft/ft_best.pt ] && grep -aq TRAIN_DONE $A/logs/lora.log || { echo "LoRA 실패 — 멈춤 $(ts) $(grep -a -m2 -E 'Error|Traceback' $A/logs/lora.log)"; exit 1; }; fi
echo "LORA|피험자 $k|$(ts)|검증 최저 $(cat $A/ft/best.json)"
# ③ 생성
O=$A/gen/s42; for try in 1 2 3; do [ $(ls $O/*/*.glb 2>/dev/null | wc -l) = 104 ] && break; wait_gpu_free a57_gen; wait_mem 18500
  mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $A/tok/test/tokens --slat_text $A/tok/prompt_text.json --text_model microsoft/TRELLIS-text-base --seed 42 --ss_ft $A/ft/ft_best.pt --save_occ 1 --save_slat 1 --out $O >> $A/logs/gen.log 2>&1; done
n=$(ls $O/*/*.glb 2>/dev/null | wc -l); echo "GEN|피험자 $k|$n / 104|$(ts)"; [ $n = 104 ] || { echo "생성 부족 — 멈춤"; exit 1; }
exec 7>&-   # 여기서부터 다음 피험자를 올려도 됨
# ④ 방향 고르기 → 밝기 후처리 · 8지표
exec 8> $R/eval.lock; flock 8; Y=$A/yaw; ls $O/*/*.glb > $Y/list.txt
for try in 1 2; do [ $(ls $Y/render/*/11.png 2>/dev/null | wc -l) -ge 104 ] && break; wait_gpu_free a57_yaw
  $FE_BLENDER -b -t 6 -P $FE/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 > $A/logs/yawrender.log 2>&1; done
[ -f $Y/yawsel.json ] || { wait_gpu_free a57_yaw; mgpy $PR/trellis_tools.py yawsel --trellis_repo $TR --frames $Y/render --pred $A/tok/test/tokens --out $Y --nview 12 > $A/logs/yawsel.log 2>&1; }
[ -f $Y/yawsel.json ] || { echo "방향 고르기 실패 — 멈춤 $(ts)"; exit 1; }
AD=$A/pp NM=$NM bash $SD/a15/run_a15.sh base $k $O $Y/yawsel.json 2>&1 | grep -aE "^(===|IT|EVAL)"
echo "FULL|피험자 $k|$(grep -aE '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)	' $FE/out/$NM/values.txt | tr -s ' \t\n' ' ')|GT $(cat $FE/out/$NM/gt.txt)"; echo "=== A57_END 피험자 $k $(ts)"
