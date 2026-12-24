#!/bin/bash
# A72 (총괄 인계 12-24, 사용자 확인 17:50): A70 lin · cnx 인코더(다시 학습 안 함) → 각자 형상 LoRA → test 104 생성(시드 42) → 방향 고르기 → 밝기 후처리 · 8지표. 전부 GPU 0
#  인자 = run_a55.sh ② ~ ⑤와 같음. GPU 일은 lin → cnx 하나씩, 평가 줄은 앞 모델 생성이 끝나는 대로 뒤 모델 LoRA와 겹쳐 돎
# 사용: START=1 setsid -f bash run_a72.sh > run.log   (START 없으면 토큰까지 만들고 멈춤)
export GPU=0 CUDA_DEVICE_ORDER=PCI_BUS_ID; SD=$(cd "$(dirname "$0")/.." && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R=$W/prism_a72; S=sub-0001; DR=$W/data/fMRI-Shape; TGT=$W/data/shape_targets; TR=$MG/repo/third_party/TRELLIS; PY=$W/venv/bin/python
F=/home/oem/jhj/fair_eval; export FE=$F/fair_eval FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=6
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
ts() { date '+%m-%d %H:%M:%S'; }
mkdir -p $R/logs; exec 7> $R/run.lock; flock -n 7 || { echo "이미 돌고 있음 — 멈춤"; exit 1; }
o=$(others_on_gpu); [ -z "$o" ] || { echo "GPU 0에 다른 사람 작업 — 띄우지 않음: $o"; exit 1; }
[ "$(md5sum < $W/prism_a70/lin/model_final.pt | cut -c1-8) $(md5sum < $W/prism_a70/cnx/model_final.pt | cut -c1-8)" = "b518295b dd213cf4" ] || { echo "인코더 md5 다름 — 멈춤"; exit 1; }
echo "=== A72 시작 $(ts) | 코드 $(cat $R/code/COMMIT) · prism $(md5sum < $PR/prism.py | cut -c1-8) · v4_train $(md5sum < $PR/v4_train.py | cut -c1-8)"
for n in lin cnx; do A=$R/$n; C=$W/prism_a70/$n/model_final.pt; mkdir -p $A/tok $A/check $A/gen $A/yaw $A/logs   # ② 토큰 · 문장
  [ -f $A/check/s1.json ] || (cd $W/MinD-3D && $PY $PR/a28_enc_check.py $C $DR $W/MinD-3D $TGT $S $A/check/s1.json 2>&1 | grep -aE "A28_ENC|Error|Traceback")
  [ $(ls $A/tok/test/tokens 2>/dev/null | wc -l) = 104 ] && [ $(ls $A/tok/train/tokens 2>/dev/null | wc -l) = 1300 ] || (cd $W/MinD-3D && $PY $PR/g33_feat.py $C $DR $W/MinD-3D $S $A/tok/train $A/tok/test 2>&1 | grep -aE "G33_FEAT|Error|Traceback")
  [ -f $A/tok/comp/${S}_keep/components.npz ] || (cd $W/MinD-3D && $PY $PR/infer_prism.py --repo $W/MinD-3D --data_root $DR --ckpt $C --out $A/tok/comp --subs $S --split test --save_tokens 0 2>&1 | grep -aE "Error|Traceback" | tail -2)
  $PY $PR/text_prompts.py --comp $A/tok/comp/${S}_keep/components.npz --out $A/tok/prompt_text.json > /dev/null
  echo "TOK|$n|train $(ls $A/tok/train/tokens | wc -l) · test $(ls $A/tok/test/tokens | wc -l) · 문장 $($PY -c "import json; print(len(json.load(open('$A/tok/prompt_text.json'))))")|$(ts)"
  [ $(ls $A/tok/test/tokens | wc -l) = 104 ] && [ $(ls $A/tok/train/tokens | wc -l) = 1300 ] && [ -s $A/tok/prompt_text.json ] || { echo "토큰 · 문장 부족 — 멈춤"; exit 1; }
done
[ -n "$START" ] || { echo "토큰까지 — 멈춤"; exit 0; }
ev() { local n=$1 A=$R/$1 k=0; local Y=$A/yaw O=$A/gen/s42   # ⑤ 방향 고르기 → 밝기 후처리 · 8지표
  until [ -f $A/gen.done ]; do sleep 20; [ -f $R/logs/gpu_fail ] && return; done
  ls $O/*/*.glb > $Y/list.txt
  for try in 1 2; do [ $(ls $Y/render/*/11.png 2>/dev/null | wc -l) -ge 104 ] && break
    $FE_BLENDER -b -t 6 -P $FE/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 > $A/logs/yawrender.log 2>&1; done
  [ -f $Y/yawsel.json ] || { wait_gpu_free a72_yaw; mgpy $PR/trellis_tools.py yawsel --trellis_repo $TR --frames $Y/render --pred $A/tok/test/tokens --out $Y --nview 12 > $A/logs/yawsel.log 2>&1; }
  [ -f $Y/yawsel.json ] || { echo "$n 방향 고르기 실패 — 멈춤"; return; }
  echo "YAW|$n|$(ts)"; AD=$A/pp NM=A72_$n bash $SD/a15/run_a15.sh base 1 $O $Y/yawsel.json 2>&1 | grep -aE "^(===|IT|EVAL)"
  echo "FULL|$n|$(grep -aE '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)	' $FE/out/A72_$n/values.txt | tr -s ' \t\n' ' ')|GT $(cat $FE/out/A72_$n/gt.txt)|$(ts)"; }
rm -f $R/logs/gpu_fail; (for n in lin cnx; do ev $n; done; echo "=== A72_END $(ts)") 7>&- &
for n in lin cnx; do A=$R/$n; O=$A/gen/s42   # ③ LoRA ④ 생성 (A55와 같은 인자)
  if [ ! -f $A/ft/ft_best.pt ] || ! grep -aq TRAIN_DONE $A/logs/lora.log; then wait_gpu_free a72_lora
    mgpy $PR/v4_train.py train --cond tok --lora_r 64 --lora_alpha 64 --data $A/tok/train --z $W/prism_g33/z_off --train_list $W/prism_g28/lists/train_uids.txt --val_list $W/prism_g28/lists/val_uids.txt \
      --bs 4 --accum 2 --lr 1e-4 --lr_new 1e-4 --tok_noise 0 --p_uncond 0.1 --seed 1 --ema 0.999 --trellis_repo $TR --steps 4000 --val_every 500 --save_best 1 --save "" --out $A/ft > $A/logs/lora.log 2>&1
    [ -f $A/ft/ft_best.pt ] && grep -aq TRAIN_DONE $A/logs/lora.log || { echo "$n LoRA 실패 $(ts) — $(grep -a -m2 -E 'Error|Traceback' $A/logs/lora.log)"; touch $R/logs/gpu_fail; exit 1; }; fi
  echo "LORA|$n|끝 $(ts) | 검증 최저 $(cat $A/ft/best.json)"
  for try in 1 2 3; do [ $(ls $O/*/*.glb 2>/dev/null | wc -l) = 104 ] && break; wait_gpu_free a72_gen
    mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $A/tok/test/tokens --slat_text $A/tok/prompt_text.json --text_model microsoft/TRELLIS-text-base --seed 42 --ss_ft $A/ft/ft_best.pt --save_occ 1 --save_slat 1 --out $O >> $A/logs/gen.log 2>&1; done
  c=$(ls $O/*/*.glb 2>/dev/null | wc -l); echo "GEN|$n|$c / 104|$(ts)"; [ $c = 104 ] || { touch $R/logs/gpu_fail; exit 1; }; touch $A/gen.done
done; wait
