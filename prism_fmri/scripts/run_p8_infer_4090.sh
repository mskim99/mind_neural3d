#!/bin/bash
# P-8 (12-07 총괄 인계, 사용자 확인 14:43): 세 갈래 선형 읽기용 7명 test 104 components.npz (토큰 저장 안 함). train 1,300은 G-9 ① 추론 기록(prism_g9/infer_train) 그대로
SD=$(cd "$(dirname "$0")" && pwd); GPU=0 source $SD/common.sh || exit 1
O=$W/prism_p8; CK=$W/prism_full/aup_app_v384_noshapehead_semblock_nopatch_bank/model_final_4090.pt; mkdir -p $O
gpu_ok() { [ -z "$(CUDA_VISIBLE_DEVICES=$1 others_on_gpu)" ] && [ "$(nvidia-smi -i $1 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 8000 ]; }
until gpu_ok 0; do echo "GPU 0 사용 중 — 기다림 ($(date '+%H:%M'))"; sleep 120; done
echo "=== P-8 test 추론 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h) | GPU 0"
(cd $W/MinD-3D && CUDA_VISIBLE_DEVICES=0 $W/venv/bin/python $PR/infer_prism.py --repo $W/MinD-3D --data_root $W/data/fMRI-Shape --ckpt $CK --split test --perceptive keep --save_tokens 0 --out $O/infer_test) 2>&1 | grep -aE "범주 정확도|Error|Traceback"
echo "=== P8_INFER_DONE $(date '+%m-%d %H:%M:%S')"
