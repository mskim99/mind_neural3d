#!/bin/bash
# V-11 (11-29, 5090 GPU 0): head 입력 비교 S 384 · V 384 · P 256 · Mixed 전체 1024 (+ ViT 1024 참고), 기존 Ours 7명 모델 고정, 읽기만
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_v11.sh > $W/logs/v11.log 2>&1 < /dev/null &
GPU=0 source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/common.sh" || exit 1
GPU=0; export CUDA_VISIBLE_DEVICES=0; PY=$W/venv/bin/python; O=$W/prism_v11; mkdir -p $O
for SN in ${SUBS_V11:-s01 s02 s03 s05 s06 s07 s08}; do
  SUB=sub-000${SN#s0}; [ -f $O/v11_$SN.json ] && continue
  wait_gpu_free v11_$SN
  while [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 9000 ]; do sleep 60; done   # F-1 평가가 먼저 (메모리 모자라면 기다림)
  echo "=== $SN $(date +%H:%M:%S)"
  (cd $W/run && $PY $PR/v11_input.py --repo $W/MinD-3D --data_root $DR --ckpt $W/prism_full/ausvp/model_final.pt --v9 $W/prism_v9/v9_feat.npz --v5 $W/prism_v9/v5_feat.npz --sub $SUB --out $O)
done
echo "=== V11_ALL_DONE $(date +%H:%M:%S)"
