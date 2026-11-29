#!/bin/bash
# V-14 (11-30, 5090 GPU 0): Statistic Regressor 읽기 구조 비교 S0 ~ S4 + 릿지, 기존 Ours 7명 모델 고정 · V 384 특징 위 읽기만 (생성 없음)
#  F-3이 같은 GPU에서 돈다 → F-3 우선: 남은 메모리 6 GB 미만이면 기다림
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_v14.sh > $W/logs/v14.log 2>&1 < /dev/null & disown
GPU=0 source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/common.sh" || exit 1
GPU=0; export CUDA_VISIBLE_DEVICES=0; PY=$W/venv/bin/python; O=$W/prism_v14; mkdir -p $O
for SN in ${SUBS_V14:-s01 s02 s03 s05 s06 s07 s08}; do
  SUB=sub-000${SN#s0}; [ -f $O/v14_$SN.json ] && continue
  wait_gpu_free v14_$SN
  while [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 6000 ]; do sleep 60; done   # F-3 우선
  echo "=== $SN $(date +%H:%M:%S)"
  (cd $W/run && $PY $PR/v14_read.py --repo $W/MinD-3D --data_root $DR --ckpt $W/prism_full/ausvp/model_final.pt --v9 $W/prism_v9/v9_feat.npz --v5 $W/prism_v9/v5_feat.npz --sub $SUB --out $O)
done
echo "=== V14_ALL_DONE $(date +%H:%M:%S)"
