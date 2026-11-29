#!/bin/bash
# V-15 (11-30, 5090 GPU 0): 읽기 구조 7명 공유 몸통 + 피험자별 입력층 H0 ~ H4, 기존 Ours 7명 모델 고정 · V 384 특징 위 읽기만 (생성 없음). F-3 우선(남은 메모리 6 GB 미만이면 기다림)
#  11-30 V-16: ARCHS=L0,L0r TAG=v16 (공유 선형 기준) · V-17: EXPORT=H3:1e-4:0.1:1352 O 대신 출력은 prism_v15 (h3_pred_sNN.json)
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_v15.sh > $W/logs/v15.log 2>&1 < /dev/null & disown
GPU=0 source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/common.sh" || exit 1
GPU=0; export CUDA_VISIBLE_DEVICES=0; PY=$W/venv/bin/python; O=$W/prism_v15; mkdir -p $O
wait_gpu_free v15
while [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 6000 ]; do sleep 60; done
echo "=== ${TAG:-v15} 시작 $(date +%H:%M:%S)"
(cd $W/run && $PY $PR/v15_read.py --repo $W/MinD-3D --data_root $DR --ckpt $W/prism_full/ausvp/model_final.pt --v9 $W/prism_v9/v9_feat.npz --v5 $W/prism_v9/v5_feat.npz --out $O ${ARCHS:+--archs $ARCHS} ${TAG:+--tag $TAG} ${EXPORT:+--export $EXPORT})
echo "=== ${TAG:-V15}_ALL_DONE $(date +%H:%M:%S)"
