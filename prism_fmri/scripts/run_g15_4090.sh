#!/bin/bash
# G-15 (12-08 총괄 인계, 사용자 확인 15:41): 특징(P-10 인코더 출력, 세 갈래 전) → Geometric Module 학습(스모크 20 step → 본 학습) → test 관문 값
# 사용: GPU=3 nohup bash run_g15_4090.sh > $W/prism_g15/logs/run.log 2>&1 &   (GPU가 우리 다른 작업으로 차 있으면 빌 때까지 기다림)
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
G=$W/prism_g15; CK=$W/prism_p10/run/model_final.pt; mkdir -p $G/logs
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
while [ $(nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=memory.used --format=csv,noheader,nounits) -gt 2000 ]; do [ -n "$(others_on_gpu)" ] && { echo "GPU $CUDA_VISIBLE_DEVICES에 다른 사람 — 멈춤"; exit 1; }; sleep 20; done
echo "=== G-15 시작 $(date '+%m-%d %H:%M:%S') | GPU $CUDA_VISIBLE_DEVICES | 코드 $(cd $PR && git log -1 --format=%h)"
[ -f $G/feat_s1.npz ] || (cd $W/MinD-3D && $W/venv/bin/python $PR/g15_feat.py --repo $W/MinD-3D --data_root $DR --ckpt $CK --sub sub-0001 --out $G/feat_s1.npz) 2>&1 | grep -aE "train|test|DONE|Error|Traceback"
C="--feat $G/feat_s1.npz --zgt $W/prism_v4/zgt --tgt $W/data/shape_targets --trellis_repo $MG/repo/third_party/TRELLIS"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mgpy $PR/g15_train.py $C --out $G/smoke --steps 20 --val_every 20 > $G/logs/smoke.log 2>&1; grep -aE "^\[G-15\]|^step|G15_TEST|Error" $G/logs/smoke.log; grep -q G15_TEST $G/logs/smoke.log || { echo "스모크 실패 — 멈춤"; exit 1; }
mgpy $PR/g15_train.py $C --out $G/run --steps ${STEPS:-3000} > $G/logs/train.log 2>&1; grep -aE "^\[G-15\]|^step|G15_TEST|Error" $G/logs/train.log | tail -20
echo "=== G15_TRAIN_DONE $(date '+%m-%d %H:%M:%S')"
