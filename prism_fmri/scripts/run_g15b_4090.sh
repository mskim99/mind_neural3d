#!/bin/bash
# G-15b (12-08 총괄 인계, 사용자 확인 16:04): Geometric Module 학습 점검 — 진단 → 입력별(정답 PCA · DINOv2 · CLIP · 인코더 · Semantic) 고친 학습 → lr 두 값
# 사용: GPU=3 nohup bash run_g15b_4090.sh > $W/prism_g15b/logs/run.log 2>&1 &   (GPU가 우리 다른 작업으로 차 있으면 빌 때까지 기다림)
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
G=$W/prism_g15b; mkdir -p $G/logs; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
while [ $(nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=memory.used --format=csv,noheader,nounits) -gt 2000 ]; do [ -n "$(others_on_gpu)" ] && { echo "GPU $CUDA_VISIBLE_DEVICES에 다른 사람 — 멈춤"; exit 1; }; sleep 20; done
echo "=== G-15b 시작 $(date '+%m-%d %H:%M:%S') | GPU $CUDA_VISIBLE_DEVICES | 코드 $(cd $PR && git log -1 --format=%h)"
C="--feat $W/prism_g15/feat_s1.npz --g13feat $W/prism_g13/feat/sub-0001.npz --zgt $W/prism_v4/zgt --tgt $W/data/shape_targets --trellis_repo $MG/repo/third_party/TRELLIS"
run() { n=$1; shift; mgpy $PR/g15b_train.py $C --out $G/$n "$@" > $G/logs/$n.log 2>&1; grep -aE "^\[G-15b\]|G15B_TEST|Error" $G/logs/$n.log | sed "s/^/[$n] /"; }
run diag_orig --input enc --kl 0 --full_frac 0 --steps 200 --diag 200
run pca --input pca
run enc --input enc
run dino --input dino
run clip --input clip
run sem --input sem
run enc_lr1e3 --input enc --lr 1e-3
run enc_lr1e4 --input enc --lr 1e-4
echo "=== G15B_DONE $(date '+%m-%d %H:%M:%S')"
