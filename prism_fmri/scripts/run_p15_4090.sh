#!/bin/bash
# P-15 ⓪ (12-11): GPU 짧게(특징 · 토큰) → CPU 진단. 빈 쪽 GPU 0 · 3 (다른 사람 없음, 생성 · 평가와 메모리 겹치지 않게 12 GB 이상 빈 것)
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh > /dev/null || exit 1
O=$W/prism_p15; mkdir -p $O/logs; CPU="taskset -c 5-9,15-19 nice -n 10 ionice -c2 -n7"
pick() { while true; do for g in 0 3; do [ -n "$(CUDA_VISIBLE_DEVICES=$g others_on_gpu)" ] && continue
    f=$(nvidia-smi -i $g --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' '); [ "$f" -ge 12000 ] && { echo $g; return; }; done; sleep 60; done; }
if [ ! -f $O/feat/tokens.npz ]; then g=$(pick); echo "=== P-15 특징 시작 $(date '+%m-%d %H:%M:%S') GPU $g"
  (cd $W/MinD-3D && CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=5 $CPU ../venv/bin/python $PR/p15_feat.py ../prism_p10/run/model_final.pt $W/data/fMRI-Shape $W/MinD-3D $O/feat 2>&1 | grep -E "P15|Error|Traceback|assert" ); fi
[ -f $O/feat/tokens.npz ] || { echo "P-15 특징 실패 — 멈춤"; exit 1; }
echo "=== P-15 진단(CPU) 시작 $(date '+%m-%d %H:%M:%S')"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $CPU $MG/venv/bin/python $PR/p15.py --feat $O/feat --out $O --jobs 4 2>&1 | grep -vi warn
echo "=== P15_DONE $(date '+%m-%d %H:%M:%S')"
