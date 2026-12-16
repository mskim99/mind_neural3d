#!/bin/bash
# MS-2 ⓪-a (12-11 총괄 인계, 사용자 확인 11:10): P-12 생성(GPU 0)이 끝나 GPU가 비면 ViT 특징(짧게) → CPU에서 층별 판독
# GPU: 0 · 3 중 빈 메모리 6 GB 이상 · 다른 사람 없는 쪽 (평가가 우선 — 생성 중인 GPU에는 안 올림)
J=/home/jhj/neuro3d_work/jhj; W=$J/MinD-3D++; PR=$W/mind_neural3d/prism_fmri
source $PR/scripts/common.sh > /dev/null
CPU="taskset -c 5-9,15-19 nice -n 10 ionice -c2 -n7"; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "=== MS-2 (a) 시작 $(date '+%m-%d %H:%M:%S')"
until [ -f $W/prism_p12/in/APAC_C/glb.sha256 ]; do sleep 60; done; echo "P-12 생성 끝 확인 $(date +%H:%M:%S)"
pick() { while true; do best=""; bf=0
  for g in 0 3; do [ -n "$(CUDA_VISIBLE_DEVICES=$g others_on_gpu)" ] && continue
    [ -n "$(nvidia-smi -i $g --query-compute-apps=pid --format=csv,noheader | xargs -r ps -o args= -p 2>/dev/null | grep 'trellis_tools.py gen')" ] && continue
    f=$(nvidia-smi -i $g --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' '); [ "$f" -gt "$bf" ] && { bf=$f; best=$g; }; done
  [ -n "$best" ] && [ $bf -ge 6000 ] && { echo $best; return; }; sleep 120; done; }
g=$(pick); echo "ViT 특징 GPU $g $(date +%H:%M:%S)"
(cd $W/MinD-3D && CUDA_VISIBLE_DEVICES=$g $CPU ../venv/bin/python $PR/ms2_feat.py ../prism_p10/run/model_final.pt ../data/fMRI-Shape ../prism_ms2/feat sub-0001 sub-0002 sub-0003 sub-0005 sub-0006 sub-0007 sub-0008)
[ $(ls $W/prism_ms2/feat/*.npz 2>/dev/null | wc -l) -ge 7 ] || { echo "특징 7개 아님 — 멈춤"; exit 1; }
cd $W && $CPU $J/meshgen_tools/venv/bin/python $PR/ms2.py --parts a --jobs 4
echo "=== MS2A_DONE $(date '+%m-%d %H:%M:%S')"
