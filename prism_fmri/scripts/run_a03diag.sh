#!/bin/bash
# A03 원인 분석 ①②③' (총괄 12-15 14:03) — 4090 GPU $GPU
W=~/neuro3d_work/jhj/MinD-3D++; MG=~/neuro3d_work/jhj/meshgen_tools; A=$W/prism_a03; PR=$W/mind_neural3d/prism_fmri
export CUDA_VISIBLE_DEVICES=$GPU
cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1
echo "=== A03 진단 시작 $(date '+%m-%d %H:%M:%S') GPU $GPU 코드 $(md5sum $PR/a03_diag.py | cut -c1-8)"
taskset -c 5-9,15-19 nice -n 10 ionice -c2 -n7 python $PR/a03_diag.py --trellis_repo $MG/repo/third_party/TRELLIS --tok $W/prism_g28/feat/sub-0001/train --z $A/lat150 --v0 $A/diag/v0 \
  --train_list $A/diag/v0/train_keep.txt --val_list $A/diag/v0/val_keep.txt --out $A/diag/diag.json 2>&1 | grep -v Warning
echo "=== 끝 $(date '+%m-%d %H:%M:%S')"
