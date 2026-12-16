#!/bin/bash
# A14 P2 (총괄 인계 12-16): t 구간별 통로 민감도 · 렌더 손실 기울기 (val 26개, 학습 없음)
SD=$(cd "$(dirname "$0")/.." && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=0
A=$W/prism_a14; L=$W/prism_a03/lat150; TR=$MG/repo/third_party/TRELLIS; mkdir -p $A/p2
echo "=== A14 P2 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cat $A/code/COMMIT)"; wait_gpu_free a14_p2
(cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python $A/code/prism_fmri/a14_p2.py --trellis_repo $TR --lat $L --val $L/val_uids.txt --app_npz $W/prism_a9/app_target_global.npz --p1 $A/p1 --ann $W/data/fMRI-Shape/annotations/core_train_list.txt --out $A/p2/p2.json) 2>&1 | grep -aE "^\[|A14_P2|Error|Traceback"
echo "=== A14_P2_END $(date '+%m-%d %H:%M:%S')"
