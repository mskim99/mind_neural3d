#!/bin/bash
# A14 S1 학습 (총괄 21:1x): 렌더 진짜 λ1(기울기 비 × 1) · λ2(× 0.25) 먼저, 옆에 L_FM 진짜 · L_FM 섞기. 렌더 섞기 λ*는 λ를 고른 뒤 따로 (STAGE=shuf LAM=…)
SD=$(cd "$(dirname "$0")/.." && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=0
A=$W/prism_a14; L=$W/prism_a03/lat150; TR=$MG/repo/third_party/TRELLIS; O=$A/s1; mkdir -p $O $A/logs
ts() { date '+%m-%d %H:%M:%S'; }
tr1() {   # tr1 <이름> <추가 인자…>
  local n=$1; shift
  (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python $A/code/prism_fmri/a14_s1_train.py --trellis_repo $TR --lat $L --masks $O/masks --app_npz $W/prism_a9/app_target_global.npz --p1 $A/p1 --ann $W/data/fMRI-Shape/annotations/core_train_list.txt --out $O/$n "$@") > $A/logs/s1_$n.log 2>&1
  echo "TRAIN|$n|$(grep -a A14_S1_TRAIN_DONE $A/logs/s1_$n.log | cut -c1-200)|$(grep -a -m1 -E 'Error|Traceback' $A/logs/s1_$n.log)|$(ts)"; }
echo "=== A14 S1 학습 ${STAGE:-first} 시작 $(ts) | 코드 $(cat $A/code/COMMIT)"; wait_gpu_free a14_s1
if [ "${STAGE:-first}" = first ]; then
  tr1 fm_true & P1=$!; tr1 rd_true_l1 --lam_auto 1; wait $P1
  tr1 fm_shuf --shuffle 1 & P2=$!; tr1 rd_true_l2 --lam_auto 0.25; wait $P2
else
  tr1 rd_shuf --shuffle 1 --lam ${LAM:?LAM 필요}
fi
echo "=== A14_S1_TRAIN_${STAGE:-first}_END $(ts)"
