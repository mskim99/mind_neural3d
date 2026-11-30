#!/bin/bash
# B-0 3단계 (11-30, 사용자 확인 13:17): FiLM 주입 학습 (TRELLIS-text-base SLat flow 고정, 외형 정답 = prism_b0/enc) → 끝나면 run_b0_eval.sh
#  STEPS · LR · BS 바꿀 수 있음 (기본 3000 · 1e-4 · 4, 검증 10 %)
source "$(dirname "$0")/common.sh" || exit 1
B=$W/prism_b0; EO=${EO:-$B/enc}; mkdir -p $B/train
until [ -f $W/prism_f3/FIX2_DONE ] || [ "${NO_F3WAIT:-0}" = 1 ]; do sleep 60; done   # 15:4x: F-3 다시 하기(fix_f3.sh)가 먼저 (GPU 0 메모리)
wait_gpu_free b0_train
until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge ${FREE_MB:-12000} ]; do sleep 30; done
echo "=== 학습 시작 $(date +%H:%M:%S) · 외형 정답 $(ls $EO/latents | wc -l)개 ($EO)"
(cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python $PR/b0/b0_train.py --enc $EO --target $TGT/app_target.npz --out $B/train \
   --steps ${STEPS:-3000} --lr ${LR:-1e-4} --bs ${BS:-4} --every ${EVERY:-100}) || { echo "학습 실패"; exit 1; }
[ "${EVAL:-1}" = 1 ] && bash $PR/scripts/run_b0_eval.sh
