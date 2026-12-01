#!/bin/bash
# A-1 ㉯ (12-01 사용자 확인 14:08): 부위별 고주파 · 색 읽기 확인 — F-3 모델 V 384 특징 + 커널 릿지, 피험자 7명 (학습 없음, GPU 0은 특징 추출만)
#  정답 $W/prism_a1/stim.npz (로컬 a1_targets.py 결과를 올림) → $W/prism_a1/read/a1_sub-00NN.json, 로그 $W/logs/a1_read.log
source "$(dirname "$0")/common.sh" || exit 1
A=$W/prism_a1; PY=$W/venv/bin/python; CK=$W/prism_full/ausvp_app_v384/model_final.pt; [ -f $A/stim.npz ] || { echo "없음 $A/stim.npz — 멈춤"; exit 1; }
wait_gpu_free a1_read; cd $W/run
for n in ${SUBS7:-01 02 03 05 06 07 08}; do
  [ -f $A/read/a1_sub-00$n.json ] || $PY $PR/a1_read.py --repo $W/MinD-3D --data_root $DR --ckpt $CK --targets $A/stim.npz --sub sub-00$n --out $A/read 2>&1 | grep -aE "^sub|  |A1_READ|Error|Traceback"
done
echo "=== A1_READ_ALL_DONE $(date +%H:%M:%S)"
