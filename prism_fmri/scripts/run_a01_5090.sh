#!/bin/bash
# A01 (12-14 총괄 인계, 사용자 확인 16:05): 외형 정보량 1024 대 384, 범주 평균 뺀 네 칸 — 학습 · 생성 없음
#  ① 정답(CPU, fair_eval venv: skimage · AlexNet) ② 특징 추출(GPU, 생성 · 평가와 같은 잠금 gpu_heavy.lock으로 짧게) ③ 판독(CPU)
# 사용: nohup bash run_a01_5090.sh > $W/prism_a01/a01.log 2>&1 < /dev/null & disown
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=0
O=$W/prism_a01; mkdir -p $O/feat; PY=$W/venv/bin/python; FPY=/home/oem/jhj/fair_eval/venv/bin/python; LK=$W/gpu_heavy.lock
CPU="taskset -c 6-11,18-23 nice -n 10 ionice -c2 -n7"
echo "=== A01 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h)"
[ -f $O/targets.npz ] || TORCH_HOME=/home/oem/jhj/fair_eval/torch_home CUDA_VISIBLE_DEVICES="" $CPU $FPY $PR/a01_targets.py $W $O/targets.npz 2>&1 | grep -aE "A01_TGT_DONE|Error|Traceback"
[ $(ls $O/feat/feat_sub-*.npz 2>/dev/null | wc -l) = 7 ] || { wait_gpu_free a01; ( flock 9; cd $W/run && $CPU $PY $PR/a01_feat.py $W/MinD-3D $W/data/fMRI-Shape $W/ckpt4090/p10/model_final_5090.pt $O/feat 2>&1 | grep -aE "A01_FEAT|Error|Traceback" ) 9>$LK; }
CUDA_VISIBLE_DEVICES="" $CPU $PY $PR/a01_read.py $O/feat $O/targets.npz $O/a01_read.json 2>&1 | grep -aE "A01_READ|Error|Traceback"
echo "=== A01_DONE $(date '+%m-%d %H:%M:%S')"
