#!/bin/bash
# P01 ① (12-14 총괄 인계, 사용자 확인 16:43): 머리 7개 출력 섞기 범주 정확도 단계 — 추론만 GPU 잠금(gpu_heavy.lock)으로 짧게, 분석은 CPU. 학습 · 생성 없음, 9번 안 씀
# 사용: nohup bash run_p01_5090.sh > $W/prism_p01/p01.log 2>&1 < /dev/null & disown
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=0
O=$W/prism_p01; mkdir -p $O; PY=$W/venv/bin/python; LK=$W/gpu_heavy.lock; CPU="taskset -c 6-11,18-23 nice -n 10 ionice -c2 -n7"
echo "=== P01 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h)"
[ $(ls $O/p01_sub-*.npz 2>/dev/null | wc -l) = 8 ] || { wait_gpu_free p01; ( flock 9; cd $W/run && $CPU $PY $PR/p01_infer.py $W/MinD-3D $W/data/fMRI-Shape $W/ckpt4090/p10/model_final_5090.pt $O 2>&1 | grep -aE "P01_|Error|Traceback" ) 9>$LK; }
CUDA_VISIBLE_DEVICES="" $CPU $PY $PR/p01_an.py $O $W $O/p01_an.json 2>&1 | grep -aE "P01_|Error|Traceback"
echo "=== P01_DONE $(date '+%m-%d %H:%M:%S')"
