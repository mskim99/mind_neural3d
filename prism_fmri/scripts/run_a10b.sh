#!/bin/bash
# A-10b (12-04, 5090 GPU 0, 총괄 인계 · 사용자 확인 18:47): 외형 종류를 피질 원 신호(피질 전체 · V1 ~ V4 · 그 밖 시각 영역)에서 커널 릿지로 읽기 — 학습 없음
#  E-1(run_e1_gtp.sh)이 끝난 뒤 시작 · 라벨 = A-10 a10_labels.npz ($A/에 올려 둠) · 피험자 7명 + 4번(참고)
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_a10b.sh > /home/oem/jhj/MinD-3D++/logs/a10b.log 2>&1 < /dev/null & disown
# 진행: watch -n 1 'grep -aE "A10B_|Error|Traceback" /home/oem/jhj/MinD-3D++/logs/a10b.log | tail -10'
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
A=$W/prism_a10b; PY=$W/venv/bin/python; mkdir -p $A
[ -f $A/a10_labels.npz ] || { echo "라벨 없음 $A/a10_labels.npz — 멈춤"; exit 1; }
while pgrep -f run_e1_gtp.sh > /dev/null; do sleep 30; done   # E-1 먼저
echo "=== A-10b 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h)"
wait_gpu_free a10b_read
cd $W/run && $PY $PR/a10b_read.py --data_root $DR --labels $A/a10_labels.npz --out $A 2>&1 | grep -aE "A10B_|Error|Traceback|assert"
(cd $W && tar cf $A/a10b.tar prism_a10b/pred_*.npz prism_a10b/a10b_log.json)
echo "=== A10B_ALL_DONE $(date +%H:%M:%S)"
