#!/bin/bash
# A-11 ① (12-04, 5090 GPU 0, 총괄 인계 · 사용자 확인 19:13): 세밀함 정답을 입력 4(갈래 · V1~V4 · 피질 전체 · 고정 인코더) × 머리 2(커널 릿지 · Detail Regressor)로 읽기, 7명
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_a11.sh > /home/oem/jhj/MinD-3D++/logs/a11.log 2>&1 < /dev/null & disown
# 진행: watch -n 1 'grep -aE "A11_|Error|Traceback" /home/oem/jhj/MinD-3D++/logs/a11.log | tail -12'   (피험자 7명 × 입력 4 = A11_HEAD 28줄)
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
A=$W/prism_a11; PY=$W/venv/bin/python; mkdir -p $A
CK=$W/prism_full/aup_app_v384_noshapehead_semblock_nopatch_bank/model_final.pt; TG=$W/prism_a9/app_target_global.npz
for f in $CK $TG; do [ -f $f ] || { echo "없음 $f — 멈춤"; exit 1; }; done
echo "=== A-11 ① 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h)"
wait_gpu_free a11_read
cd $W/run && $PY $PR/a11_read.py --repo $W/MinD-3D --data_root $DR --ckpt $CK --tgt $TG --out $A 2>&1 | grep -aE "A11_|Error|Traceback|assert"
(cd $W && tar cf $A/a11_read.tar prism_a11/pred_*.npz prism_a11/a11_log.json)
echo "=== A11_READ_ALL_DONE $(date +%H:%M:%S)"
