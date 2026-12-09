#!/bin/bash
# A-18b (12-09, 총괄 전달 · 사용자 13:15 "β 0.6과 0.8은 8지표로 고르자"): 밝기 쌍 ① β 0.6 · 0.8 (4090 생성, prism_a18/in/s3_b06 · s4_b08) 8지표 + 밝기 · 채도
#  A-18 세 세트와 같은 평가: 형상 단계가 P-10과 같아 P-10 yawsel 그대로(A-18과 같은 절차), R2 · 고정 축, CLIP. G-19c 끝난 뒤, GPU 0만
# 사용: nohup bash .../run_a18b.sh > /home/oem/jhj/MinD-3D++/logs/a18b.log 2>&1 < /dev/null &
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
PY=$W/venv/bin/python; F=/home/oem/jhj/fair_eval; V=$F/fair_eval
export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
YS_P10=$W/prism_p10/yaw/yawsel.json
source <(sed -n '/^ready()/p;/^evalset()/,/^  echo "=== SET_DONE/p' $SD/run_q2_a19_g14.sh)
T=$W/prism_a18
echo "=== A-18b 걸어 둠 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h)"
until grep -q -E "G19C_DONE|Traceback" $W/logs/g19c.log; do sleep 60; done
for s in s3_b06 s4_b08; do until ready $T/in/$s; do sleep 60; done; evalset $T $T/in/$s a18_$s p10; done
$PY $W/logs/bright_sets.py p10_s1 a18_s0_b0 a18_s2_b05 a18_s3_b06 a18_s4_b08 a18_s1_b1 > $T/out/bright_b.txt 2>&1; cat $T/out/bright_b.txt
echo "=== A18B_DONE $(date +%H:%M:%S)"
