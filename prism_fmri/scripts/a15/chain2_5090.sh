#!/bin/bash
# A15 체인 다시 짜기 (총괄 12-18 02:56: MinD-3D++ 7명 8지표 뺌): 지금 도는 피험자 7(PID 인자)이 끝나면 → 피험자 8 → 2 · 3 · 5 · 6 (보정 전도 8지표)
D=$(cd "$(dirname "$0")" && pwd); W=/home/oem/jhj/MinD-3D++
while [ -d /proc/$1 ]; do sleep 60; done; echo "=== 피험자 7 끝 확인 $(date '+%m-%d %H:%M:%S')"
bash $D/run_a15.sh base 8 $W/prism_g33/s8/glb_lora $W/prism_g33/s8/yaw_lora/yawsel.json
for s in 2 3 5 6; do bash $D/run_a15.sh base $s $W/from4090/base_glb_s$s $W/from4090/base_yawsel_s$s.json b0; done
echo "=== A15_CHAIN_END $(date '+%m-%d %H:%M:%S')"
