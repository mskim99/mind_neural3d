#!/bin/bash
# A15 5090 순서: ① 피험자 7 · 8 → ② MinD-3D++ 1 · 2 · 3 · 5 · 6 · 7 · 8 → ① 피험자 2 · 3 · 5 · 6 (4090이 보낸 GLB · yawsel이 있으면)
D=$(cd "$(dirname "$0")" && pwd); W=/home/oem/jhj/MinD-3D++
for s in 7 8; do bash $D/run_a15.sh base $s $W/prism_g33/s$s/glb_lora $W/prism_g33/s$s/yaw_lora/yawsel.json; done
for s in 1 2 3 5 6 7 8; do bash $D/run_a15.sh mpp $s; done
for s in 2 3 5 6; do
  G=$W/from4090/base_glb_s$s; Y=$W/from4090/base_yawsel_s$s.json
  until [ -f $G/READY ] && [ -f $Y ]; do sleep 300; done
  bash $D/run_a15.sh base $s $G $Y b0
done
echo "=== A15_CHAIN_END $(date '+%m-%d %H:%M:%S')"
