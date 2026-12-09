#!/bin/bash
# G-20k-all 5090 몫 (12-09, 총괄 · 4090): 피험자 3 · 6 · 8 test 104 (4090 생성, prism_g20k/in/sub-000N/{glb, tokens}) — 피험자 1과 같은 절차
#  자기 토큰 12방위 yawsel → 같은 번들 8지표 + CLIP + 밝기. 평가 이름 g20k_s<N>. G-20s와 GPU 0을 나눠 씀(이쪽이 우선 — 도착하면 바로)
# 사용: nohup bash .../run_g20k_all_5090.sh > /home/oem/jhj/MinD-3D++/logs/g20k_all.log 2>&1 < /dev/null &
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
PY=$W/venv/bin/python; F=/home/oem/jhj/fair_eval; V=$F/fair_eval
export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
YS_P10=$W/prism_p10/yaw/yawsel.json
source <(sed -n '/^ready()/p;/^evalset()/,/^  echo "=== SET_DONE/p' $SD/run_q2_a19_g14.sh)
T=$W/prism_g20k/all; mkdir -p $T
echo "=== G-20k-all 5090 걸어 둠 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h)"
for n in 3 6 8; do
  S=$W/prism_g20k/in/sub-000$n
  until [ -f $S/glb/glb.sha256 ] && [ $(ls $S/glb/*/*.glb 2>/dev/null | wc -l) -ge 104 ] && [ $(ls $S/tokens 2>/dev/null | wc -l) -ge 104 ]; do sleep 60; done
  ln -sfn $S/glb $S/gen; ln -sfn $S/glb/glb.sha256 $S/glb.sha256
  evalset $T $S g20k_s$n own
  echo "DONE_SUB $n | $V/out/g20k_s$n/values.txt | $V/out/g20k_s$n/dist_perobj.csv | $(date +%H:%M:%S)"
done
echo "=== G20K_ALL_5090_DONE $(date +%H:%M:%S)"
