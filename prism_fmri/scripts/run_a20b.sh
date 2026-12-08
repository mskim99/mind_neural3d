#!/bin/bash
# A-20b (12-08, 총괄 인계 · 사용자 확인 18:13): 밝기 쌍 ② "dark → bright, vivid" β 1 104개 8지표 — 4090이 prism_a20/in/p2_b1_104/에 보내면 바로(평가 줄을 기다리지 않음, GPU 0을 같이 씀)
#  방향 = P-10 yawsel(형상 단계 같음). 8지표 + CLIP + 밝기 · 채도(bright_sets.py: P-10 · ① A-18 β1 · ② A-20 β1)
# 사용: nohup bash .../run_a20b.sh > /home/oem/jhj/MinD-3D++/logs/a20b.log 2>&1 < /dev/null &
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
PY=$W/venv/bin/python; F=/home/oem/jhj/fair_eval; V=$F/fair_eval
export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
YS_P10=$W/prism_p10/yaw/yawsel.json
source <(sed -n '/^ready()/p;/^evalset()/,/^  echo "=== SET_DONE/p' $SD/run_q2_a19_g14.sh)
T=$W/prism_a20; S=$T/in/p2_b1_104
echo "=== A-20b 걸어 둠 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h)"
until ready $S; do sleep 60; done
evalset $T $S a20_b1 p10
$PY $W/logs/bright_sets.py p10_s1 a18_s1_b1 a20_b1 > $T/out/bright.txt 2>&1; cp $W/logs/bright_sets.json $T/out/bright_sets.json; cat $T/out/bright.txt
(cd $W && tar rf $T/a20_b1.tar prism_a20/out/bright.txt prism_a20/out/bright_sets.json)
echo "=== A20B_DONE $(date +%H:%M:%S)"
