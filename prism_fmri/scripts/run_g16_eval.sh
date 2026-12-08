#!/bin/bash
# G-16 1단계 104개 평가 (12-08, 사용자 20:52 "8지표 + 전체 물체 정성"): 4090이 prism_g16/in/{lam025_104,lam006_104}/에 보내면 바로
#  방향 = 그 모델 자기 토큰 대 12방위 yawsel(형상 단계가 P-10과 다름 — 기준 절차), 8지표 + CLIP. 평가 줄을 기다리지 않음(GPU 0 같이 씀)
# 사용: nohup bash .../run_g16_eval.sh > /home/oem/jhj/MinD-3D++/logs/g16_eval.log 2>&1 < /dev/null &
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
PY=$W/venv/bin/python; F=/home/oem/jhj/fair_eval; V=$F/fair_eval
export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
YS_P10=$W/prism_p10/yaw/yawsel.json
source <(sed -n '/^ready()/p;/^evalset()/,/^  echo "=== SET_DONE/p' $SD/run_q2_a19_g14.sh)
T=$W/prism_g16
echo "=== G-16 104 평가 걸어 둠 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h)"
done_n=0
while [ $done_n -lt 2 ]; do did=0
  for s in lam025_104 lam006_104; do [ -f $T/out/$s.done ] && continue; ready $T/in/$s || continue
    evalset $T $T/in/$s g16_$s own; did=1; done_n=$(ls $T/out/*.done 2>/dev/null | wc -l); done
  [ $did = 1 ] || sleep 60
done
echo "=== G16_EVAL_DONE $(date +%H:%M:%S)"
