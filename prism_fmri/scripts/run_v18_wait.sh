#!/bin/bash
# V-18 · V-18b 빈 자리 기다렸다 붙이기 (11-30): 돌고 있는 갈래(로그에 "V-18 시작"이 있고 V18_LANE_DONE이 없는 v18_L*.log, 자기 것 빼고)가
#  WAIT_LANES개(기본 3) 밑이 되면 run_v18.sh를 그대로 실행 (환경 변수 LANE · JOBS · USE 그대로 넘김). 기다리는 동안은 GPU · CPU 안 씀
#  run_v18.sh를 고치지 않으려고 따로 둠 (돌고 있는 갈래가 그 파일을 읽는 중)
# 사용: LANE=3b JOBS="1:c5" USE="…" nohup bash …/run_v18_wait.sh > …/logs/v18_L3b.log 2>&1 < /dev/null & disown
W=/home/oem/jhj/MinD-3D++; N=${WAIT_LANES:-3}; LANE=${LANE:?LANE 필요}
running() { for f in $W/logs/v18_L*.log; do [ "$f" = "$W/logs/v18_L$LANE.log" ] && continue; grep -aq "V-18 시작" $f && ! grep -aq V18_LANE_DONE $f && echo $f; done | wc -l; }
echo "=== 빈 자리 기다림 (갈래 $LANE · $JOBS, 돌고 있는 갈래 $(running)개, $N개 밑이면 시작) $(date +%H:%M:%S)"
while [ $(running) -ge $N ]; do sleep 60; done
exec bash "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/run_v18.sh"
