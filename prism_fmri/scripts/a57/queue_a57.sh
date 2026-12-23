#!/bin/bash
# A57 이어 띄우기 (사용자 12-23 14:56 "0번에서 다시", 총괄 인계): 앞 피험자 생성이 끝나면 다음 피험자. 띄우기 전에 피험자 1(A55) 결과가 나와 있으면 10-way(7명 − 1명) 짝 차 구간이 0 아래인지 보고, 그렇거나 계산이 안 되면 멈춤
# 사용: GPU=0 bash queue_a57.sh <앞 피험자> <다음 피험자 …>
: "${GPU:?}"; D=$(cd "$(dirname "$0")" && pwd); W=/home/oem/jhj/MinD-3D++; R=$W/prism_a57; FE=/home/oem/jhj/fair_eval; V=$FE/fair_eval/out/A55_s1/values.txt; J=$R/pair_s1.json; ts() { date '+%m-%d %H:%M:%S'; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID TORCH_HOME=$FE/torch_home OMP_NUM_THREADS=4; taskset -cp 6-11,18-23 $$ > /dev/null; renice -n 15 -p $$ > /dev/null; ionice -c2 -n7 -p $$
p=$1; shift; echo "QUEUE|시작 $(ts)|$p 다음 $*"
for k in "$@"; do
  while ! grep -aq '^GEN|피험자 '$p'|104 / 104' $R/logs/s$p.log; do   # 앞 피험자가 생성 전에 죽었으면 멈춤
    pgrep -f "run_a57.sh $p\$" > /dev/null || { sleep 5; grep -aq '^GEN|피험자 '$p'|104 / 104' $R/logs/s$p.log || { echo "QUEUE|피험자 $p가 생성 전에 끝남 — 멈춤 $(ts)"; exit 1; }; }; sleep 20; done
  if grep -aq '=== A55_END' $W/prism_a55/logs/run.log && grep -aq '^FPD' $V; then
    [ -s $J ] || (until [ "$(nvidia-smi -i $GPU --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 6000 ]; do sleep 20; done; CUDA_VISIBLE_DEVICES=$GPU $FE/venv/bin/python $D/../../a57_pair.py A43_off_s1 A55_s1 $J nway > $R/logs/pair_s1.log 2>&1)
    [ -s $J ] || { echo "GATE|짝 비교 실패 — 멈춤 $(ts)"; exit 1; }
    python3 -c "import json, sys; m=json.load(open('$J'))['metric']['10way']; print('GATE|피험자 1 10-way 7명 − 1명', round(m['d'], 4), [round(x, 4) for x in m['ci']]); sys.exit(m['ci'][1] < 0)" || { echo "GATE|0 아래 — 피험자 $k를 띄우지 않고 멈춤 $(ts)"; exit 1; }
  else echo "GATE|피험자 1 결과가 아직 없음 — 이어 감 $(ts)"; fi
  sleep 5; echo "QUEUE|피험자 $k 띄움 $(ts)"; GPU=$GPU setsid -f bash $D/run_a57.sh $k > $R/logs/s$k.log 2>&1 < /dev/null; sleep 30; p=$k
done; echo "QUEUE|끝 $(ts)"
