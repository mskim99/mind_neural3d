#!/bin/bash
# A-12 진행: 세트별 생성 수 / 104 · 속도 · 남은 시간 · 끝나는 시각(KST)
A=/home/oem/jhj/MinD-3D++/prism_a12; L=/home/oem/jhj/MinD-3D++/logs/a12.log
grep -aE "A-12 시작|GEN\||GLB\||SET_DONE|A12_DONE|Error|Traceback|멈춤|기다림" $L 2>/dev/null | tail -8
SETS=(frz_base frz_a9gt ftA_a7gt); done_sets=0
for t in "${SETS[@]}"; do
  n=$(ls $A/gen/$t/*/*.glb 2>/dev/null | wc -l)
  grep -aq "SET_DONE|$t" $L 2>/dev/null && { done_sets=$((done_sets+1)); echo "$t 끝"; continue; }
  if [ $n -gt 0 ]; then
    s=$(grep -a "GEN|$t|start" $L | tail -1 | cut -d'|' -f4); el=$(( $(date +%s) - $(date -d "$s" +%s) ))
    per=$(( el / n )); left=$(( (104 - n) * per + (2 - done_sets) * (104 * per + 300) ))
    echo "$t 생성 $n/104 | 물체당 ${per}s | 남은 약 $((left/60))분 | 끝 예상 $(date -d "+$left sec" +%H:%M) KST"
  else echo "$t 대기"; fi
done
nvidia-smi -i 0 --query-gpu=utilization.gpu,memory.used --format=csv,noheader
