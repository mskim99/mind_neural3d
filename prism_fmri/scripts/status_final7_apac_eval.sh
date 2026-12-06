#!/bin/bash
# FINAL-7 AP · APAC 5090 평가 진행: 단계 · 12방위 렌더 장 수 / 전체 · 장당 속도 · 렌더 끝 예상 · 지표 끝 세트 수 / 4 (KST)
G=/home/oem/jhj/MinD-3D++/prism_final7; L=/home/oem/jhj/MinD-3D++/logs/final7_apac_eval.log
grep -aE "시작|YAW\||YAWSEL|EVAL\||CV\||SHAPE_DONE|Error|Traceback|멈춤|건너뜀|DONE" $L 2>/dev/null | tail -6 | cut -c1-220
r=$(grep -a "|render|start|" $L | tail -1); X=$(echo "$r" | cut -d'|' -f2); st=$(echo "$r" | cut -d'|' -f5)
if [ -n "$X" ] && [ ! -f $G/yaw/$X/yawsel.json ]; then tot=$([ $X = AP ] && echo 1248 || echo 2640); n=$(find $G/yaw/$X/render -name '*.png' 2>/dev/null | wc -l)
  el=$(( $(date +%s) - $(date -d "$st" +%s) )); [ $el -lt 0 ] && el=$(( el + 86400 ))
  [ $n -gt 0 ] && { per10=$(( el * 10 / n )); left=$(( (tot - n) * el / n )); echo "$X 12방위 렌더 $n/$tot | 장당 $((per10/10)).$((per10%10))s | 남은 약 $((left/60))분 | 렌더 끝 예상 $(date -d "+$left sec" +%H:%M) KST"; }; fi
echo "지표 끝 $(grep -ac '^CV|' $L 2>/dev/null)/4 (AP 8지표 한 세트 약 40분 추정 · APAC 형태 지표 한 세트 약 10분 추정)"
nvidia-smi -i 0 --query-gpu=utilization.gpu,memory.used --format=csv,noheader
