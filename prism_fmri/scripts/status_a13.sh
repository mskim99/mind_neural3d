#!/bin/bash
# A-13 진행: 단계별 수 / 104 · 속도 · 남은 시간 · 끝 예상(KST, 생성 단계 기준)
A=/home/oem/jhj/MinD-3D++/prism_a13; L=/home/oem/jhj/MinD-3D++/logs/a13.log
grep -aE "A-13 시작|GEN\||GLB\||YAW|EVAL\||CV\||SET_DONE|A13_DONE|Error|Traceback|멈춤|기다림" $L 2>/dev/null | tail -8
n=$(ls $A/gen/frz_rraw/*/*.glb 2>/dev/null | wc -l)
if [ $n -gt 0 ] && [ $n -lt 104 ]; then s=$(grep -a "GEN|frz_rraw|start" $L | tail -1 | cut -d'|' -f4); el=$(( $(date +%s) - $(date -d "$s" +%s) )); per=$(( el / n )); left=$(( (104 - n) * per ))
  echo "생성 $n/104 | 물체당 ${per}s | 생성 남은 약 $((left/60))분 | 생성 끝 예상 $(date -d "+$left sec" +%H:%M) KST (그 뒤 방향 · 8지표 2세트 약 60 ~ 80분, 추정)"; else echo "생성 $n/104"; fi
echo "방향 렌더 $(ls -d $A/yaw/render/*/ 2>/dev/null | wc -l)/104 | 보정 base $(ls $A/yawg/frz_base/*/*.glb 2>/dev/null | wc -l) rraw $(ls $A/yawg/frz_rraw/*/*.glb 2>/dev/null | wc -l)"
nvidia-smi -i 0 --query-gpu=utilization.gpu,memory.used --format=csv,noheader
