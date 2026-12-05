#!/bin/bash
# FINAL-7 진행: 생성 세트 수 / 10 · 지금 세트 수 / 104 · 물체당 속도 · 생성 끝 예상 · 8지표 끝난 세트 수 / 10 (KST)
G=/home/oem/jhj/MinD-3D++/prism_final7; L=/home/oem/jhj/MinD-3D++/logs/final7.log; E=/home/oem/jhj/MinD-3D++/logs/final7_eval.log
grep -aE "FINAL-7 시작|GLB\||POST_DONE|Error|Traceback|멈춤|모자람|FINAL7_DONE" $L 2>/dev/null | tail -5
grep -aE "EVAL\||CV\||EVAL_DONE|SKIP" $E 2>/dev/null | tail -3 | cut -c1-200
st=$(grep -a "GEN|" $L | head -1 | cut -d'|' -f4); dn=$(grep -ac "GLB|" $L); cur=$(grep -a "GEN|" $L | tail -1 | cut -d'|' -f2)
n=$(ls $G/gen/$cur/*/*.glb 2>/dev/null | wc -l); tot=$(( dn * 104 + (dn < 10 ? n : 0) ))
if [ -n "$st" ] && [ $tot -gt 0 ]; then el=$(( $(date +%s) - $(date -d "$st" +%s) )); [ $el -lt 0 ] && el=$(( el + 86400 )); per=$(( el / tot )); left=$(( (1040 - tot) * per ))
  echo "생성 세트 $dn/10 (지금 $cur $n/104) | 물체당 ${per}s | 생성 남은 약 $((left/60))분 | 생성 끝 예상 $(date -d "+$left sec" +%H:%M) KST"; fi
echo "8지표 끝 $(grep -ac '^CV|' $E 2>/dev/null)/10 (p1 5개 먼저, 한 세트 약 70분 — 3번 실측)"
nvidia-smi -i 0 --query-gpu=utilization.gpu,memory.used --format=csv,noheader
