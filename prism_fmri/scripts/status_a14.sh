#!/bin/bash
# A-14 진행: 단계 · 생성 GLB 수 / 104 · 물체당 속도 · 생성 끝 예상 · 전체 끝 예상(평가 약 35분 추정, KST)
W=/home/oem/jhj/MinD-3D++; A=$W/prism_a14; L=$W/logs/a14.log
grep -aE "시작|GREY|DINO|GLB|YAWAPPLY|EVAL|CV|DONE|멈춤|Error|Traceback" $L 2>/dev/null | tail -5 | cut -c1-220
n=$(ls $A/gen/grey/*/*.glb 2>/dev/null | wc -l); st=$(stat -c %Y $(ls -dtr $A/gen/grey/*/ 2>/dev/null | head -1) 2>/dev/null)
if [ $n -gt 0 ] && [ $n -lt 104 ] && [ -n "$st" ]; then el=$(( $(date +%s) - st )); per=$(( el / n )); left=$(( (104 - n) * per ))
  echo "생성 $n/104 | 물체당 약 ${per}s | 생성 끝 예상 $(date -d "+$left sec" +%H:%M) · 전체 끝 예상 $(date -d "+$(( left + 2100 )) sec" +%H:%M) KST (추정)"; else echo "생성 $n/104"; fi
nvidia-smi -i 0 --query-gpu=utilization.gpu,memory.used --format=csv,noheader
