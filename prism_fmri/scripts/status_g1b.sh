#!/bin/bash
# G-1b 진행: watch -n 1 bash status_g1b.sh — 단계 · GLB 끝난 수/104 · 속도 · 종료 시각(KST)
W=/home/oem/jhj/MinD-3D++; G=$W/prism_g1b
grep -aE "^===|PATHCHK|^GLB|^CV|형상 flow" $W/logs/g1b.log 2>/dev/null | tail -6 | cut -c1-180
for n in 01 06; do d=$G/gen/s$n/glb; k=$(ls $d/*/*.glb 2>/dev/null | wc -l)
  if [ $k -gt 0 ] && [ $k -lt 104 ]; then s=$(stat -c %Y $(ls -d $d/*/ | head -1)); e=$(($(date +%s) - s)); r=$(python3 -c "print(round($k/$e*60,2))")
    echo "s$n GLB $k/104 · ${r}개/분 · 끝 $(date -d @$(( $(date +%s) + (104 - k) * e / k )) +%H:%M) KST"; else echo "s$n GLB $k/104"; fi; done
