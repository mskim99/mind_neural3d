#!/bin/bash
# G-1c 진행: watch -n 1 bash status_g1c.sh — 조건 · 피험자별 GLB 끝난 수/104 · 속도 · 종료 시각(KST)
W=/home/oem/jhj/MinD-3D++; G=$W/prism_g1c
for c in mix05 s2000; do for n in 01 06; do d=$G/$c/s$n/glb; k=$(ls $d/*/*.glb 2>/dev/null | wc -l)
  if [ $k -gt 0 ] && [ $k -lt 104 ]; then t=$(stat -c %Y $(ls -dtr $d/*/ | head -1)); e=$(( $(date +%s) - t )); echo "$c s$n GLB $k/104 · 끝 $(date -d @$(( $(date +%s) + (104 - k) * e / k )) +%H:%M) KST"
  else echo "$c s$n GLB $k/104"; fi; done; done
grep -aE "^===|CV\|" $W/logs/g1c.log 2>/dev/null | tail -3 | cut -c1-150
