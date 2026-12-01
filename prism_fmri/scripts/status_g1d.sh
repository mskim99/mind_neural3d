#!/bin/bash
# G-1d 진행: watch -n 1 bash status_g1d.sh — 생성 끝난 수/전체 · 속도 · 종료 시각(KST) · 뒤처리 단계
W=/home/oem/jhj/MinD-3D++; G=$W/prism_g1d
for X in AP APAC; do n=$([ $X = AP ] && echo 104 || echo 220); for c in fixed ft; do d=$G/$X/$c/glb; k=$(ls $d/*/*.glb 2>/dev/null | wc -l)
  if [ $k -gt 0 ] && [ $k -lt $n ]; then t=$(stat -c %Y $(ls -dtr $d/*/ | head -1)); e=$(( $(date +%s) - t )); echo "$X $c GLB $k/$n · $(python3 -c "print(round($k/max($e,1)*60,2))")개/분 · 끝 $(date -d @$(( $(date +%s) + (n - k) * e / k )) +%H:%M) KST"
  else echo "$X $c GLB $k/$n"; fi; done; done
grep -aE "^===|CV\||GLB\|" $W/logs/g1d.log 2>/dev/null | tail -3 | cut -c1-150
