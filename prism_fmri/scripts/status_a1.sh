#!/bin/bash
# A-1 진행: watch -n 1 bash status_a1.sh — ㉯ 읽기 피험자 수 · ㉮ 세트별 GLB 끝난 수/104 · 속도 · 종료 시각(KST) · 뒤처리
W=/home/oem/jhj/MinD-3D++; A=$W/prism_a1; SN=${SUBN:-01}
echo "㉯ 읽기 $(ls $A/read/a1_sub-*.json 2>/dev/null | wc -l)/7 | $(grep -aE '^sub|A1_READ' $W/logs/a1_read.log 2>/dev/null | tail -1 | cut -c1-80)"
for s in b_scalar c_part d_partcol e_wholecol; do d=$A/gen_s$SN/$s/glb; k=$(ls $d/*/*.glb 2>/dev/null | wc -l)
  if [ $k -gt 0 ] && [ $k -lt 104 ]; then t=$(stat -c %Y $(ls -dtr $d/*/ | head -1)); e=$(( $(date +%s) - t )); echo "㉮ $s GLB $k/104 · $(python3 -c "print(round($k/max($e,1)*60,2))")개/분 · 끝 $(date -d @$(( $(date +%s) + (104 - k) * e / k )) +%H:%M) KST"
  else echo "㉮ $s GLB $k/104 $(grep -h POST $W/logs/a1_post_${s}_s$SN.log 2>/dev/null)"; fi; done
grep -aE "^===|CV\|" $W/logs/a1_gen.log 2>/dev/null | tail -2 | cut -c1-160
