#!/bin/bash
# A19 진행 확인: watch -n 1 bash /home/oem/jhj/MinD-3D++/prism_a19/code/prism_fmri/scripts/a19/status_a19.sh
A=/home/oem/jhj/MinD-3D++/prism_a19; Q=$A/q; FE=/home/oem/jhj/fair_eval/fair_eval/out
N=$(ls -d $Q/*.done 2>/dev/null | wc -l); T0=$(stat -c %Y $A/PREP_DONE 2>/dev/null || date +%s); NOW=$(date +%s)
echo "A19 세트 $N / 25 끝 | 관문 $( [ -f $A/gate_ok ] && echo 통과 || { [ -f $A/gate_hold ] && echo '보류(총괄 결정 대기)' || echo '대기'; })"
for d in $Q/*.claim; do [ -d "$d" ] || continue; j=$(basename $d .claim); [ -f $Q/$j.done ] && continue
  g=$(ls $A/gen/$j/*/*.glb 2>/dev/null | wc -l); st="생성 $g/104"; [ $g = 104 ] && st="후처리 · 평가 ($(ls -d $A/pp/$j/r0_* 2>/dev/null | wc -l)/4 렌더$( [ -d $FE/A19_$j/render_R2 ] && echo ', R2 렌더 '$(ls $FE/A19_$j/render_R2 | wc -l)'/104'))"
  echo "  GPU $(cut -d' ' -f1 $d/info) | $j | $st | 시작 $(cut -d' ' -f2- $d/info)"; done
if [ $N -gt 0 ]; then R=$(( (NOW - T0) / N )); L=$(( 25 - N )); W=$(ls $Q/*.claim/info 2>/dev/null | xargs -r cut -d' ' -f1 | sort -u | wc -l); [ $W -lt 1 ] && W=1
  echo "속도 세트당 $((R / 60))분(작업자 $W개 합) | 남은 $L세트 | 끝 예상 $(date -d @$(( NOW + R * L )) '+%m-%d %H:%M') KST"; fi
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
