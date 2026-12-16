#!/bin/bash
# A12 진행 확인: watch -n 1 bash /home/oem/jhj/MinD-3D++/prism_a12/code/prism_fmri/scripts/a12/a12_status.sh
A=/home/oem/jhj/MinD-3D++/prism_a12; L=$A/logs/run.log
now=$(date +%s); t0=$(stat -c %Y $A/logs/run.log 2>/dev/null || echo $now)
# 렌더 단계 = gt130(130) + base · Rga1 · Rga2 · Rna1 · Rna2 (각 104), 평가 2세트 × 6뷰 104
d=0; for x in gt130_r0:130 r0_base:104 r0_Rga1:104 r0_Rga2:104 r0_Rna1:104 r0_Rna2:104; do n=${x%%:*}; m=${x##*:}; c=$(ls $A/$n/*/0.png 2>/dev/null | wc -l); [ $c -gt $m ] && c=$m; d=$((d + c)); done
e=0; for v in a12_Rga a12_Rna; do c=$(ls /home/oem/jhj/fair_eval/fair_eval/out/$v/render_R2/*/5.png 2>/dev/null | wc -l); e=$((e + c)); done
tot=$((130 + 104 * 5)); el=$((now - t0)); sp=$(awk -v d=$d -v e=$el 'BEGIN{print (e > 0 && d > 0) ? d / e * 60 : 0}')
echo "A12 $(date '+%m-%d %H:%M:%S') | 0번 뷰 렌더 $d / $tot · 평가 렌더 $e / 208 · 속도 $(printf %.1f $sp) 장/분 · 시작 뒤 $((el / 60))분"
left=$(( (tot - d) * 4 + (208 - e) * 12 )); echo "남은 시간(추정) $((left / 60))분 → 끝 $(date -d "@$((now + left + 1200))" '+%m-%d %H:%M') KST (평가 계산 20분 포함)"
grep -aE "^(=== A12|TARGET|R0|K1|K2|EVAL)" $L 2>/dev/null | tail -8 | cut -c1-160
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
