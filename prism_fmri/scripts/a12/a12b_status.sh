#!/bin/bash
# A12 재실행 진행 확인: watch -n 1 bash /home/oem/jhj/MinD-3D++/prism_a12/code/prism_fmri/scripts/a12/a12b_status.sh
A=/home/oem/jhj/MinD-3D++/prism_a12; L=$A/logs/runb.log; now=$(date +%s); st=$(grep -m1 -oE '[0-9]{2}-[0-9]{2} [0-9:]{8}' $L 2>/dev/null); t0=$(date -d "2026-$st" +%s 2>/dev/null || echo $now)
d=0; for n in Rnb1 Rnb2 Rnb3; do d=$((d + $(ls $A/r0_$n/*/0.png 2>/dev/null | wc -l))); done
e=$(ls /home/oem/jhj/fair_eval/fair_eval/out/a12_Rnb/render_R2/*/5.png 2>/dev/null | wc -l)
it=$(grep -c "^R0|Rnb" $L 2>/dev/null); stop=$(grep -cE "멈춤|^EVAL" $L 2>/dev/null)
tot=$(( (stop > 0 ? it : 3) * 104 + 104 )); dn=$((d + e)); el=$((now - t0))
sp=$(awk -v d=$dn -v e=$el 'BEGIN{print (e > 0 && d > 0) ? d / e * 60 : 0}')
left=$(awk -v t=$tot -v d=$dn -v s=$sp 'BEGIN{print (s > 0) ? int((t - d) / s * 60) : 0}')
echo "A12 재실행 $(date '+%m-%d %H:%M:%S') | 렌더 $dn / $tot (0번 뷰 $d · 평가 6뷰 물체 $e) · 속도 $(printf %.1f $sp) 물체/분 · 남은 ~$((left / 60 + 20))분 → 끝 $(date -d "@$((now + left + 1200))" '+%m-%d %H:%M') KST (평가 계산 20분 포함)"
grep -aE "^(=== A12|KB|R0|IT|EVAL)" $L 2>/dev/null | tail -8 | cut -c1-170
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
