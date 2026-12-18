#!/bin/bash
# A13 진행: watch -n 1 bash status_a13.sh — 생성 끝난 수 / 936(9세트 × 104) · 속도 · 남은 시간 · 생성 끝 시각(KST), 후처리 · 평가 끝난 세트 수 / 9
A=/home/oem/jhj/MinD-3D++/prism_a13; n=$(ls $A/gen/*/*/*.glb 2>/dev/null | wc -l); N=936
t0=$(stat -c %Y $A/dino 2>/dev/null || date +%s); now=$(date +%s); el=$((now - t0)); sp=$(awk -v n=$n -v e=$el 'BEGIN{print (n > 0 ? e / n : 0)}'); left=$(awk -v s=$sp -v n=$n -v N=$N 'BEGIN{printf "%d", s * (N - n)}')
echo "생성 $n / $N · $(awk -v s=$sp 'BEGIN{printf "%.1f", s}') 초/개 · 남은 $((left / 3600))시간 $((left % 3600 / 60))분 · 생성 끝 $(TZ=Asia/Seoul date -d @$((now + left)) '+%m-%d %H:%M') KST · 후처리 · 평가 $(grep -l EVAL $A/logs/pp_*.log 2>/dev/null | wc -l) / 9"
tail -3 $A/logs/a13.log
