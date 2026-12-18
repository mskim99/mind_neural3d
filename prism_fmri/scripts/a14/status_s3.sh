#!/bin/bash
# A14 S3 진행: watch -n 1 bash status_s3.sh — 생성 끝난 물체 수(시드 42 GLB · 43 · 44 snap.done) / 전체(27세트 × 104) · 속도 · 남은 시간 · 종료 시각(KST, 생성만 — 뒤에 시드 42 후처리 · 평가 6 ~ 7세트 약 1시간씩 추정)
G=/home/oem/jhj/MinD-3D++/prism_a14/s3/gen; L=/home/oem/jhj/MinD-3D++/prism_a14/logs/s3.log
n=$(( $(ls $G/{base,a14,shuf}_s*_42/*/*.glb 2>/dev/null | wc -l) + $(ls $G/{base,a14,shuf}_s*_4[34]/*/snap.done 2>/dev/null | wc -l) )); N=$((27 * 104))
t0=$(stat -c %Y $G 2>/dev/null); now=$(date +%s); el=$((now - t0)); sp=$(awk -v n=$n -v e=$el 'BEGIN{print (n > 0 ? e / n : 0)}')
left=$(awk -v s=$sp -v n=$n -v N=$N 'BEGIN{printf "%d", s * (N - n)}')
echo "생성 $n / $N · $(awk -v s=$sp 'BEGIN{printf "%.1f", s}') 초/개 · 남은 $((left / 3600))시간 $((left % 3600 / 60))분 · 생성 끝 $(TZ=Asia/Seoul date -d @$((now + left)) '+%m-%d %H:%M') KST"
tail -4 $L
