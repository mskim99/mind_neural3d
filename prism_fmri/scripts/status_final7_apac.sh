#!/bin/bash
# FINAL-7 AP · APAC (4090) 진행: watch -n 1 bash status_final7_apac.sh
#  세트별 끝난 수 / 전체 · 속도(최근 10분) · 끝 예상. 4090 서버 시계는 실제보다 약 44분 늦음(12-05 확인) → 실제 KST로 고쳐 보여 줌 (OFF 분, 바꾸려면 OFF=…)
W=$HOME/neuro3d_work/jhj/MinD-3D++; G=$W/prism_final7_apac; L=$W/logs/final7_apac.log; OFF=${OFF:-44}
n() { find $G/gen/$1 -name '*.glb' 2>/dev/null | wc -l; }
kst() { date -d "@$(( $(date +%s) + OFF*60 + ${1:-0} ))" '+%m-%d %H:%M'; }
echo "FINAL-7 AP · APAC (4090) | 지금 실제 KST $(kst) (서버 $(date +%H:%M))"
for X in AP APAC; do f=$G/logs/infer_$X.log; a=$(grep -oaE "범주 정확도 [0-9.]+" $f 2>/dev/null | tail -1); echo "  추론 $X: ${a:-아직}"; done
T=0; D=0
for t in APAC_base AP_base APAC_p1 AP_p1; do N=104; [ ${t%_*} = APAC ] && N=220; c=$(n $t); T=$((T+N)); D=$((D+c)); printf "  %-10s %3d / %3d\n" $t $c $N; done
r=$(find $G/gen -name '*.glb' -mmin -10 2>/dev/null | wc -l)
if [ $r -gt 0 ]; then left=$((T-D)); echo "  전체 $D / $T | 최근 10분 $r개 ($(awk -v r=$r 'BEGIN{printf "%.1f", 600/r}') s/개) | 끝 예상 실제 KST $(kst $((left*600/r)))"
else echo "  전체 $D / $T | 최근 10분 생성 없음"; fi
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | awk -F', ' '$1==2||$1==3{printf "  GPU %s: %s · %s\n",$1,$2,$3}'
[ -f $G/logs/gpumem.log ] && echo "  우리 최대 GPU 메모리 $(awk '{if($4>m)m=$4}END{print m+0}' $G/logs/gpumem.log) MiB"
echo "--- 로그 끝"; grep -aE "GPU .* 기다림|INFER|GEN\||GLB\||SET\||REF\||멈춤|Error|DONE" $L 2>/dev/null | tail -6 | cut -c1-160
