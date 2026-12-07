#!/bin/bash
# T-1 (4090) 진행: watch -n 1 bash status_t1.sh — 끝난 수 / 104 · 속도(최근 10분) · 끝 예상(실제 KST, 4090 서버 시계는 약 44분 늦음 → OFF 분)
W=$HOME/neuro3d_work/jhj/MinD-3D++; T=$W/prism_t1; L=$W/logs/t1.log; OFF=${OFF:-44}
kst() { date -d "@$(( $(date +%s) + OFF*60 + ${1:-0} ))" '+%m-%d %H:%M'; }
c=$(find $T/gen -name '*.glb' 2>/dev/null | wc -l); r=$(find $T/gen -name '*.glb' -mmin -10 2>/dev/null | wc -l)
echo "T-1 1번 최종 세트 (4090) | 지금 실제 KST $(kst) (서버 $(date +%H:%M))"
if [ $r -gt 0 ]; then echo "  s1_p1 $c / 104 | 최근 10분 $r개 ($(awk -v r=$r 'BEGIN{printf "%.1f", 600/r}') s/개) | 끝 예상 실제 KST $(kst $(( (104-c)*600/r )))"
else echo "  s1_p1 $c / 104 | 최근 10분 생성 없음"; fi
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | awk -F', ' '$1==2||$1==3{printf "  GPU %s: %s · %s\n",$1,$2,$3}'
[ -f $T/logs/gpumem.log ] && echo "  우리 최대 GPU 메모리 $(awk '{if($3>m)m=$3}END{print m+0}' $T/logs/gpumem.log) MiB"
echo "--- 로그 끝"; grep -aE "기다림|GEN\||GLB\||SET\||형상 flow|조향 세트|멈춤|Error|DONE" $L 2>/dev/null | tail -5 | cut -c1-160
