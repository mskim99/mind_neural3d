#!/bin/bash
# G-9 (4090) 진행: watch -n 1 bash status_g9.sh — 단계 · 학습 step / 전체 · 속도 · 끝 예상(실제 KST, 4090 서버 시계는 약 44분 늦음 → OFF 분)
W=$HOME/neuro3d_work/jhj/MinD-3D++; G=$W/prism_g9; L=$W/logs/g9a.log; OFF=${OFF:-44}
kst() { date -d "@$(( $(date +%s) + OFF*60 + ${1:-0} ))" '+%m-%d %H:%M'; }
echo "G-9 생성기 얼리고 토큰 모듈만 (4090) | 지금 실제 KST $(kst) (서버 $(date +%H:%M))"
echo "  학습 토큰: $(for k in 1 2 3 5 6 7 8; do printf "%s " $(ls $G/infer_train/sub-000${k}_keep/tokens 2>/dev/null | wc -l); done)/ 1300씩"
T=$G/ft/train_log.csv
if [ -f $T ]; then s=$(tail -1 $T | cut -d, -f1); sp=$(tail -1 $T | cut -d, -f4); v=$(awk -F, '$5!="nan" && $5!=""{v=$5}END{print v}' $T)
  [ -n "$sp" ] && echo "  학습 $s / 4000 step | ${sp} s/step | 검증 손실 $v | 끝 예상 실제 KST $(kst $(awk -v s=$s -v p=$sp 'BEGIN{printf "%d", (4000-s)*p}'))"
fi
for c in frz ft g9; do [ -d $G/a/$c ] && echo "  16개 $c: 점유 $(ls $G/a/$c/ss/occ 2>/dev/null | wc -l)/16 · GLB $(ls $G/a/$c/glb/*/*.glb 2>/dev/null | wc -l)/16"; done
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | awk -F', ' '$1==0||$1==3{printf "  GPU %s: %s · %s\n",$1,$2,$3}'
echo "--- 로그 끝"; grep -aE "기다림|GPU\||INFER|SMOKE|\[train|\[val|\[G-9\]|TOKAPPLY|COND|멈춤|Error|DONE" $L 2>/dev/null | tail -6 | cut -c1-170
