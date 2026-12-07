#!/bin/bash
# G-7 진행: 단계 · 학습 step 끝난 수 / 4,000 · s/step · 남은 시간 · 끝 예상(KST) · 16개 확인 끝난 방식 수 / 2
W=/home/oem/jhj/MinD-3D++; L=$W/logs/g7a.log
grep -aE "시작|INFER|SMOKE|TRAIN\||COND|DONE|멈춤|Error|Traceback" $L 2>/dev/null | tail -5 | cut -c1-220
m=$(grep -a "TRAIN|.*|start|" $L | tail -1 | cut -d'|' -f2)
if [ -n "$m" ] && ! grep -aq "TRAIN|$m|end" $L; then t=$(grep -aE '^\[train ' $W/logs/g7_train_$m.log 2>/dev/null | tail -1)
  s=$(echo "$t" | grep -oE 'step [0-9]+' | cut -d' ' -f2); sp=$(echo "$t" | grep -oE '[0-9.]+s/step' | tr -d 's/step')
  [ -n "$s" ] && { left=$(awk -v s=$s -v p=$sp 'BEGIN{printf "%d", (4000-s)*p}'); echo "학습 $m ($( [ $m = lora ] && echo 1 || echo 2)/2) step $s/4000 | ${sp}s/step | 남은 약 $((left/60))분 | 이 방식 끝 예상 $(date -d "+$left sec" +%H:%M) KST | $(echo "$t" | grep -oE 'loss [0-9.]+ val [0-9.na]+')"; }; fi
echo "16개 확인 끝 $(grep -ac '^COND|' $L 2>/dev/null)/2"
nvidia-smi -i 0 --query-gpu=utilization.gpu,memory.used --format=csv,noheader
