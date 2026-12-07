#!/bin/bash
# G-7 진행: 단계 · 학습 step 끝난 수 / 4,000 · s/step · 남은 시간 · 끝 예상(KST) · 16개 확인 끝난 방식 수 / 2
#  (12-07 첫 실행은 g7a.log가 비어 있음 — 띄울 때 표준 출력을 /dev/null로 보냄. 그래서 단계별 로그 · 산출물에서 직접 읽음)
W=/home/oem/jhj/MinD-3D++; G=$W/prism_g7
echo "학습 토큰: $(for k in 1 2 3 5 6 7 8; do printf "s%s %s · " $k $(ls $G/infer_train/sub-000${k}_keep/tokens 2>/dev/null | wc -l); done)(1300씩)"
for m in lora mix; do [ -f $W/logs/g7_smoke_$m.log ] && echo "짧은 확인 $m: $(grep -aq TRAIN_DONE $W/logs/g7_smoke_$m.log && echo 끝 || echo 도는 중) $(grep -aE 'Error|Traceback|OutOfMemory' $W/logs/g7_smoke_$m.log | tail -1)"; done
for m in lora mix; do f=$W/logs/g7_train_$m.log; [ -f $f ] || continue
  t=$(grep -aE '^\[train ' $f | tail -1); s=$(echo "$t" | grep -oE 'step [0-9]+' | cut -d' ' -f2); sp=$(echo "$t" | grep -oE '[0-9.]+s/step' | tr -d 's/step')
  if grep -aq TRAIN_DONE $f; then echo "학습 $m 끝 | $(echo "$t" | grep -oE 'loss [0-9.]+ val [0-9.na]+')"
  elif [ -n "$s" ]; then left=$(awk -v s=$s -v p=$sp 'BEGIN{printf "%d", (4000-s)*p}'); [ $m = lora ] && left2=$(( left + 4000 * ${sp%.*} + 2400 )) || left2=$(( left + 2400 ))
    echo "학습 $m step $s/4000 | ${sp}s/step | 이 방식 남은 약 $((left/60))분 (끝 $(date -d "+$left sec" +%H:%M) KST) | 16개 확인까지 전체 끝 예상 $(date -d "+$left2 sec" +%H:%M) KST (추정) | $(echo "$t" | grep -oE 'loss [0-9.]+ val [0-9.na]+')"
  else echo "학습 $m 준비 중"; fi; grep -aE "Error|Traceback" $f | tail -1; done
echo "16개 확인 끝 $(for m in lora mix; do [ $(ls $G/a/$m/render 2>/dev/null | wc -l) -ge 16 ] && echo x; done | wc -l)/2 | 묶음 $([ -f $G/g7a.tar ] && echo 있음 '(G7A 끝)' || echo 아직)"
pgrep -f "run_g7.sh a" > /dev/null && echo "run_g7.sh 도는 중" || echo "run_g7.sh 안 돎"
nvidia-smi -i 0 --query-gpu=utilization.gpu,memory.used --format=csv,noheader
