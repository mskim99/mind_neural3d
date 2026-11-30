#!/bin/bash
# F-4 진행 표 — 학습(스텝 · 속도 · 끝 시각 KST) · 평가 단계(F-3 다시 재기 · F-4). 읽기만 함
# 사용: watch -n 1 bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/status_f4.sh
W=/home/oem/jhj/MinD-3D++; now=$(date +%s); RUN=ausvp_app_v384_noshapehead_meanpool
kst() { date -d "@$(( $1 + 32400 ))" +%H:%M; }
echo "=== F-4 Shape Head · Attention Pooling 빼기 (Pro6000 GPU 1) · 지금 $(kst $now) KST"
for L in $W/logs/f4_train.log $W/logs/f4_f3eval.log; do [ -f $L ] || continue
  echo "--- $(basename $L .log)"; grep -aE "^===|^CV\||F4CHK|NaN|Error|Traceback|없음|실패|다른 사람" $L | tail -4 | cut -c1-200; done
for d in $W/prism_f4chk/$RUN $W/prism_full/$RUN; do C=$d/train_log.csv; [ -f $C ] || continue
  N=300; [[ $d == *prism_full* ]] && N=20000
  st=$(tail -1 $C | cut -d, -f1); t0=$(stat -c %W $C 2>/dev/null); [ "${t0:-0}" -le 0 ] && t0=$(stat -c %Y $d)
  if [ -f $d/model_final.pt ]; then echo "  $(basename $(dirname $d))  $st/$N 끝남"
  elif [[ "$st" =~ ^[0-9]+$ ]] && [ $st -gt 0 ]; then e=$(( now - t0 )); r=$(( (N - st) * e / st ))
    printf "  %-12s %s/%s  %s스텝/분  남은 %d분 · 끝 %s KST\n" "$(basename $(dirname $d))" $st $N "$(awk "BEGIN{printf \"%.0f\", $st*60/$e}")" $(( r / 60 )) "$(kst $(( now + r )))"
  else echo "  $(basename $(dirname $d))  시작 중"; fi; done
for k in 1 6; do for NM in f3pro f4; do T=$NM; [ $k = 1 ] || T=${NM}_s$k; D=$W/prism_branch/subs/$NM/sub-000${k}_keep; [ -d $D ] || [ -d $W/prism_f4/$T ] || continue
  echo "  평가 $T: 조향 없음 GLB $(ls $D/glb_text/*/*.glb 2>/dev/null | wc -l)/104 · 방향 보정 GLB $(ls $W/prism_yaw/br_${NM}_s$k/glb/*/*.glb 2>/dev/null | wc -l)/104 · 8지표 $([ -f $W/fair_eval_ref/out/yaw_br_${NM}_s$k/values.txt ] && echo 끝 || echo -) | 조향 GLB $(ls $W/prism_f4/$T/glb/*/*.glb 2>/dev/null | wc -l)/104 · 8지표 $([ -f $W/fair_eval_ref/out/yaw_${NM}st_s$k/values.txt ] && echo 끝 || echo -) · 진단 $(ls -d $W/prism_f4/$T/diag/*/* 2>/dev/null | wc -l)/208"; done; done
for L in $W/logs/f4_sub6_*.log; do [ -f $L ] && echo "--- $(basename $L .log): $(grep -aE '^===|^CV\||Error|Traceback|실패' $L | tail -1 | cut -c1-160)"; done
echo "--- GPU 1: $(nvidia-smi -i 1 --query-gpu=memory.used,utilization.gpu --format=csv,noheader) · 프로세스(pid 메모리) $(nvidia-smi -i 1 --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ';') · 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음 ("$5")"}')"
