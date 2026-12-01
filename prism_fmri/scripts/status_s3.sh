#!/bin/bash
# S-1 진행 표 — 기다림(F-4 6번) · 학습(스텝 · 속도 · 끝 시각 KST) · 피험자별 평가 단계 · AP · APAC. 읽기만 함
# 사용: watch -n 1 bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/status_s1.sh
W=/home/oem/jhj/MinD-3D++; now=$(date +%s); RUN=aup_app_v384_noshapehead_semblock_nopatch_bank; F=$W/prism_s3; FE2=$W/fair_eval_ref
kst() { date -d "@$(( $1 + 32400 ))" +%H:%M; }
echo "=== S-3 구조도 그대로(SV Encoder · Bank) 7명 (Pro6000 GPU 1) · 지금 $(kst $now) KST"
L=$W/logs/s3.log; [ -f $L ] && grep -aE "^===|^CV\||S3CHK|GLB\||NaN|Error|Traceback|없음|실패|다른 사람" $L | tail -5 | cut -c1-200
pgrep -f "run_f4.sh sub" > /dev/null && echo "  (F-4 6번 평가 도는 중 — 끝나면 S-1 자동 시작)"
for d in $W/prism_s3chk/$RUN $W/prism_full/$RUN; do C=$d/train_log.csv; [ -f $C ] || continue
  N=300; [[ $d == *prism_full* ]] && N=20000
  st=$(tail -1 $C | cut -d, -f1); t0=$(stat -c %W $C 2>/dev/null); [ "${t0:-0}" -le 0 ] && t0=$(stat -c %Y $d)
  if [ -f $d/model_final.pt ]; then echo "  $(basename $(dirname $d))  $st/$N 끝남"
  elif [[ "$st" =~ ^[0-9]+$ ]] && [ $st -gt 0 ]; then e=$(( now - t0 )); r=$(( (N - st) * e / st ))
    printf "  %-12s %s/%s  %s스텝/분  남은 %d분 · 끝 %s KST\n" "$(basename $(dirname $d))" $st $N "$(awk "BEGIN{printf \"%.0f\", $st*60/$e}")" $(( r / 60 )) "$(kst $(( now + r )))"
  else echo "  $(basename $(dirname $d))  시작 중"; fi; done
for k in 1 6 2 3 5 7 8; do D=$W/prism_branch/subs/s3/sub-000${k}_keep; [ -d $D ] || [ -d $F/s$k ] || continue
  echo "  s0$k: 조향 없음 GLB $(ls $D/glb_text/*/*.glb 2>/dev/null | wc -l)/104 · 방향 보정 $(ls $W/prism_yaw/br_s3_s$k/glb/*/*.glb 2>/dev/null | wc -l)/104 · 8지표 $([ -f $FE2/out/yaw_br_s3_s$k/values.txt ] && echo 끝 || echo -) | 조향 GLB $(ls $F/s$k/glb/*/*.glb 2>/dev/null | wc -l)/104 · 8지표 $([ -f $FE2/out/yaw_s3st_s$k/values.txt ] && echo 끝 || echo -) · 진단 $(ls -d $F/s$k/diag/*/* 2>/dev/null | wc -l)/208 $([ -f $F/s3_s0$k.tar ] && echo '· 묶음 끝')"; done
[ -d $F/apac ] && echo "  AP · APAC: GLB AP $(ls $F/apac/sub-0009_as01_keep/glb/*/*.glb 2>/dev/null | wc -l)/104 · APAC $(ls $F/apac/sub-0011_as01_keep/glb/*/*.glb 2>/dev/null | wc -l)/220 · 지표 $([ -f $FE2/out/yaw_s3_AP/values.txt ] && echo AP끝) $([ -f $W/fair_eval_ref_apac/out/yaw_s3_APAC220/values.txt ] && echo APAC끝)"
echo "--- GPU 1: $(nvidia-smi -i 1 --query-gpu=memory.used,utilization.gpu --format=csv,noheader) · 프로세스(pid 메모리) $(nvidia-smi -i 1 --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ';') · 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음 ("$5")"}')"
