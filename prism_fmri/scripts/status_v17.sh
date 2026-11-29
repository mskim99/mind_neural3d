#!/bin/bash
# V-17(run_v17.sh) 진행 표 — 조향 생성(끝난 수/104 · 속도 · 끝 시각 KST) · 진단 렌더 · 8지표. 읽기만 함
# 사용: watch -n 1 bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/status_v17.sh
W=/home/oem/jhj/MinD-3D++; L=$W/logs/v17.log; H=$W/prism_v17; now=$(date +%s)
kst() { date -d "@$(( $1 + 32400 ))" +%H:%M; }
cnt() { ls $1/*/*.glb 2>/dev/null | wc -l; }
ts() { local t=$(grep -a "$1" $L 2>/dev/null | tail -1 | grep -oE '[0-9]{2}:[0-9]{2}:[0-9]{2}' | tail -1); [ -z "$t" ] && { echo 0; return; }
       local s=$(date -d "$t" +%s); [ $s -gt $now ] && s=$(( s - 86400 )); echo $s; }
row() { local c=$(cnt $2) t=$3
  if [ $c -ge 104 ]; then printf "%-14s %-8s %s\n" "$1" 104/104 "끝남"
  elif [ $c -gt 0 ] && [ $t -gt 0 ]; then local e=$(( now - t )); local r=$(( (104 - c) * e / c ))
    printf "%-14s %-8s %-10s 남은 %3d분 · 끝 %s KST\n" "$1" $c/104 "$(awk "BEGIN{printf \"%.1f개/분\", $c*60/$e}")" $(( r / 60 )) "$(kst $(( now + r )))"
  else printf "%-14s %-8s %s\n" "$1" $c/104 "대기"; fi; }
echo "=== V-17 H3 읽기로 조향 (Pro6000 GPU 1) · 지금 $(kst $now) KST · $(grep -a "V-17 시작" $L 2>/dev/null | cut -c1-120)"
grep -aE "^STAGE|^STEER|^DIAG_READY|^CV|^=== V17|실패|없음|Error|Traceback|다른 사람" $L 2>/dev/null | tail -6 | cut -c1-200
grep -a "^V17_STEER" $L 2>/dev/null | sed 's/.*steer_h3_\(s0.\).json/\1/' | cut -c1-150
for k in 1 2 3; do
  row "  h3_s0$k" $H/s0$k/h3/glb $(ts "h3_s0$k 생성 시작")
  echo "    진단 $(ls $H/s0$k/diag/h3_s0$k 2>/dev/null | wc -l)/104 · 8지표 $([ -f $W/fair_eval_ref/out/yaw_v17_h3_s0$k/values.txt ] && echo 끝 || echo -) · (V-13 기존 Ours yawsel $([ -f $W/prism_yaw/br_fullausvp_s$k/yawsel.json ] && echo 있음 || echo 없음))"
done
echo "(조향 생성 한 세트 약 25분 · 진단 렌더 약 5분 · 8지표 한 세트 약 45분 — V-10 · V-13 실측, 추정)"
echo "--- GPU 1: $(nvidia-smi -i 1 --query-gpu=memory.used,utilization.gpu --format=csv,noheader) · 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음 ("$5")"}')"
