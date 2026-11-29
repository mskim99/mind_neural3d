#!/bin/bash
# V-13(run_v13.sh) 진행 표 — 단계 · 기존 Ours · 조향 생성(끝난 수/104 · 속도 · 끝 시각 KST) · 진단 렌더. 읽기만 함
# 사용: watch -n 1 bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/status_v13.sh
W=/home/oem/jhj/MinD-3D++; L=$W/logs/v13.log; H=$W/prism_v13; now=$(date +%s)
kst() { date -d "@$(( $1 + 32400 ))" +%H:%M; }
cnt() { ls $1/*/*.glb 2>/dev/null | wc -l; }
ts() { local t=$(grep -a "$1" $L 2>/dev/null | tail -1 | grep -oE '[0-9]{2}:[0-9]{2}:[0-9]{2}' | tail -1); [ -z "$t" ] && { echo 0; return; }
       local s=$(date -d "$t" +%s); [ $s -gt $now ] && s=$(( s - 86400 )); echo $s; }
row() { local c=$(cnt $2) t=$3
  if [ $c -ge 104 ]; then printf "%-22s %-8s %s\n" "$1" 104/104 "끝남"
  elif [ $c -gt 0 ] && [ $t -gt 0 ]; then local e=$(( now - t )); local r=$(( (104 - c) * e / c ))
    printf "%-22s %-8s %-10s 남은 %3d분 · 끝 %s KST\n" "$1" $c/104 "$(awk "BEGIN{printf \"%.1f개/분\", $c*60/$e}")" $(( r / 60 )) "$(kst $(( now + r )))"
  else printf "%-22s %-8s %s\n" "$1" $c/104 "대기"; fi; }
echo "=== V-13 head 입력 V 384 대 ViT 토큰 (Pro6000 GPU 1) · 지금 $(kst $now) KST · $(grep -a "V-13 시작" $L 2>/dev/null)"
grep -aE "^STAGE|^STEER|^DIAG_READY|^=== V13|실패|없음|Error|Traceback|다른 사람" $L 2>/dev/null | tail -6 | cut -c1-200
echo "--- 읽기: $(grep -aE "고른 λ|^α " $L 2>/dev/null | cut -c1-110 | tr '\n' '|')"
for k in 1 2 3; do
  Y=$W/prism_yaw/br_fullausvp_s$k; G=$W/prism_branch/subs/fullausvp/sub-000${k}_keep/glb_text
  echo "기존 Ours s0$k: GLB $(cnt $G)/104 · yawsel $([ -f $Y/yawsel.json ] && echo 있음 || echo 없음) · 회전 GLB $(cnt $Y/glb)/104 · 8지표 $([ -f $W/fair_eval_ref/out/yaw_br_fullausvp_s$k/values.txt ] && echo 끝 || echo -)"
  for n in v384 vit; do row "  ${n}_s0$k" $H/s0$k/$n/glb $(ts "${n}_s0$k 생성 시작"); done
  echo "  진단 렌더: $(for n in base v384 vit; do printf "%s %s/104  " $n $(ls $H/s0$k/diag/${n}_s0$k 2>/dev/null | wc -l); done)"
done
echo "(조향 생성 한 세트 약 25분 · 진단 렌더 약 5분 · 기존 Ours 한 명 GLB 약 25분 + 8지표 약 45분 — V-10 6번 실측, 추정)"
echo "--- GPU 1: $(nvidia-smi -i 1 --query-gpu=memory.used,utilization.gpu --format=csv,noheader) · 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음 ("$5")"}')"
