#!/bin/bash
# V-18 진행 표 (파일럿 · 본 생성) — 끝난 수/전체 · 속도 · 끝 시각 KST. 읽기만 함
# 사용: watch -n 1 bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/status_v18.sh
W=/home/oem/jhj/MinD-3D++; H=$W/prism_v18; now=$(date +%s)
kst() { date -d "@$(( $1 + 32400 ))" +%H:%M; }
ts() { local t=$(grep -a "$2" $1 2>/dev/null | tail -1 | grep -oE '[0-9]{2}:[0-9]{2}:[0-9]{2}' | tail -1); [ -z "$t" ] && { echo 0; return; }
       local s=$(date -d "$t" +%s); [ $s -gt $now ] && s=$(( s - 86400 )); echo $s; }
row() { local n=$1 c=$2 N=$3 t=$4
  if [ $c -ge $N ]; then printf "%-22s %-9s %s\n" "$n" $c/$N "끝남"
  elif [ $c -gt 0 ] && [ $t -gt 0 ]; then local e=$(( now - t )); local r=$(( (N - c) * e / c ))
    printf "%-22s %-9s %-10s 남은 %3d분 · 끝 %s KST\n" "$n" $c/$N "$(awk "BEGIN{printf \"%.1f개/분\", $c*60/$e}")" $(( r / 60 )) "$(kst $(( now + r )))"
  else printf "%-22s %-9s %s\n" "$n" $c/$N "대기"; fi; }
echo "=== V-18 조향 상한 · 여러 갈래 (Pro6000 GPU 1) · 지금 $(kst $now) KST"
L=$W/logs/v18_pilot.log
if [ -f $L ]; then
  echo "--- 파일럿: $(grep -a "파일럿 시작" $L | cut -c1-90)"; grep -aE "^STAGE|V18_PILOT_DONE|Error|Traceback|없음|다른 사람" $L | tail -3 | cut -c1-160
  row "  파일럿 생성" $(ls $H/pilot/glb/*/*/*.glb 2>/dev/null | wc -l) 144 $(ts $L "파일럿 생성 시작")
  echo "  진단 렌더 $(ls -d $H/pilot/diag/*/* 2>/dev/null | wc -l)/144"
fi
L=$W/logs/v18.log
if [ -f $L ]; then
  echo "--- 본 생성: $(grep -a "V-18 시작" $L | cut -c1-110)"; grep -aE "^STAGE|^STEER|^CV|DIAG_READY|V18_DONE|Error|Traceback|없음|다른 사람" $L | tail -5 | cut -c1-180
  for d in $(ls -d $H/s0*/*/ 2>/dev/null | grep -vE "/(diag|react|yawg)/$"); do s=$(basename $(dirname $d)); n=$(basename $d)
    row "  ${n}_$s" $(ls $d/glb/*/*/*.glb 2>/dev/null | wc -l) 104 $(ts $L "${n}_$s 생성 시작"); done
fi
echo "(조향 세트 104개: 한 갈래 약 25분, 갈래가 늘면 외형 단계 계산이 늘어 더 걸림 — 추정)"
echo "--- GPU 1: $(nvidia-smi -i 1 --query-gpu=memory.used,utilization.gpu --format=csv,noheader) · 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음 ("$5")"}')"
