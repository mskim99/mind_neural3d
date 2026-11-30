#!/bin/bash
# V-18 · V-18b 진행 표 (갈래 동시 실행) — 끝난 수/전체 · 속도 · 끝 시각 KST. 읽기만 함
# 사용: watch -n 1 bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/status_v18.sh
W=/home/oem/jhj/MinD-3D++; H=$W/prism_v18; now=$(date +%s)
kst() { date -d "@$(( $1 + 32400 ))" +%H:%M; }
ts() { local t=$(cat $W/logs/v18_L*.log 2>/dev/null | grep -a "$1" | tail -1 | grep -oE '[0-9]{2}:[0-9]{2}:[0-9]{2}' | tail -1); [ -z "$t" ] && { echo 0; return; }
       local s=$(date -d "$t" +%s); [ $s -gt $now ] && s=$(( s - 86400 )); echo $s; }
row() { local n=$1 c=$2 N=$3 t=$4
  if [ $c -ge $N ]; then printf "%-22s %-9s %s\n" "$n" $c/$N "끝남"
  elif [ $c -gt 0 ] && [ $t -gt 0 ]; then local e=$(( now - t )); local r=$(( (N - c) * e / c ))
    printf "%-22s %-9s %-10s 남은 %3d분 · 끝 %s KST\n" "$n" $c/$N "$(awk "BEGIN{printf \"%.1f개/분\", $c*60/$e}")" $(( r / 60 )) "$(kst $(( now + r )))"
  else printf "%-22s %-9s %s\n" "$n" $c/$N "대기"; fi; }
echo "=== V-18 · V-18b (Pro6000 GPU 1, 갈래 동시) · 지금 $(kst $now) KST"
for L in $W/logs/v18_L*.log; do [ -f $L ] || continue
  echo "--- $(basename $L .log): $(grep -a "V-18 시작" $L | tail -1 | cut -c1-80)"
  grep -aE "V18_STEER|V18B_STEER|V18B_SCALE|^STEER|V18_LANE_DONE|V18B_CHECK_DONE|^\[gen [0-9]+/[0-9]+\] .* [0-9.]+s$|Error|Traceback|없음|다른 사람" $L | tail -3 | cut -c1-170
done
B=$H/v18b/s01
if [ -d $B ]; then
  echo "--- V-18b 확인: 노름 재기 $(ls $B/probe/*/*/*.glb 2>/dev/null | wc -l)/6 · 부호 확인 $(ls $B/glb/*/*/*.glb 2>/dev/null | grep -v _pairs | wc -l)/32 · 진단 $(ls -d $B/diag/*/* 2>/dev/null | wc -l)/32 $( [ -f $B/scales.json ] && echo "· 배율 $(tr -d '\n ' < $B/scales.json)")"
fi
for d in $(ls -d $H/s0*/*/ 2>/dev/null | grep -vE "/(diag|react|yawg)/$"); do s=$(basename $(dirname $d)); n=$(basename $d)
  row "  ${n}_$s" $(ls $d/glb/*/*/*.glb 2>/dev/null | wc -l) 104 $(ts "${n}_$s 생성 시작"); done
echo "(혼자일 때 한 갈래 세트 약 4.7개/분 = 104개 22분 — 동시 실행에서 2.3개/분 밑이면 갈래를 2개로 줄임)"
echo "--- GPU 1: $(nvidia-smi -i 1 --query-gpu=memory.used,utilization.gpu --format=csv,noheader) · GPU 1 프로세스(pid 메모리) $(nvidia-smi -i 1 --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ';') · 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음 ("$5")"}')"
