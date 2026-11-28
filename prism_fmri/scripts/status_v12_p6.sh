#!/bin/bash
# V-12 피험자 6번(run_v12_p6.sh) 진행 표 — 단계 · 생성(끝난 수/104 · 속도 · 끝 시각 KST) · 진단 렌더 · 8지표. 읽기만 함
# 사용: watch -n 1 bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/status_v12_p6.sh
W=/home/oem/jhj/MinD-3D++; L=$W/logs/v12_s06.log; H=$W/prism_v12; O=$H/s06; now=$(date +%s)
kst() { date -d "@$(( $1 + 32400 ))" +%H:%M; }
cnt() { ls $1/*/*.glb 2>/dev/null | wc -l; }
ts() { local t=$(grep -a "$1" $L 2>/dev/null | tail -1 | grep -oE '[0-9]{2}:[0-9]{2}:[0-9]{2}' | tail -1); [ -z "$t" ] && { echo 0; return; }
       local s=$(date -d "$t" +%s); [ $s -gt $now ] && s=$(( s - 86400 )); echo $s; }
row() { local c=$(cnt $2) t=$3
  if [ $c -ge 104 ]; then printf "%-26s %-8s %s\n" "$1" 104/104 "끝남"
  elif [ $c -gt 0 ] && [ $t -gt 0 ]; then local e=$(( now - t )); local r=$(( (104 - c) * e / c ))
    printf "%-26s %-8s %-10s 남은 %3d분 · 끝 %s KST\n" "$1" $c/104 "$(awk "BEGIN{printf \"%.1f개/분\", $c*60/$e}")" $(( r / 60 )) "$(kst $(( now + r )))"
  else printf "%-26s %-8s %s\n" "$1" $c/104 "대기"; fi; }
echo "=== V-12 피험자 6번 (Pro6000 GPU 1) · 지금 $(kst $now) KST · $(grep -a "V-12 s06 시작" $L 2>/dev/null)"
grep -aE "^STAGE|^STEER|^DIAG_READY|^CV|^=== V12|실패|없음|Error|Traceback|다른 사람" $L 2>/dev/null | tail -6 | cut -c1-220
echo "--- 읽기: $(grep -aE "^고른|^α " $L 2>/dev/null | cut -c1-160 | tr '\n' '|')"
row "③ 표준화 조향 (z_s06)" $O/z_s06/glb $(ts "z_s06 생성 시작")
row "② 표준화 전 조향 (lin_s06)" $O/lin_s06/glb $(ts "lin_s06 생성 시작")
echo "--- 진단 렌더: $(for s in z_s06 lin_s06; do printf "%s %s/104  " $s $(ls $O/diag/$s 2>/dev/null | wc -l); done)"
for n in z_s06 lin_s06; do v=$W/fair_eval_ref/out/yaw_v12_$n
  [ -f $v/values.txt ] && echo "8지표 $n 끝" || { [ -d $v ] && echo "8지표 $n 진행 중 (평가 렌더 $(find $v -name '*.png' 2>/dev/null | wc -l) / 624장)"; }; done
echo "(생성 한 세트 약 25분 · 진단 렌더 약 5분 · 8지표 한 세트 약 45분 — V-10 6번 실측, 추정)"
echo "--- GPU 1: $(nvidia-smi -i 1 --query-gpu=memory.used,utilization.gpu --format=csv,noheader) · 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음 ("$5")"}')"
