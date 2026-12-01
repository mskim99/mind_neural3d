#!/bin/bash
# A-3 진행: watch -n 1 bash status_a3.sh — 단계별 생성 끝난 수/전체 · 속도 · 종료 시각(KST) · 진단 렌더 · 로그 끝
W=/home/oem/jhj/MinD-3D++; G=$W/prism_a3
eta() {   # 이름 끝난수 전체 시작시각(epoch)
  local k=$2 n=$3 t=$4 e; e=$(( $(date +%s) - t ))
  if [ $k -gt 0 ] && [ $k -lt $n ]; then echo "$1 GLB $k/$n · $(python3 -c "print(round($k/max($e,1)*60,2))")개/분 · 끝 $(date -d @$(( $(date +%s) + (n - k) * e / k )) +%H:%M) KST"
  else echo "$1 GLB $k/$n"; fi; }
t0=$(cat $G/t0 2>/dev/null || date +%s)
k=0; for t in $G/gen/base $G/gen/p*_a*; do [ -d $t ] && k=$(( k + $(ls $t/*/*.glb 2>/dev/null | wc -l) )); done
NS=492; [ -f $G/json/sel2.json ] && NS=$(( 492 + $(python3 -c "import json;print(len(json.load(open('$G/json/sel2.json'))))") * 12 ))   # ㉠ 뒤 추가 쌍 (run_a3b.sh)
eta "㉮ · ㉯ 선별(12물체 × 조건)" $k $NS $t0
for t in gt_p1 base104 gt_p22 gt_avg6 gt_avg13 fmri_avg6 fmri_p22; do d=$G/gen/$t; [ -d $d ] || continue; k=$(ls $d/*/*.glb 2>/dev/null | wc -l)
  s=$(stat -c %Y $(ls -dtr $d/*/ 2>/dev/null | head -1) 2>/dev/null || date +%s); eta "㉰ $t" $k 104 $s; done
x=$(ls $G/gen/x*_a*/*/*.glb 2>/dev/null | wc -l); [ $x -gt 0 ] && echo "6. 엇갈린 조합 GLB $x/384 ($(ls -d $G/gen/x*_a* | wc -l)/32 세트)"
echo "진단 렌더 세트 $(ls -d $G/diag/*/ 2>/dev/null | wc -l) · 반응 특징 $(ls $G/react/*.npz 2>/dev/null | wc -l) | 본 스크립트 평균 쌍 $(cat $G/avg_pairs.txt 2>/dev/null) · 마감 08:00"
nvidia-smi -i 0 --query-gpu=utilization.gpu,memory.used --format=csv,noheader | sed 's/^/GPU 0 /'
grep -aE "^===|GLB\||Error|Traceback" $W/logs/a3.log $W/logs/a3c.log $W/logs/a3d.log 2>/dev/null | tail -6 | cut -c1-150
