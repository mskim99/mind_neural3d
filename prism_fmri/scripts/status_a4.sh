#!/bin/bash
# A-4 진행: watch -n 1 bash status_a4.sh — 생성 세트별 끝난 수/104 · 속도 · 끝 시각(KST), 뒤처리 · 8지표 줄, GPU 0, 로그 끝
W=/home/oem/jhj/MinD-3D++; G=$W/prism_a4
for t in s1_base s1_avg6 s6_base s6_avg6 s1_p1 s1_p22 s6_p1 s6_p22 s1_x22m8 s6_x22m8 s1_avg13 s6_avg13; do d=$G/gen/$t; [ -d $d ] || { echo "생성 $t 대기"; continue; }; k=$(ls $d/*/*.glb 2>/dev/null | wc -l)
  if [ $k -lt 104 ] && [ $k -gt 0 ]; then s=$(stat -c %Y $(ls -dtr $d/*/ | head -1)); e=$(( $(date +%s) - s )); echo "생성 $t $k/104 · $(python3 -c "print(round($k/max($e,1)*60,2))")개/분 · 끝 $(date -d @$(( $(date +%s) + (104 - k) * e / k )) +%H:%M) KST"
  else echo "생성 $t $k/104 $([ -f $G/yawg/$t.done ] && echo '· 뒤처리 끝')"; fi; done
echo "8지표: $(cat $W/logs/a4_eval.log $W/logs/a4b_eval.log 2>/dev/null | grep -c "^CV|") 끝 · 지금 $(cat $W/logs/a4_eval.log $W/logs/a4b_eval.log 2>/dev/null | grep -a "^EVAL|" 2>/dev/null | tail -1 | cut -d'|' -f2,4)"
nvidia-smi -i 0 --query-gpu=utilization.gpu,memory.used --format=csv,noheader | sed 's/^/GPU 0 /'
grep -aE "^===|GLB\||POST_DONE|Error|Traceback" $W/logs/a4.log $W/logs/a4b.log 2>/dev/null | tail -5 | cut -c1-150
