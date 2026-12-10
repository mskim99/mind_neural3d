#!/bin/bash
# AB-3p 진행: watch -n 1 'bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/status_ab3p.sh'
T=/home/oem/jhj/MinD-3D++/prism_ab3p; L=/home/oem/jhj/MinD-3D++/logs/ab3p.log
echo "== AB-3p $(date '+%m-%d %H:%M:%S')"; grep -aE "CHECK|INFER\||GEN\||SET\||CV\||DONE|멈춤|Error|Traceback" $L | tail -14
for s in AP_keep AP_noP APAC_keep APAC_noP; do n=$(ls $T/raw_$s/*/*/*.glb 2>/dev/null | wc -l); N=104; [[ $s == APAC* ]] && N=220
  f=$(ls -t $T/raw_$s/*/*/*.glb 2>/dev/null | tail -1); l=$(ls -t $T/raw_$s/*/*/*.glb 2>/dev/null | head -1)
  if [ $n -gt 1 ] && [ $n -lt $N ]; then t0=$(stat -c %Y $f); t1=$(stat -c %Y $l); sp=$(( (t1-t0)/(n-1) )); echo "GEN $s $n/$N | ${sp}초/개 | 끝 $(date -d @$(( t1 + sp*(N-n) )) +%H:%M) KST"
  else echo "GEN $s $n/$N"; fi; done
nvidia-smi -i 0 --query-gpu=memory.used,utilization.gpu --format=csv,noheader
