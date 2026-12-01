#!/bin/bash
# 12-01 한 화면 진행 표: S-2 · S-3 · G-2 (각 status_*.sh에서 단계 · 진행 · 남은 시간 · 끝 시각 줄만), 마지막에 GPU 1 한 줄. 읽기만 함
# 사용: watch -n 1 bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/status_1201.sh
SD=$(cd "$(dirname "$0")" && pwd); now=$(date +%s); echo "=== Pro6000 진행 · 지금 $(date -d "@$(( now + 32400 ))" +%H:%M) KST"
for j in s2 s3 g2; do L=/home/oem/jhj/MinD-3D++/logs/$j.log; [ -f $L ] || continue
  case $j in s2) n="S-2 패치 토큰 없음";; s3) n="S-3 구조도 그대로";; g2) n="G-2 형상 단계 미세조정";; esac
  last=$(grep -aE "^=== |^CV\||Error|Traceback|멈춤|실패" $L | tail -1 | cut -c1-110)
  echo "--- $n | 마지막: $last"
  bash $SD/status_$j.sh 2>/dev/null | grep -aE "스텝/분|남은|끝남|평가 |^  s0[0-9]|AP · APAC|기다리는|학습 물체 토큰|미세조정 [AB]|묶음" | grep -v "^---" | cut -c1-150
done
echo "--- GPU 1: $(nvidia-smi -i 1 --query-gpu=memory.used,utilization.gpu --format=csv,noheader) · 디스크 $(df -h /home/oem/jhj/MinD-3D++ | tail -1 | awk '{print $4" 남음"}')"
