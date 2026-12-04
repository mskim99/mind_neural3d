#!/bin/bash
# A-10 진행: watch -n 1 bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/status_a10.sh
L=/home/oem/jhj/MinD-3D++/logs/a10.log; T=35   # 7명 × 세트 5
[ -f $L ] || { echo "로그 없음"; exit; }
grep -aE "^CKPT|^ENV|=== A-10" $L | cut -c1-110
n=$(grep -ac "^A10_HEAD" $L); f=$(grep -ac "^A10_FEAT" $L)
s0=$(date -d "$(grep -a '=== A-10 시작' $L | grep -oE '[0-9]{2}:[0-9]{2}:[0-9]{2}')" +%s 2>/dev/null); now=$(date +%s)
el=$(( now - ${s0:-$now} ))
if [ $n -gt 0 ]; then per=$(( el / n )); left=$(( (T - n) * per )); eta=$(date -d "+${left} sec" +%H:%M); else per=-; left=-; eta=?; fi
echo "머리 $n/$T · 입력 추출 $f/7명 · 지난 $((el/60))분 · 머리당 ${per}초 · 남은 약 $(( ${left/-/0} / 60 ))분 · 끝 ~$eta (KST)"
grep -aE "^A10_(FEAT|HEAD)" $L | tail -3 | cut -c1-120
grep -aE "Error|Traceback|멈춤|A10_ALL_DONE" $L | tail -3
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader -i 0
