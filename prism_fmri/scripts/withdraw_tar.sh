#!/bin/bash
# Pro6000 철수 (12-03 20:48 사용자): B3(작은 파일 10만여 개)를 rsync 대신 tar 하나로 이어서 보냄 — 5090에는 파일 하나만 순서대로 씀(작은 파일 쓰기 · 파일 목록 훑기 없음)
#  5090 받는 곳: /home/oem/jhj/withdraw_in/<묶음>.tar (풀지 않음 — 필요할 때 5090 세션이 풂). 보낸 쪽 sha256을 같이 남겨 대조
#  CPU 몫 · 우선순위: Pro6000 규칙(논리 18-35,54-71 · nice 10 · ionice -c2 -n7). PNG가 대부분이라 압축 안 함(줄지 않고 CPU만 씀)
#  bash withdraw_tar.sh send B3     백그라운드로 띄움 (연결은 withdraw_send.sh open으로 먼저 열어 둠)
#  bash withdraw_tar.sh status B3   진행 (watch -n 1 로) — 5090에는 stat 하나만
source /home/oem/jhj/MinD-3D++/jhj_guard.sh || exit 1
W=/home/oem/jhj/MinD-3D++; O=$W/withdraw; R=oem@14.38.98.218; SOCK=$O/cm.sock; RD=/home/oem/jhj/withdraw_in
SSH="ssh -p 11027 -o UserKnownHostsFile=$O/known_hosts -o StrictHostKeyChecking=accept-new -o ControlPath=$SOCK -o ServerAliveInterval=60"
B3="prism_yaw fair_eval_ref fair_eval_ref_apac fair_eval_v2_apac"
B4="data weights"
b=${2:-B3}; eval L=\$$b; [ -n "$L" ] || { echo "묶음 이름 B3 | B4"; exit 1; }
case $1 in
send)
  $SSH -O check $R 2> /dev/null || { echo "연결 없음 — 먼저 withdraw_send.sh open"; exit 1; }
  cd $W; T=$(du -scb $L 2>/dev/null | tail -1 | cut -f1); echo $T > $O/$b.tar.total; date +%s > $O/$b.tar.start
  nohup bash -c "set -o pipefail; echo \"=== $b tar 시작 \$(date +%H:%M:%S) | \$(awk -v t=$T 'BEGIN{printf \"%.2f GB\", t/1e9}')\"
    taskset -c 18-35,54-71 nice -n 10 ionice -c2 -n7 tar cf - --exclude='*.tar' --exclude='*.lock' --exclude='__pycache__' $L \
      | tee >(sha256sum | cut -d' ' -f1 > $O/$b.tar.sha256) \
      | $SSH $R 'mkdir -p $RD && cat > $RD/$b.tar.part && mv $RD/$b.tar.part $RD/$b.tar && echo RECV_OK \$(stat -c %s $RD/$b.tar)'
    echo \"=== $b tar 끝 rc=\$? \$(date +%H:%M:%S) | 보낸 쪽 sha256 \$(cat $O/$b.tar.sha256 2>/dev/null)\"" > $O/$b.tar.log 2>&1 < /dev/null & disown
  echo "띄움 — 로그 $O/$b.tar.log";;
status)
  T=$(cat $O/$b.tar.total 2>/dev/null); grep -a "===\|RECV_OK" $O/$b.tar.log 2>/dev/null | tail -3
  S=$($SSH $R "stat -c %s $RD/$b.tar.part $RD/$b.tar 2>/dev/null | head -1" 2>/dev/null)
  awk -v s=${S:-0} -v t=${T:-1} -v m=$(cat $O/$b.tar.start 2>/dev/null || date +%s) -v n=$(date +%s) 'BEGIN{r=s/((n-m>0)?(n-m):1); printf "5090에 쓴 양 %.2f / %.2f GB (%.0f%%) | 평균 %.1f MB/s | 남은 시간 %.0f분\n", s/1e9, t/1e9, 100*s/t, r/1e6, (r>0)?(t-s)/r/60:-1}'
  date +%H:%M:%S;;
*) echo "send | status  [B3 | B4]"; exit 1;;
esac
