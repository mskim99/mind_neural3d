#!/bin/bash
# A43 렌더 동안만 CPU 몫 12 → 20 (사용자 2026-12-22 22:34). 렌더가 끝나거나 다른 사람 작업이 보이면 원래 몫으로 되돌리고 끝남
D=/home/oem/jhj/MinD-3D++/prism_a43; WIDE=2-11,14-23; BASE=6-11,18-23
ours() { pgrep -f "prism_a43/(code2/prism_fmri|start_main|pre/)" ; }
setc() { for p in $(ours); do [ "$p" = $$ ] || taskset -acp $1 $p > /dev/null 2>&1; done; }
other() {   # 우리 폴더 밖 프로세스가 CPU 1코어 넘게 쓰거나 GPU 0을 쓰면 그 PID
  top -bn2 -d 3 | awk '/^ *PID/{k++} k==2 && $1+0>0 && $9>100{print $1}' | while read p; do c=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null)$(readlink /proc/$p/cwd 2>/dev/null); [ -z "$c" ] || [[ $c == */home/oem/jhj* || $c == *.vscode-server* ]] || echo $p; done
  nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader | while read p; do c=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null)$(readlink /proc/$p/cwd 2>/dev/null); [ -z "$c" ] || [[ $c == */home/oem/jhj* || $c == *.vscode-server* ]] || echo $p; done; }
echo "CPU20 시작 $(date '+%m-%d %H:%M:%S')"; none=0
while :; do
  o=$(other | sort -u | head -3 | tr '\n' ' '); [ -n "$o" ] && o=$(other | sort -u | head -3 | tr '\n' ' '); if [ -n "$o" ]; then setc $BASE; echo "되돌림: 다른 사람 작업 $o $(date '+%m-%d %H:%M:%S')"; ps -o pid,user,etime,args -p ${o// /,} 2>/dev/null | cut -c1-160; break; fi
  if pgrep -f "prism_fmri/a43_render.py" > /dev/null; then none=0; setc $WIDE; else none=$((none+1)); [ $none -ge 4 ] && { setc $BASE; echo "되돌림: 렌더 끝 $(date '+%m-%d %H:%M:%S')"; break; }; fi
  sleep 12
done
