#!/bin/bash
# A43 렌더 임시 CPU 몫(2-11,14-23)을 원래(6-11,18-23)로 되돌리는 감시 (사용자 12-22 22:36). 넓히는 일은 하지 않음
#  되돌리는 때 = 렌더 프로세스가 1분 넘게 하나도 없음(끝 · 실패 모두) 또는 12-23 03:00. 되돌린 뒤 우리 프로세스의 실제 affinity를 읽어 확인
BASE=6-11,18-23; END=$(date -d "${1:-2026-12-23 03:00}" +%s); none=0
wide() { for d in /proc/[0-9]*; do p=${d#/proc/}; c=$(tr '\0' ' ' < $d/cmdline 2>/dev/null)$(readlink $d/cwd 2>/dev/null); [[ $c == */home/oem/jhj* ]] || continue
  l=$(awk '/Cpus_allowed_list/{print $2}' $d/status 2>/dev/null); [ "$l" = "2-11,14-23" ] && echo $p; done; }
render() { pgrep -f "prism_fmri/a43_render.py|b0/blender_render_b0.py" > /dev/null; }
echo "감시 시작 $(date '+%m-%d %H:%M:%S') | 안전장치 $(date -d @$END '+%m-%d %H:%M')"
while :; do
  if render; then none=0; else none=$((none+1)); fi
  [ $none -ge 5 ] && { why="렌더 끝"; break; }; [ $(date +%s) -ge $END ] && { why="안전장치 시각"; break; }; sleep 15
done
n=0; ok=0; while [ $ok -lt 20 ]; do   # 20번 이어서 넓은 것이 0개일 때까지
  w=$(wide); if [ -z "$w" ]; then ok=$((ok+1)); else ok=0; n=$((n+1)); for p in $w; do taskset -acp $BASE $p > /dev/null 2>&1; done; fi
  [ $n = 1 ] && [ $ok = 0 ] && echo "되돌림 $(date '+%m-%d %H:%M:%S') | $why"; sleep 1; done
echo "확인 $(date '+%m-%d %H:%M:%S') | $why | 20개를 쓰는 우리 프로세스 $(wide | wc -l)개"
for p in $(pgrep -f "prism_a43/"); do echo "  $p $(awk '/Cpus_allowed_list/{print $2}' /proc/$p/status 2>/dev/null) $(ps -o args= -p $p | cut -c1-90)"; done; echo RESTORE_DONE
