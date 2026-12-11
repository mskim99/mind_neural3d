#!/bin/bash
# G-29 (12-12 총괄 인계, 사용자 확인 04:17 — 12:00까지 자동 진행) GPU 하나의 대기열. 사용자 부재 → kill이 필요 없게 모든 대기는 시간 제한
#  대기열 파일 $G/g29/queue_g<GPU>.txt 를 한 줄씩 (돌리는 중에도 줄을 더할 수 있음 — 매번 다시 읽음)
#    YAW|<평가 세트>                          : 로컬이 12방위 렌더를 올리고 $G/yq/yaw_<세트>/READY 를 만들면 yawsel(이 GPU) · 방향 적용 (최대 45분 기다림)
#    TRAIN|<학습 폴더>|<환경 값 공백 구분>|<평가 태그들> : run_g28_4090.sh 학습 → 태그마다 1단계 104 + 끝까지 16 → 태그마다 YAW
#      태그 best는 best.json의 step이 저장된 step이면 그 숫자로 바꿔 한 번만
#  처음에 WAIT_LOG 의 WAIT_PAT 줄이 나올 때까지 기다림(G-28 평가 끝). 새 학습은 서버 시각 CUTOFF 전까지만 시작, END 가 지나면 끝
# 사용: GPU=3 WAIT_LOG=$G/logs/ev_g3.log WAIT_PAT=G28_EVAL_full_DONE nohup bash g29_queue.sh > $G/logs/g29_q3.log 2>&1 < /dev/null &
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh > /dev/null || exit 1
G=$W/prism_g28; Q=$G/g29/queue_g$GPU.txt; mkdir -p $G/g29; touch $Q
CUT=$(date -d "${CUTOFF:-2026-12-12 10:00}" +%s); END=$(date -d "${END:-2026-12-12 11:15}" +%s)   # 서버 시계 = 실제 KST − 약 45분 (10:00 = 실제 10:45, 11:15 = 실제 12:00)
ST="bash $PR/scripts/stage_gpu_4090.sh"; now() { date +%s; }; ts() { date '+%m-%d %H:%M:%S'; }
echo "=== G-29 대기열 GPU $GPU 시작 $(ts) | 새 학습 시작 마감 $(date -d @$CUT '+%H:%M') · 끝 $(date -d @$END '+%H:%M') (서버 시각)"
if [ -n "${WAIT_LOG:-}" ]; then until grep -q "$WAIT_PAT" $WAIT_LOG 2>/dev/null || [ $(now) -gt $END ]; do sleep 30; done; echo "앞 작업 끝 확인 $(ts)"; fi
yaw() {  # $1 = 평가 세트
  local s=$1 Y=$G/yq/yaw_$1 t0=$(now)
  until [ -f $Y/READY ] || [ $(( $(now) - t0 )) -gt 2700 ] || [ $(now) -gt $END ]; do sleep 20; done
  [ -f $Y/READY ] || { echo "YAW건너뜀|$s|렌더 안 올라옴 $(ts)"; touch $G/g29/yaw_$s.skip; return; }
  mkdir -p $G/yq/in/$s; ln -sfn $G/feat/sub-0001/test/tokens $G/yq/in/$s/tokens; ln -sfn $G/ev/$s/full/s3_b06 $G/yq/in/$s/gen
  PIN_GPU=$GPU $ST yaw $G/yq $s 2>&1 | grep -aE "yawsel|YAWAPPLY|DONE|Error" ; touch $G/g29/yaw_$s.done; echo "YAW|$s|$(ts)"
}
i=0
while [ $(now) -lt $END ]; do
  L=$(sed -n "$((i+1))p" $Q)
  if [ -z "$L" ]; then [ $(now) -gt $CUT ] && break; sleep 60; continue; fi
  i=$((i+1)); IFS='|' read -r KIND N ENVS TAGS <<< "$L"
  if [ "$KIND" = YAW ]; then yaw $N; continue; fi
  [ $(now) -gt $CUT ] && { echo "새 학습 마감 지남 — $N 안 띄움 $(ts)"; continue; }
  echo "TRAIN시작|$N|$ENVS|$(ts)"
  env $ENVS MODE=train SET=$N GPU=$GPU BS=4 ACC=2 bash $PR/scripts/run_g28_4090.sh 2>&1 | tail -5
  [ -f $G/ft_$N/best.json ] || { echo "TRAIN실패|$N|$(ts)"; continue; }
  B=$($W/venv/bin/python -c "import json;print(json.load(open('$G/ft_$N/best.json'))['step'])")
  ES=""; for t in $TAGS; do [ $t = best ] && [ -f $G/ft_$N/ft_$B.pt ] && t=$B; case " $ES " in *" ${N}_$t "*) ;; *) ES="$ES ${N}_$t";; esac; done
  echo "TRAIN끝|$N|검증 최저 step $B|평가 세트$ES|$(ts)"
  MODE=ss GPU=$GPU SETS="$ES" bash $PR/scripts/eval_g29_4090.sh 2>&1 | grep -aE "^SS\||없음|다른 사람|Error"
  MODE=full GPU=$GPU SETS="$ES" bash $PR/scripts/eval_g29_4090.sh 2>&1 | grep -aE "^FULL\||없음|다른 사람|Error"
  for s in $ES; do touch $G/g29/full_$s.done; done; echo "EVAL끝|$N|$ES|$(ts)"
  for s in $ES; do yaw $s; done
done
echo "=== G29_QUEUE_DONE GPU $GPU $(ts)"
