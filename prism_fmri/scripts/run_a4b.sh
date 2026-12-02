#!/bin/bash
# A-4b (12-02 사용자 11:49 "여러 쌍 평균부터"): run_a4.sh와 같은 바탕 · 같은 뒤처리, 조건 순서만 바꾸거나 이어 붙임 — 평균 조향 avg6(6쌍) · avg13(13쌍) 추가
#  CONDS (피험자:조건, 이미 104개 있으면 생성 건너뛰고 뒤처리만) · EVALS (8지표 순서) 를 환경변수로 받음
#  시작 조건: run_a4.sh 생성 줄이 끝났거나(GEN_LOOP_DONE) 돌고 있지 않고, prism_a4 생성 python이 없을 때 (끄지 않은 경우 = 8세트 뒤에 이어 붙음)
#  시간 마감 없음 (사용자 11:48 "당일 안에만"), 8세트 + avg 밖 생성 없음
# 사용: CONDS="1:base 1:avg6 …" EVALS="s1_avg6 …" nohup bash run_a4b.sh > $W/logs/a4b.log 2>&1 < /dev/null & disown
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
G=$W/prism_a4; PY=$W/venv/bin/python; TM=microsoft/TRELLIS-text-base; FT=$G/in/ft_A/ft_4000.pt
F=/home/oem/jhj/fair_eval; V=$F/fair_eval; export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
cnt() { ls $1/*/*.glb 2>/dev/null | wc -l; }
for s in 1 6; do for f in $G/in/s$s/steer.json $G/in/s$s/prompt_text.json $G/in/tokens/s$s; do [ -e $f ] || { echo "없음 $f — 멈춤"; exit 1; }; done; done
[ -f $FT ] || { echo "없음 $FT — 멈춤"; exit 1; }
mkdir -p $G/json $G/gen $G/yaw $G/yawg $G/diag $G/react $G/clip
CONDS=${CONDS:?}; EVALS=${EVALS:?}
n=0; until { grep -qa "GEN_LOOP_DONE" $W/logs/a4.log || ! pgrep -f "scripts/run_a4.sh" > /dev/null; } && ! pgrep -f "trellis_tools.py gen .*prism_a4" > /dev/null; do sleep 30; n=$((n+1)); [ $((n % 20)) -eq 0 ] && echo "기다림(run_a4.sh 생성) $(date +%H:%M)"; done
echo "=== A-4b 시작 $(date '+%m-%d %H:%M') | 코드 $(cd $PR && git log --oneline -1 | cut -c1-40) | ft_A $(md5sum < $FT | cut -c1-8) | 조건 $CONDS | 8지표 $EVALS"
post() {   # 피험자 조건 → 방향 보정 → 진단 렌더 → 특징
  local s=$1 c=$2 t=s$1_$2 Y=$G/yaw/s$1
  [ -f $G/yawg/$t.done ] && return
  if [ $c = base ]; then mkdir -p $Y
    if [ ! -f $Y/yawsel.json ]; then ls $G/gen/$t/*/*.glb > $Y/list.txt
      $FE_BLENDER -b -t 4 -P $V/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
        --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -5
      freewait 6000; mgpy $PR/trellis_tools.py yawsel --frames $Y/render --pred $G/in/tokens/s$s --out $Y --nview 12 | grep -E "YAWSEL_DONE|Error|없음"; fi
  else until [ -f $Y/yawsel.json ]; do sleep 30; done; fi
  [ $(cnt $G/yawg/$t) -ge 104 ] || $PY $PR/yaw_apply.py --glb $G/gen/$t --sel $Y/yawsel.json --out $G/yawg/$t | grep -o "YAWAPPLY_DONE [0-9]*개"
  mgpy $PR/v8_diag_render.py --glb $G/yawg/$t --out $G/diag/$t 2>&1 | grep -aE "DONE|Error"
  $PY $PR/v8_react_feat.py --diag $G/diag --sets $t --out $G/react --workers 6 2>&1 | grep -aE "DONE|Error" | tail -1
  echo "POST_DONE|$t|$(date +%H:%M:%S)"; touch $G/yawg/$t.done; }
evalq() {   # 8지표 줄 (생성과 나란히, 방향 보정된 세트가 생기는 대로)
  for t in $EVALS; do E=a4_$t
    until [ -f $G/yawg/$t.done ]; do { [ -f $G/gen_stopped_b ] && ! grep -q "GEN|$t|start" $W/logs/a4b.log $W/logs/a4.log; } && break; sleep 60; done
    [ -f $G/yawg/$t.done ] || { echo "EVAL_SKIP|$t|생성 안 됨"; continue; }
    echo "EVAL|$t|start|$(date +%H:%M:%S)"
    [ -f $V/out/$E/values.txt ] || bash $V/run_eval.sh $E $G/yawg/$t glb 0 > $F/logs/eval_$E.log 2>&1
    mgpy $PR/d1_clip.py --out $G/clip --dirs $t=$V/out/$E/render_R2 2>&1 | grep -aE "CLIP_DONE|Error" | tail -1
    echo "CV|$t | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/$E/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"; done
  echo "=== EVAL_DONE $(date +%H:%M:%S)"; }
evalq > $W/logs/a4b_eval.log 2>&1 &
for spec in $CONDS; do s=${spec%%:*}; c=${spec#*:}; t=s${s}_$c
  [ $(cnt $G/gen/$t) -ge 104 ] && { echo "있음 $t"; post $s $c & continue; }
  wait_gpu_free a4_$t; freewait 22000
  echo "GEN|$t|start|$(date +%H:%M:%S)"
  $PY $PR/a4_steer_json.py --steer $G/in/s$s/steer.json --base $G/in/s$s/prompt_text.json --cond $c --tag $t --out $G/json/$t.json
  mgpy $PR/trellis_tools.py gen --pred $G/in/tokens/s$s --slat_text $G/in/s$s/prompt_text.json --steer_runs $G/json/$t.json --text_model $TM --ss_ft $FT --out $G/gen 2>&1 | grep -aE "GEN_DONE|형상 flow|조향 세트|Error|Traceback"
  echo "GLB|$t|$(cnt $G/gen/$t)|$(date +%H:%M:%S)"
  post $s $c &
done
touch $G/gen_stopped_b; echo "=== GEN_LOOP_B_DONE $(date +%H:%M:%S)"; wait
echo "=== A4B_DONE $(date +%H:%M:%S)"
