#!/bin/bash
# A-4 (12-02 총괄 인계 · 사용자 확인 11:23, 5090 GPU 0, 학습 없음): 최종 모델(S-3 토큰 + G-2 형상 미세조정 A)에서 문장 쌍 22 확인
#  피험자 1 · 6 test 104, seed 42, 원래 생성 경로(gen --pred + --ss_ft ft_A), 2단계 "a {예측 범주}", 세기 α = Pro6000 S-3 steer.json 그대로
#  조건(생성 순서): s1 base → p1 → p22, s6 base → p1 → p22, 그다음 x22m8 s1 · s6 (8세트 밖 생성 없음)
#  조건마다: 방향 보정(base 세트로 12방위 렌더 → yawsel, 같은 형상인 조향 세트에 그대로) → 진단 렌더 → 고주파 · 밝기 특징
#  8지표(run_eval.sh) + CLIP 범주(d1_clip.py)는 생성과 나란히 따로 줄: s1_p22 → s1_p1 → s6_p22 → s6_p1 → s1_base → s6_base → s1_x22m8 → s6_x22m8
#  시간 검사: 생성 시작 전 서버 시각 + 조건 실측(쌍 하나 · 조향 없음 29분 → 여유 넣어 35분)이 GEN_END(기본 19:00)를 넘으면 시작 안 함
#  GPU 메모리: 생성(약 19 GB)과 8지표 LPIPS(약 13 GB, run_eval이 15 GB 빌 때까지 기다림)가 겹치지 않게 생성 전에 22 GB 빌 때까지 기다림
# 입력($G/in): s1 · s6/{steer.json, prompt_text.json}, tokens/s1 · s6 (S-3 test 예측 토큰), ft_A/ft_4000.pt
# 사용: nohup bash run_a4.sh > $W/logs/a4.log 2>&1 < /dev/null & disown   (진행: watch -n 1 bash status_a4.sh)
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
G=$W/prism_a4; PY=$W/venv/bin/python; TM=microsoft/TRELLIS-text-base; FT=$G/in/ft_A/ft_4000.pt
F=/home/oem/jhj/fair_eval; V=$F/fair_eval; export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
GEN_END=$(date -d "today ${GEN_END:-19:00}" +%s); NEED=$(( 35 * 60 ))
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
cnt() { ls $1/*/*.glb 2>/dev/null | wc -l; }
for s in 1 6; do for f in $G/in/s$s/steer.json $G/in/s$s/prompt_text.json $G/in/tokens/s$s; do [ -e $f ] || { echo "없음 $f — 멈춤"; exit 1; }; done; done
[ -f $FT ] || { echo "없음 $FT — 멈춤"; exit 1; }
mkdir -p $G/json $G/gen $G/yaw $G/yawg $G/diag $G/react $G/clip
echo "=== A-4 시작 $(date '+%m-%d %H:%M') | 코드 $(cd $PR && git log --oneline -1 | cut -c1-40) | ft_A $(md5sum < $FT | cut -c1-8) | 생성 마감 $(date -d @$GEN_END +%H:%M)"
post() {   # 피험자 조건 → 방향 보정 → 진단 렌더 → 특징
  local s=$1 c=$2 t=s$1_$2 Y=$G/yaw/s$1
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
  for t in s1_p22 s1_p1 s6_p22 s6_p1 s1_base s6_base s1_x22m8 s6_x22m8; do E=a4_$t
    until [ -f $G/yawg/$t.done ]; do { [ -f $G/gen_stopped ] && ! grep -q "GEN|$t|start" $W/logs/a4.log; } && break; sleep 60; done
    [ -f $G/yawg/$t.done ] || { echo "EVAL_SKIP|$t|생성 안 됨"; continue; }
    echo "EVAL|$t|start|$(date +%H:%M:%S)"
    [ -f $V/out/$E/values.txt ] || bash $V/run_eval.sh $E $G/yawg/$t glb 0 > $F/logs/eval_$E.log 2>&1
    mgpy $PR/d1_clip.py --out $G/clip --dirs $t=$V/out/$E/render_R2 2>&1 | grep -aE "CLIP_DONE|Error" | tail -1
    echo "CV|$t | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/$E/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"; done
  echo "=== EVAL_DONE $(date +%H:%M:%S)"; }
evalq > $W/logs/a4_eval.log 2>&1 &
for spec in 1:base 1:p1 1:p22 6:base 6:p1 6:p22 1:x22m8 6:x22m8; do s=${spec%%:*}; c=${spec#*:}; t=s${s}_$c
  [ $(cnt $G/gen/$t) -ge 104 ] && { echo "있음 $t"; post $s $c & continue; }
  [ $(( $(date +%s) + NEED )) -le $GEN_END ] || { echo "=== 시간 마감: $t 시작 안 함 ($(date +%H:%M))"; touch $G/gen_stopped; break; }
  wait_gpu_free a4_$t; freewait 22000
  [ $(( $(date +%s) + NEED )) -le $GEN_END ] || { echo "=== 시간 마감(GPU 기다린 뒤): $t 시작 안 함 ($(date +%H:%M))"; touch $G/gen_stopped; break; }
  echo "GEN|$t|start|$(date +%H:%M:%S)"
  $PY $PR/a4_steer_json.py --steer $G/in/s$s/steer.json --base $G/in/s$s/prompt_text.json --cond $c --tag $t --out $G/json/$t.json
  mgpy $PR/trellis_tools.py gen --pred $G/in/tokens/s$s --slat_text $G/in/s$s/prompt_text.json --steer_runs $G/json/$t.json --text_model $TM --ss_ft $FT --out $G/gen 2>&1 | grep -aE "GEN_DONE|형상 flow|조향 세트|Error|Traceback"
  echo "GLB|$t|$(cnt $G/gen/$t)|$(date +%H:%M:%S)"
  post $s $c &
done
touch $G/gen_stopped; echo "=== GEN_LOOP_DONE $(date +%H:%M:%S)"; wait
echo "=== A4_DONE $(date +%H:%M:%S)"
