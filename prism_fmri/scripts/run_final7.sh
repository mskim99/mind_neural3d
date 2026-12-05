#!/bin/bash
# FINAL-7 (12-05, 5090 GPU 0, 사용자 지시 20:10 "그걸로 전체 인원에 대해 다 돌려서 지표랑 정성정량을 내자"): 최종 모델을 7명 전원에 — A-4와 같은 절차
#  최종 모델 = S-3 인코더(7명 체크포인트, 예측 토큰) + 미세조정 형상 생성기 ft_A 4000 + Appearance 쌍 1 조향(S-3 Detail 값, Pro6000 steer.json 그대로) · seed 42
#  1 · 6번은 A-4에 이미 있음(a4_s1_p1 · a4_s6_p1 · base) → 여기서는 2 · 3 · 5 · 7 · 8번만
#  피험자마다: 생성 base(조향 없음) → p1(최종) / 방향 보정(base로 12방위 렌더 → yawsel, p1에 그대로) → 진단 렌더 · 세밀함 / 8지표 + CLIP
#  8지표 줄 순서: 모든 피험자 p1 먼저 → 그다음 base (base 8지표는 Appearance 몫 비교용)
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_final7.sh > /home/oem/jhj/MinD-3D++/logs/final7.log 2>&1 < /dev/null & disown
# 진행: watch -n 1 'bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/status_final7.sh'
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
G=$W/prism_final7; PY=$W/venv/bin/python; TM=microsoft/TRELLIS-text-base; FT=$W/prism_a4/in/ft_A/ft_4000.pt; SB=$W/prism_branch/subs/s3
F=/home/oem/jhj/fair_eval; V=$F/fair_eval; export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
FS=${FS:-"2 3 5 7 8"}   # common.sh가 SUBS를 씀 → 이름 따로
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
cnt() { ls $1/*/*.glb 2>/dev/null | wc -l; }
mkdir -p $G/json $G/gen $G/yaw $G/yawg $G/diag $G/react $G/clip $G/in
[ -f $FT ] || { echo "없음 $FT — 멈춤"; exit 1; }
for s in $FS; do d=$SB/sub-000${s}_keep; for f in $d/tokens $d/prompt_text.json $W/prism_s3/s$s/steer.json; do [ -e $f ] || { echo "없음 $f — 멈춤"; exit 1; }; done
  [ $(ls $d/tokens | wc -l) -eq 104 ] || { echo "토큰 104개 아님 s$s — 멈춤"; exit 1; }; done
echo "=== FINAL-7 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h) | ft_A $(md5sum < $FT | cut -c1-8) | 피험자 $FS"
post() {   # A-4 post()와 같음
  local s=$1 c=$2 t=s$1_$2 Y=$G/yaw/s$1
  if [ $c = base ]; then mkdir -p $Y
    if [ ! -f $Y/yawsel.json ]; then ls $G/gen/$t/*/*.glb > $Y/list.txt
      $FE_BLENDER -b -t 4 -P $V/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
        --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -5
      freewait 6000; mgpy $PR/trellis_tools.py yawsel --frames $Y/render --pred $SB/sub-000${s}_keep/tokens --out $Y --nview 12 | grep -E "YAWSEL_DONE|Error|없음"; fi
  else until [ -f $Y/yawsel.json ]; do sleep 30; done; fi
  [ $(cnt $G/yawg/$t) -ge 104 ] || $PY $PR/yaw_apply.py --glb $G/gen/$t --sel $Y/yawsel.json --out $G/yawg/$t | grep -o "YAWAPPLY_DONE [0-9]*개"
  mgpy $PR/v8_diag_render.py --glb $G/yawg/$t --out $G/diag/$t 2>&1 | grep -aE "DONE|Error"
  $PY $PR/v8_react_feat.py --diag $G/diag --sets $t --out $G/react --workers 6 2>&1 | grep -aE "DONE|Error" | tail -1
  echo "POST_DONE|$t|$(date +%H:%M:%S)"; touch $G/yawg/$t.done; }
evalq() {   # 8지표 + CLIP 줄: p1 전부 먼저, 그다음 base
  for c in p1 base; do for s in $FS; do t=s${s}_$c; E=final7_$t
    until [ -f $G/yawg/$t.done ]; do [ -f $G/gen_failed_$t ] && break; sleep 60; done
    [ -f $G/yawg/$t.done ] || { echo "EVAL_SKIP|$t|생성 안 됨"; continue; }
    echo "EVAL|$t|start|$(date +%H:%M:%S)"
    [ -f $V/out/$E/values.txt ] || bash $V/run_eval.sh $E $G/yawg/$t glb 0 > $F/logs/eval_$E.log 2>&1
    mgpy $PR/d1_clip.py --out $G/clip --dirs $t=$V/out/$E/render_R2 2>&1 | grep -aE "CLIP_DONE|Error" | tail -1
    cp $V/out/$E/values.txt $G/values_$t.txt 2>/dev/null
    echo "CV|$t | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/$E/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"; done; done
  echo "=== EVAL_DONE $(date +%H:%M:%S)"; }
evalq > $W/logs/final7_eval.log 2>&1 &
for s in $FS; do for c in base p1; do t=s${s}_$c
  if [ $(cnt $G/gen/$t) -lt 104 ]; then
    wait_gpu_free final7_$t; freewait 22000
    echo "GEN|$t|start|$(date +%H:%M:%S)"
    $PY $PR/a4_steer_json.py --steer $W/prism_s3/s$s/steer.json --base $SB/sub-000${s}_keep/prompt_text.json --cond $c --tag $t --out $G/json/$t.json
    mgpy $PR/trellis_tools.py gen --pred $SB/sub-000${s}_keep/tokens --slat_text $SB/sub-000${s}_keep/prompt_text.json --steer_runs $G/json/$t.json --text_model $TM --ss_ft $FT --out $G/gen 2>&1 | grep -aE "GEN_DONE|형상 flow|조향 세트|Error|Traceback"
  fi
  echo "GLB|$t|$(cnt $G/gen/$t)/104|$(date +%H:%M:%S)"
  [ $(cnt $G/gen/$t) -ge 104 ] || { echo "생성 모자람 $t — 이 세트 건너뜀"; touch $G/gen_failed_$t; continue; }
  post $s $c &
done; done
echo "=== GEN_LOOP_DONE $(date +%H:%M:%S)"; wait
(cd $W && tar cf $G/final7.tar prism_final7/react prism_final7/diag prism_final7/clip prism_final7/values_*.txt prism_final7/yaw/s*/yawsel.json prism_final7/json)
echo "=== FINAL7_DONE $(date +%H:%M:%S)"
