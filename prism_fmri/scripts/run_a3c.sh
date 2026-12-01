#!/bin/bash
# A-3 ㉰ 다시 짬 (12-02 총괄 03:00 · 사용자 확인 03:00): run_a3.sh는 avg_pairs.txt = skip으로 조향 없음 · 쌍 1까지만 하고 끝냄
#  여기서 이어서 (모두 정답 값 조향, 피험자 1번 test 104, 같은 바탕): 쌍 22 하나 → 밝기 작은 6쌍 평균(7,8,10,11,16,22) → 통과 13쌍 평균
#  "fMRI 값 · 평균"은 이번에 안 돎
#  시간 규칙: 5090은 08:00까지만. 조건마다 시작 전에 서버 시각 + 예상 시간(생성 104개 ≈ 26분 + 뒤처리, 넉넉히 35분)이
#  08:00을 넘으면 시작하지 않고 끝냄. 돌던 조건은 끝까지(생성 · 진단 렌더 · 측정). 기다리는 동안 10분마다 시각 확인
# 사용: nohup bash run_a3c.sh > $W/logs/a3c.log 2>&1 < /dev/null & disown
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
G=$W/prism_a3; PY=$W/venv/bin/python; C=$W/prism_full/eval_ausvp_app_v384; TM=microsoft/TRELLIS-text-base; FT=$W/prism_g1/ft/ft_4000.pt
TOK=$C/infer/s01/sub-0001_keep/tokens; P0=$C/text/s01/prompt.json; SEL=$W/prism_g1b/yaw_s01/yawsel.json; ZG=$W/prism_v8/steer/z_gt.json
END=$(date -d "today 08:00" +%s); NEED=$(( 35 * 60 ))
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
ok_time() { local now=$(date +%s); [ $(( now + NEED )) -le $END ]; }
echo "=== A-3c 시작 $(date '+%m-%d %H:%M') | 코드 $(cd $PR && git log --oneline -1 | cut -c1-40) | 마감 08:00, 조건당 여유 $((NEED/60))분"
# 본 스크립트(run_a3.sh)가 조향 없음 · 쌍 1 뒤처리까지 끝내기를 기다림 (10분마다 시각 기록)
n=0; until grep -qaE "A3_DONE|Traceback" $W/logs/a3.log; do sleep 30; n=$((n+1)); [ $((n % 20)) -eq 0 ] && echo "기다림(run_a3.sh) $(date +%H:%M)"; done
grep -qa Traceback $W/logs/a3.log && { echo "run_a3.sh 오류 — 멈춤"; exit 1; }
echo "run_a3.sh 끝 확인 $(date +%H:%M:%S)"
for spec in gt_p22:22 gt_avg6:7,8,10,11,16,22 gt_avg13:1,5,6,7,8,9,10,11,16,20,22,27,30; do
  t=${spec%%:*}; pp=${spec#*:}
  ok_time || { echo "=== 시간 마감: $t 시작 안 함 ($(date +%H:%M), 08:00까지 ${NEED}초 여유 없음)"; break; }
  wait_gpu_free a3c_$t
  ok_time || { echo "=== 시간 마감(GPU 기다린 뒤): $t 시작 안 함 ($(date +%H:%M))"; break; }
  echo "GEN|$t|start|$(date +%H:%M:%S)"
  $PY $PR/a3_steer_json.py --mode z --base $P0 --z $ZG --pairs $pp --tag $t --out $G/json/$t.json
  mgpy $PR/trellis_tools.py gen --pred $TOK --slat_text $P0 --steer_runs $G/json/$t.json --text_model $TM --ss_ft $FT --out $G/gen 2>&1 | grep -aE "GEN_DONE|조향 세트|Error|Traceback"
  echo "GLB|$t|$(ls $G/gen/$t/*/*.glb 2>/dev/null | wc -l)|$(date +%H:%M:%S)"
  $PY $PR/yaw_apply.py --glb $G/gen/$t --sel $SEL --out $G/yawg/$t | grep -o "YAWAPPLY_DONE [0-9]*개"
  mgpy $PR/v8_diag_render.py --glb $G/yawg/$t --out $G/diag/$t 2>&1 | grep -aE "DONE|Error"
  $PY $PR/v8_react_feat.py --diag $G/diag --sets $t --out $G/react --workers 6 2>&1 | grep -aE "DONE|Error" | tail -1
  echo "COND_DONE|$t|$(date +%H:%M:%S)"
done
echo "=== A3C_DONE $(date +%H:%M:%S)"
