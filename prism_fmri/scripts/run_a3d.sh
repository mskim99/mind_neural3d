#!/bin/bash
# A-3 남는 시간 채우기 (12-02 총괄 03:01 · 사용자 확인 03:00, 5090은 08:00까지): run_a3c.sh(조건 3 ~ 5)가 끝난 뒤
#  6. 엇갈린 조합 (㉯와 같은 12물체 · α −2 −1 +1 +2): plus 22 × minus 8 · 10 · 9 · 6 → plus 1 × 같은 4개 (조합 하나 48개씩)
#  7. fMRI 값 · 밝기 작은 6쌍 평균 (104)  →  8. fMRI 값 · 쌍 22 하나 (104)
#  시간 규칙: 단계(6번은 조합) 시작 전에 서버 시각 + 예상 시간이 08:00을 넘으면 시작하지 않고 끝냄. 돌던 것은 끝까지. 기다리는 동안 10분마다 시각 기록
#   예상 시간(실측 기준, 여유 포함): 조합 48개 ≈ 11분 + 뒤처리 → 16분 / 104개 ≈ 26분 + 뒤처리 → 35분
# 사용: nohup bash run_a3d.sh > $W/logs/a3d.log 2>&1 < /dev/null & disown
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
G=$W/prism_a3; PY=$W/venv/bin/python; C=$W/prism_full/eval_ausvp_app_v384; TM=microsoft/TRELLIS-text-base; FT=$W/prism_g1/ft/ft_4000.pt
TOK=$C/infer/s01/sub-0001_keep/tokens; P0=$C/text/s01/prompt.json; SEL=$W/prism_g1b/yaw_s01/yawsel.json; ZF=$W/prism_f3/steer_s01.json
END=$(date -d "today 08:00" +%s)
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
ok_time() { [ $(( $(date +%s) + $1 * 60 )) -le $END ]; }
gen() { mgpy $PR/trellis_tools.py gen --pred $TOK --slat_text $P0 --steer_runs $G/json/$1.json --text_model $TM --ss_ft $FT --out $G/gen 2>&1 | grep -aE "GEN_DONE|조향 세트|Error|Traceback"; }
post() { for t in "$@"; do $PY $PR/yaw_apply.py --glb $G/gen/$t --sel $SEL --out $G/yawg/$t | grep -o "YAWAPPLY_DONE [0-9]*개"
    mgpy $PR/v8_diag_render.py --glb $G/yawg/$t --out $G/diag/$t 2>&1 | grep -aE "DONE|Error"; done
  $PY $PR/v8_react_feat.py --diag $G/diag --sets $(echo "$@" | tr ' ' ',') --out $G/react --workers 6 2>&1 | grep -aE "DONE|Error" | tail -1; }
step() {   # 이름 필요분 → 시각 검사 · GPU 검사 · 다시 시각 검사
  ok_time $2 || { echo "=== 시간 마감: $1 시작 안 함 ($(date +%H:%M), ${2}분 여유 없음)"; return 1; }
  wait_gpu_free a3d_$1; ok_time $2 || { echo "=== 시간 마감(GPU 기다린 뒤): $1 시작 안 함 ($(date +%H:%M))"; return 1; }
  echo "GEN|$1|start|$(date +%H:%M:%S)"; }
echo "=== A-3d 시작 $(date '+%m-%d %H:%M') | 코드 $(cd $PR && git log --oneline -1 | cut -c1-40) | 마감 08:00"
n=0; until grep -qaE "A3C_DONE|Traceback|멈춤" $W/logs/a3c.log 2>/dev/null; do sleep 30; n=$((n+1)); [ $((n % 20)) -eq 0 ] && echo "기다림(run_a3c.sh) $(date +%H:%M)"; done
grep -qaE "Traceback|멈춤" $W/logs/a3c.log && { echo "run_a3c.sh 오류 — 멈춤"; exit 1; }
grep -qa "시간 마감" $W/logs/a3c.log && { echo "=== run_a3c.sh가 시간 마감으로 끝남 — 여기도 시작 안 함"; echo "=== A3D_DONE $(date +%H:%M:%S)"; exit 0; }
echo "run_a3c.sh 끝 확인 $(date +%H:%M:%S)"
# fMRI 값 · 쌍 1 = G-1b 1번 재사용(방향 적용된 GLB) — 진단 렌더 · 측정만 (7 · 8번과 비교용, 2분 안팎)
[ -f $G/react/react_g1b_fmri_p1.npz ] || { mgpy $PR/v8_diag_render.py --glb $G/yawg/g1b_fmri_p1 --out $G/diag/g1b_fmri_p1 2>&1 | grep -aE "DONE|Error"; $PY $PR/v8_react_feat.py --diag $G/diag --sets g1b_fmri_p1 --out $G/react --workers 6 2>&1 | grep -aE "DONE|Error" | tail -1; }
STOP=0
for pm in 22:8 22:10 22:9 22:6 1:8 1:10 1:9 1:6; do
  t=x${pm/:/m}; step $t 16 || { STOP=1; break; }
  $PY $PR/a3_steer_json.py --mode sel --no_base 1 --sel_pairs "" --cross $pm --base $P0 --names $W/prism_v8/steer/small_names.txt --out $G/json/$t.json > /dev/null
  gen $t; T=$($PY -c "import json;print(' '.join(json.load(open('$G/json/$t.json'))))")
  echo "GLB|$t|$(ls $G/gen/${t}_a*/*/*.glb 2>/dev/null | wc -l)|$(date +%H:%M:%S)"; post $T; echo "COND_DONE|$t|$(date +%H:%M:%S)"
done
if [ $STOP = 0 ]; then
  for spec in fmri_avg6:7,8,10,11,16,22 fmri_p22:22; do
    t=${spec%%:*}; pp=${spec#*:}; step $t 35 || break
    $PY $PR/a3_steer_json.py --mode z --base $P0 --z $ZF --pairs $pp --tag $t --out $G/json/$t.json > /dev/null
    gen $t; echo "GLB|$t|$(ls $G/gen/$t/*/*.glb 2>/dev/null | wc -l)|$(date +%H:%M:%S)"; post $t; echo "COND_DONE|$t|$(date +%H:%M:%S)"
  done
fi
echo "=== A3D_DONE $(date +%H:%M:%S)"
