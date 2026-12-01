#!/bin/bash
# A-3 (12-01 사용자 확인 23:10 ~ 23:22, 5090 GPU 0, 학습 없음): 디테일 문장 쌍 10개 선별 → 통과 쌍 평균 조향
#  바탕 = F-3 모델 피험자 1번 예측 토큰 + 형상 미세조정(--ss_ft prism_g1/ft/ft_4000.pt, G-1b와 같은 원래 경로) · seed 42 · 2단계 문장 "a {예측 범주}"
#  ㉮ base + ㉯ 10쌍 × α {−2, −1, +1, +2} = V-8 물체 12개 (prism_v8/steer/small_names.txt), 한 번 띄워 --steer_runs
#  ㉰ 104개: gt_p1(정답 값 · 쌍 1)은 바로, gt_avg · fmri_avg는 $G/avg_pairs.txt(통과 쌍 "1,3,…")가 생기면
#  → 방향 = G-1b 1번 yawsel(같은 형상) → 진단 렌더(v8_diag_render.py) → 반응 특징(v8_react_feat.py). 8지표 없음
# 사용: nohup bash run_a3.sh > $W/logs/a3.log 2>&1 < /dev/null & disown   (진행: watch -n 1 bash status_a3.sh)
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
G=$W/prism_a3; PY=$W/venv/bin/python; C=$W/prism_full/eval_ausvp_app_v384; TM=microsoft/TRELLIS-text-base; FT=$W/prism_g1/ft/ft_4000.pt
TOK=$C/infer/s01/sub-0001_keep/tokens; P0=$C/text/s01/prompt.json; SEL=$W/prism_g1b/yaw_s01/yawsel.json
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
for f in $FT $TOK $P0 $SEL $W/prism_v8/steer/small_names.txt $W/prism_v8/steer/z_gt.json $W/prism_f3/steer_s01.json; do [ -e $f ] || { echo "없음 $f — 멈춤"; exit 1; }; done
mkdir -p $G/json; date +%s > $G/t0
echo "=== A-3 시작 $(date '+%m-%d %H:%M') | 코드 $(cd $PR && git log --oneline -1 | cut -c1-40)"
$PY $PR/a3_steer_json.py --mode sel --base $P0 --names $W/prism_v8/steer/small_names.txt --out $G/json/sel.json
$PY $PR/a3_steer_json.py --mode z --base $P0 --z $W/prism_v8/steer/z_gt.json --pairs 1 --tag gt_p1 --out $G/json/gt_p1.json
$PY $PR/a3_steer_json.py --mode z --base $P0 --z $W/prism_v8/steer/z_gt.json --pairs 1 --k 0 --tag base104 --out $G/json/base104.json   # α 0 = 조향 없음 104개 (밝기 변화 기준)
mkdir -p $G/yawg; [ -e $G/yawg/g1b_fmri_p1 ] || ln -s $W/prism_g1b/yaw_s01/glb $G/yawg/g1b_fmri_p1   # fMRI로 읽은 값 · 쌍 1 = G-1b 1번 재사용 (같은 설정, 방향 적용된 GLB)
gen() { wait_gpu_free a3_$1; mgpy $PR/trellis_tools.py gen --pred $TOK --slat_text $P0 --steer_runs $G/json/$1.json --text_model $TM --ss_ft $FT --out $G/gen 2>&1 | grep -aE "GEN_DONE|형상 flow|조향 세트|Error|Traceback"; }
post() {   # 태그들 → 방향 적용 → 진단 렌더 → 반응 특징
  for t in "$@"; do [ $(ls $G/yawg/$t/*/*.glb 2>/dev/null | wc -l) -ge $(ls $G/gen/$t/*/*.glb | wc -l) ] || $PY $PR/yaw_apply.py --glb $G/gen/$t --sel $SEL --out $G/yawg/$t | grep -o "YAWAPPLY_DONE [0-9]*개"
    mgpy $PR/v8_diag_render.py --glb $G/yawg/$t --out $G/diag/$t 2>&1 | grep -aE "DONE|Error"; done
  $PY $PR/v8_react_feat.py --diag $G/diag --sets $(echo "$@" | tr ' ' ',') --out $G/react --workers 6 2>&1 | grep -aE "DONE|Error" | tail -2; }
# ① ㉮ · ㉯ 생성 → ② gt_p1 생성(뒤에서)과 ㉮ · ㉯ 뒤처리를 나란히
gen sel; echo "GLB|sel|$(ls $G/gen/*/*/*.glb 2>/dev/null | wc -l)|$(date +%H:%M:%S)"
( for j in gt_p1 base104; do gen $j; echo "GLB|$j|$(ls $G/gen/$j/*/*.glb 2>/dev/null | wc -l)|$(date +%H:%M:%S)"; done ) &
post $($PY -c "import json;print(' '.join(json.load(open('$G/json/sel.json'))))"); echo "=== SEL_DONE $(date +%H:%M:%S)"
wait
# ③ 통과 쌍이 정해지면 평균 조향 (정답 값 · fMRI로 읽은 값). avg_pairs.txt = "skip"이면 건너뜀
until [ -f $G/avg_pairs.txt ]; do sleep 30; done; PA=$(tr -d ' \r\n' < $G/avg_pairs.txt); echo "=== 평균 쌍 $PA $(date +%H:%M:%S)"
if [ "$PA" != skip ]; then
  $PY $PR/a3_steer_json.py --mode z --base $P0 --z $W/prism_v8/steer/z_gt.json --pairs $PA --tag gt_avg --out $G/json/gt_avg.json
  $PY $PR/a3_steer_json.py --mode z --base $P0 --z $W/prism_f3/steer_s01.json --pairs $PA --tag fmri_avg --out $G/json/fmri_avg.json
  gen gt_avg; echo "GLB|gt_avg|$(ls $G/gen/gt_avg/*/*.glb 2>/dev/null | wc -l)|$(date +%H:%M:%S)"
  ( post gt_p1 base104 gt_avg; mgpy $PR/v8_diag_render.py --glb $G/yawg/g1b_fmri_p1 --out $G/diag/g1b_fmri_p1 2>&1 | grep -aE "DONE|Error"; $PY $PR/v8_react_feat.py --diag $G/diag --sets g1b_fmri_p1 --out $G/react --workers 6 2>&1 | grep -aE "DONE|Error" | tail -1 ) & gen fmri_avg; echo "GLB|fmri_avg|$(ls $G/gen/fmri_avg/*/*.glb 2>/dev/null | wc -l)|$(date +%H:%M:%S)"; wait
  post fmri_avg
else post gt_p1 base104; fi
echo "=== A3_DONE $(date +%H:%M:%S)"
