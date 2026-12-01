#!/bin/bash
# A-3 ㉯ 추가 (12-01 총괄 23:26 · 사용자 23:25): ㉠(CLIP 30쌍 점수) 위 10쌍 + 쌍 1 중 처음 10쌍에 없던 쌍(SEL2, 예 "11,12,16,20,22,26,27,30")을 같은 12물체 × α 4개로
#  생성은 run_a3.sh의 뒤쪽 생성 줄(gt_p1.json)에 태그를 앞에 붙여 끼움(GPU 생성 하나씩 · 다시 띄우지 않음) → 여기서는 json을 만들고, 생성이 다 되면 뒤처리만
#  뒤처리 = run_a3.sh와 같음: G-1b 1번 yawsel → 진단 렌더 → 반응 특징
# 사용: SEL2=11,12,… nohup bash run_a3b.sh > $W/logs/a3b.log 2>&1 < /dev/null & disown
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
G=$W/prism_a3; PY=$W/venv/bin/python; P0=$W/prism_full/eval_ausvp_app_v384/text/s01/prompt.json; SEL=$W/prism_g1b/yaw_s01/yawsel.json
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
echo "=== A-3 ㉯ 추가 $(date '+%m-%d %H:%M') | 쌍 ${SEL2:?}"
grep -q "GLB|sel|" $W/logs/a3.log && { echo "이미 gt_p1 생성이 시작됐을 수 있음 — 멈춤"; exit 1; }
$PY $PR/a3_steer_json.py --mode sel --no_base 1 --sel_pairs $SEL2 --base $P0 --names $W/prism_v8/steer/small_names.txt --out $G/json/sel2.json
$PY -c "
import json; a = json.load(open('$G/json/sel2.json')); b = json.load(open('$G/json/gt_p1.json')); assert list(b) == ['gt_p1'], list(b)
a.update(b); json.dump(a, open('$G/json/gt_p1.json', 'w'), indent=1); print('gt_p1.json 태그', len(a), list(a)[:2], '…', list(a)[-1])"
T=$($PY -c "import json;print(' '.join(json.load(open('$G/json/sel2.json'))))"); N=$(( $(echo $T | wc -w) * 12 ))
until [ $(ls $G/gen/p*_a*/*/*.glb 2>/dev/null | wc -l) -ge $(( 480 + N )) ] || grep -qaE "Traceback" $W/logs/a3.log; do sleep 60; done
echo "GLB|sel2|$N|$(date +%H:%M:%S)"
for t in $T; do [ $(ls $G/yawg/$t/*/*.glb 2>/dev/null | wc -l) -ge 12 ] || $PY $PR/yaw_apply.py --glb $G/gen/$t --sel $SEL --out $G/yawg/$t | grep -o "YAWAPPLY_DONE [0-9]*개"
  mgpy $PR/v8_diag_render.py --glb $G/yawg/$t --out $G/diag/$t 2>&1 | grep -aE "DONE|Error"; done
$PY $PR/v8_react_feat.py --diag $G/diag --sets $(echo $T | tr ' ' ',') --out $G/react --workers 6 2>&1 | grep -aE "DONE|Error" | tail -2
echo "=== SEL2_DONE $(date +%H:%M:%S)"
