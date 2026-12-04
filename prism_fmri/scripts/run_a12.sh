#!/bin/bash
# A-12 (12-04, 5090 GPU 0, 총괄 제안 · 사용자 확인 23:11 "일단 돌려놓고"): 세밀함 손잡이가 약한 원인 가리기 — 형상 생성기(얼림 vs 미세조정 ft_A 4000) × 정답 정의(category 평균 뺌 A-7 vs 전체 표준화 A-9)
#  세트 3개 (모두 1번 test 104개, S-3 토큰 · 같은 문장 · seed 42, 문서 방식 두 문장 임베딩 보간 — trellis_tools --slat_mix):
#   frz_base  = 얼린 형상 · 조향 없음                       (방향 보정 없이 진단 렌더 — 얼린 형상용 yawsel 없음, A-7과 같음)
#   frz_a9gt  = 얼린 형상 · A-9 ㉱ 정답 값 (mix_g_gt.json)   (방향 보정 없음, frz_base와 비교)
#   ftA_a7gt  = 미세조정 형상 · A-7 ㉯ 정답 값 (mix_gt.json, τ 0.690) (A-4 1번 yawsel로 방향 보정 — A-9 · A-11과 같음, 비교 = A-4 s1_base)
#  세밀함만 잼 (진단 렌더 → 반응 특징). 8지표 · CLIP은 하지 않음.
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_a12.sh > /home/oem/jhj/MinD-3D++/logs/a12.log 2>&1 < /dev/null & disown
# 진행: watch -n 1 'bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/status_a12.sh'
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
A=$W/prism_a12; G=$W/prism_a4; I=$G/in; PY=$W/venv/bin/python; TM=microsoft/TRELLIS-text-base; mkdir -p $A/gen $A/yawg $A/diag $A/react
FT=$I/ft_A/ft_4000.pt; TK=$I/tokens/s1; PT=$I/s1/prompt_text.json; YS=$G/yaw/s1/yawsel.json
M7=$A/mix_a7_gt.json; M9=$W/prism_a9/mix_g_gt.json
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
for f in $FT $PT $YS $M7 $M9; do [ -f $f ] || { echo "없음 $f — 멈춤"; exit 1; }; done
[ -d $TK ] || { echo "없음 $TK — 멈춤"; exit 1; }
echo "=== A-12 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h)"
run() {   # $1 = 세트 이름, $2 = 형상(frz|ft), $3 = mix json(없으면 -)
  t=$1; ex=""; [ "$2" = ft ] && ex="--ss_ft $FT"; [ "$3" != - ] && ex="$ex --slat_mix $3"
  if [ "$(ls $A/gen/$t/*/*.glb 2>/dev/null | wc -l)" -lt 104 ]; then
    wait_gpu_free a12_$t; until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 22000 ]; do sleep 30; done
    echo "GEN|$t|start|$(date +%H:%M:%S)"
    (cd $W/run && mgpy $PR/trellis_tools.py gen --pred $TK --slat_text $PT --text_model $TM $ex --out $A/gen/$t > $A/gen/$t.log 2>&1)
    grep -aE "GEN_DONE|임베딩 보간|형상 flow|Error|Traceback" $A/gen/$t.log | head -4
  fi
  echo "GLB|$t|$(ls $A/gen/$t/*/*.glb 2>/dev/null | wc -l)/104|$(date +%H:%M:%S)"
  src=$A/gen/$t
  if [ "$2" = ft ]; then $PY $PR/yaw_apply.py --glb $A/gen/$t --sel $YS --out $A/yawg/$t | grep -o "YAWAPPLY_DONE [0-9]*개"; src=$A/yawg/$t; fi
  mgpy $PR/v8_diag_render.py --glb $src --out $A/diag/$t 2>&1 | grep -aE "DONE|Error"
  $PY $PR/v8_react_feat.py --diag $A/diag --sets $t --out $A/react --workers 6 2>&1 | grep -aE "DONE|Error" | tail -1
  echo "SET_DONE|$t|$(date +%H:%M:%S)"
}
run frz_base frz -
run frz_a9gt frz $M9
run ftA_a7gt ft $M7
cp $M9 $A/mix_a9_g_gt.json
(cd $W && tar cf $A/a12.tar prism_a12/react prism_a12/diag prism_a12/mix_a7_gt.json prism_a12/mix_a9_g_gt.json prism_a12/gen/frz_base.log prism_a12/gen/frz_a9gt.log prism_a12/gen/ftA_a7gt.log)
echo "=== A12_DONE $(date +%H:%M:%S)"
