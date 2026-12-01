#!/bin/bash
# A-1 ㉮ (12-01 사용자 확인 14:08, 5090 GPU 0, 학습 없음): 부위별 외형 넣기 상한 — 피험자 SUBN(기본 01) test 104
#  바탕 = F-3 조향 있음과 같은 원래 경로(gen --pred, seed 42, F-3 예측 토큰 · 외형 문장), 1단계 형상은 조건 사이 같음 → 2단계만 바꿈
#  조건 json(a1_steer_json.py, 정답 값): b_scalar · c_part · e_wholecol · d_partcol (ⓐ 조향 없음 = F-3 조향 없음 진단 렌더 재사용)
#  14:12 총괄: ⓑ → ⓒ → ⓔ → ⓓ 순으로 생성하고, 세트마다 바로 뒤처리(방향 보정(F-3 yawsel 그대로, 형상 같음) → 진단 렌더 → 부위 측정, CPU 병렬)
#  → 중간값(부위 상관 · 색 맞음)을 먼저 봄. 8지표(c · d · e)는 생성 · 측정이 다 끝난 뒤
# 사용: nohup bash run_a1_gen.sh > $W/logs/a1_gen.log 2>&1 < /dev/null & disown   (진행: watch -n 1 bash status_a1.sh)
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
SN=${SUBN:-01}; A=$W/prism_a1; J=$A/json_s$SN; C=$W/prism_full/eval_ausvp_app_v384; TOK=$C/infer/s$SN/sub-00${SN}_keep/tokens; P0=$C/text/s$SN/prompt.json; SEL=$W/prism_yaw/f3_s$SN/yawsel.json
PY=$W/venv/bin/python; TM=microsoft/TRELLIS-text-base; SETS=${SETS:-b_scalar c_part e_wholecol}   # 14:22 총괄 · 사용자 14:20: ⓓ는 Pro6000 소수 확인으로 (5090 안 함)
F=/home/oem/jhj/fair_eval; V=$F/fair_eval; export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
for f in $TOK $P0 $SEL $J/b_scalar.json; do [ -e $f ] || { echo "없음 $f — 멈춤"; exit 1; }; done
pt() { [ $1 = e_wholecol ] && echo $J/prompt_e_wholecol.json || echo $P0; }
echo "=== A-1 ㉮ 시작 $(date '+%m-%d %H:%M') | s$SN | 세트 $SETS | 코드 $(cd $PR && git log --oneline -1 | cut -c1-40)"
wait_gpu_free a1_gen
post() {   # $1 = 세트: 방향 보정 → 진단 렌더 → 부위 측정
  local s=$1 g=$A/gen_s$SN/$1
  [ $(ls $g/yawg/*/*.glb 2>/dev/null | wc -l) -ge 104 ] || $PY $PR/yaw_apply.py --glb $g/glb --sel $SEL --out $g/yawg | grep -o "YAWAPPLY_DONE [0-9]*개"
  (cd $MG && source $MG/mg_guard.sh >/dev/null && python $PR/v8_diag_render.py --glb $g/yawg --out $A/diag_s$SN/$s) 2>&1 | grep -E "DONE|Error"
  [ -f $A/meas_s$SN/$s.npz ] || $PY -I $PR/a1_targets.py --mode img --img_root $A/diag_s$SN/$s --views 0,1,2,3,4,5 --out $A/meas_s$SN/$s.npz --workers 6 | grep -aE "DONE|FAIL" | tail -2
  echo "MEAS|$s|$(date +%H:%M:%S)"; }
evals() { for s in c_part e_wholecol; do g=$A/gen_s$SN/$s; E=yaw_a1${s%%_*}_s$SN
  [ -f $V/out/$E/values.txt ] || bash $V/run_eval.sh $E $g/yawg glb 0 > $F/logs/eval_$E.log 2>&1
  echo "CV|$s | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/$E/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"; done; }
mkdir -p $A/meas_s$SN
[ -f $A/meas_s$SN/a_none.npz ] || $PY -I $PR/a1_targets.py --mode img --img_root $W/prism_f3/diag/ns_s$SN --views 0,1,2,3,4,5 --out $A/meas_s$SN/a_none.npz --workers 6 | grep -aE "DONE" | tail -1
PIDS=""
for s in $SETS; do g=$A/gen_s$SN/$s
  echo "=== 생성 $s $(date +%H:%M:%S)"
  [ $(ls $g/glb/*/*.glb 2>/dev/null | wc -l) -ge 104 ] || mgpy $PR/trellis_tools.py gen --pred $TOK --slat_text $(pt $s) --slat_steer $J/$s.json --text_model $TM --out $g/glb 2>&1 | grep -aE "GEN_DONE|조향|Error|Traceback"
  echo "GLB|$s|$(ls $g/glb/*/*.glb 2>/dev/null | wc -l)|$(date +%H:%M:%S)"
  post $s > $W/logs/a1_post_${s}_s$SN.log 2>&1 & PIDS="$PIDS $!"
done
wait $PIDS; cat $W/logs/a1_post_*_s$SN.log | grep -aE "MEAS"
echo "=== 8지표 $(date +%H:%M:%S)"; evals
echo "=== A1_GEN_DONE $(date +%H:%M:%S)"
