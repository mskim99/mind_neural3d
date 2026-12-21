#!/bin/bash
# A28 AP · APAC (총괄 인계 12-21 "추가 — AP · APAC" 절, 사용자 17:17 · 1명 모델 설정 사용자 12-22 01:03, 총괄 05:37 실행 지시)
#  모델 = prism_a28/vit_7000 (피험자 1만 · Bank · Perceptive 없음, 7,000 step) 인코더 + 그 LoRA. 새 피험자 fMRI를 피험자 1 자리로 넣음
#  (fMRI 입력 표준화 = 피험자 1 통계 그대로 · 외형 값 a만 평가 입력 전체로 평균 0 · sd 1, A20 원본 규칙)
#  ① 토큰 · 성분: infer_prism.py --fmri_sub (피험자 1 갈래) → 예측 범주 문장(text_prompts.py)
#  ② 외형 값 a = Mixed Features 릿지(a28_ridge.py --feat mixed, 피험자 1 train 1,300으로 맞춤 → 새 피험자 평가 입력에 적용, 평가 입력 전체로 표준화)
#  ③ 생성 시드 42: 새 토큰 + vit_7000 LoRA + 문장 + A14 FiLM(3446003e, s_A 8), 조향 없음
#  ④ 방향 보정 = 자기 GLB 12방위 렌더 + 자기 토큰 yawsel (A21 · A28과 같은 절차) → 밝기 후처리(run_a21.sh bright와 같은 식, 물체 수만 세트마다)
#  ⑤ 평가: AP = base_eval.sh(R2 8지표 + CLIP) / APAC = shape_eval_list.sh(CD · EMD · FPD, apac_sub0011_list.txt). EMD 새 정의(fair_eval dist.py f8b1dd53)
# 사용: setsid -f bash run_a28ns.sh > $W/prism_a28/ns7000/logs/run.log 2>&1 < /dev/null
SD=$(cd "$(dirname "$0")/.." && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=0
M=$W/prism_a28/vit_7000; A=${A28NS_DIR:-$W/prism_a28/ns7000}; mkdir -p $A/logs $A/yaw $A/pp $A/gen
TR=$MG/repo/third_party/TRELLIS; TM=microsoft/TRELLIS-text-base; PY=$W/venv/bin/python; DR=$W/data/fMRI-Shape; K=$PR/a12_glbk.py; MAXIT=${MAXIT:-3}
FILM=$W/prism_a14/s1/rd_true_l1/film_best.pt; CK=$M/enc/model_final.pt; FT=$M/ft/ft_best.pt
CPU="taskset -c 6-11,18-23 nice -n 10 ionice -c2 -n7"
F=/home/oem/jhj/fair_eval; export FE=$F/fair_eval FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
SHAPE=$W/mind_neural3d/prism_fmri/scripts/shape_eval_list.sh
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
ts() { date '+%m-%d %H:%M:%S'; }
declare -A NN=([ap]=104 [apac]=220) SUB=([ap]=sub-0009 [apac]=sub-0011) LS=([ap]=$DR/annotations/core_test_list.txt [apac]=$DR/annotations/apac_sub0011_list.txt)
[ "$(md5sum < $FILM | cut -c1-8)" = 3446003e ] || { echo "FiLM md5 다름 — 멈춤"; exit 1; }
for f in $CK $FT; do [ -f $f ] || { echo "$f 없음 — 멈춤"; exit 1; }; done
T=$($PY -c "import json, numpy as np; print(round(float(np.mean(list(json.load(open('$W/prism_a12/k/bright_gt130.json')).values()))), 3))")
echo "=== A28NS 시작 $(ts) | 코드 $(cat $A/code/COMMIT 2>/dev/null) | 인코더 $(md5sum < $CK | cut -c1-8) · LoRA $(md5sum < $FT | cut -c1-8) · FiLM 3446003e | 밝기 목표 $T"
[ -z "$(others_on_gpu)" ] || { echo "GPU 0에 다른 사람 작업 — 멈춤"; exit 1; }

# ① · ② 토큰 · 성분 · 문장 · 외형 값
for x in ap apac; do s=${SUB[$x]}; D=$A/tok/${s}_as01_keep
  [ "$(ls $D/tokens 2>/dev/null | wc -l)" = ${NN[$x]} ] || (cd $W/MinD-3D && $CPU $PY $PR/infer_prism.py --repo $W/MinD-3D --data_root $DR --ckpt $CK --out $A/tok --subs sub-0001 --fmri_sub $s --list ${LS[$x]} 2>&1 | grep -aE "범주 정확도|Error|Traceback")
  [ -f $D/prompt_text.json ] || $CPU $PY $PR/text_prompts.py --comp $D/components.npz --out $D/prompt_text.json
  [ -f $A/a_mixed_$x.json ] || (cd $W/MinD-3D && $CPU $PY $PR/a28_ridge.py --repo $W/MinD-3D --data_root $DR --ckpt $CK --prism $PR --app_npz $W/prism_a9/app_target_global.npz \
      --out $A --feat mixed --eval_sub $s --eval_list ${LS[$x]} --name a_mixed_$x 2>&1 | grep -aE "A28_RIDGE|Error|Traceback")
  [ -f $A/a_mixed_$x.json ] || { echo "외형 값 $x 없음 — 멈춤"; exit 1; }
  echo "TOK|$x|토큰 $(ls $D/tokens | wc -l) / ${NN[$x]} · 문장 $(test -f $D/prompt_text.json && echo 있음) · a $($PY -c "import json; print(len(json.load(open('$A/a_mixed_$x.json'))))")|$(ts)"
done

gen() { local x=$1 O=$A/gen/$1 D=$A/tok/${SUB[$1]}_as01_keep
  for try in 1 2 3; do [ "$(ls $O/*/*.glb 2>/dev/null | wc -l)" = ${NN[$x]} ] && break; wait_gpu_free a28ns_gen
    mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $D/tokens --slat_text $D/prompt_text.json --text_model $TM --seed 42 --ss_ft $FT \
      --a14_film $FILM --a14_a $A/a_mixed_$x.json --a14_sA 8 --out $O > $A/logs/gen_$x.log 2>&1; done
  echo "GEN|$x|$(ls $O/*/*.glb 2>/dev/null | wc -l) / ${NN[$x]}|$(ts)"; }
yrender() { local x=$1 Y=$A/yaw/$1; mkdir -p $Y; ls $A/gen/$x/*/*.glb > $Y/list.txt
  for try in 1 2; do [ $(ls $Y/render/*/11.png 2>/dev/null | wc -l) -ge ${NN[$x]} ] && break
    $CPU $FE_BLENDER -b -t 6 -P $FE/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
      --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 > $A/logs/yawrender_$x.log 2>&1; done
  echo "YR|$x|$(ls $Y/render/*/11.png 2>/dev/null | wc -l) / ${NN[$x]}|$(ts)"; }
yawsel() { local x=$1 Y=$A/yaw/$1; [ -f $Y/yawsel.json ] && return
  wait_gpu_free a28ns_yaw; mgpy $PR/trellis_tools.py yawsel --trellis_repo $TR --frames $Y/render --pred $A/tok/${SUB[$x]}_as01_keep/tokens --out $Y --nview 12 2>&1 | grep -aE "YAWSEL_DONE|Error|없음"
  echo "YAW|$x|$( [ -f $Y/yawsel.json ] && echo 있음 || echo 없음)|$(ts)"; }
bright() {   # run_a21.sh bright와 같은 식
  local s=$1 x=$1 YS=$A/yaw/$1/yawsel.json N=${NN[$1]} G0=$A/gen/$1 B=$A/pp/$1; mkdir -p $B/k $B/in $B/logs
  rend() { local g=$1 n=$2; $CPU $PY $PR/yaw_apply.py --glb $g --sel $YS --out $B/yaw_$n > /dev/null; ls $B/yaw_$n/*/*.glb > $B/in/list_$n.txt
    for try in 1 2 3; do [ $(ls $B/r0_$n/*/0.png 2>/dev/null | wc -l) -ge $N ] && break
      $CPU $FE_BLENDER -b -t 6 -P $FE/scripts/render.py -- --list $B/in/list_$n.txt --out_root $B/r0_$n --res 1024 --light 8000 --camera_dist 1.5 --fov 56 --views 0:30 --metallic0 > $B/logs/r0_$n.log 2>&1; done
    $PY $K bright --dir $B/r0_$n --out $B/k/bright_$n.json; echo "R0|$s|$n|$(ls $B/r0_$n/*/0.png | wc -l) / $N|$(ts)"; }
  stat() { $PY -c "import json, numpy as np; b=np.array(list(json.load(open('$1')).values())); print(f'IT|$s|$2|밝기 평균 {b.mean():.1f} · 목표 ±3 안 {int((abs(b - $T) < 3).sum())} / {len(b)} · 못 미친 물체 {int((b < $T - 3).sum())}')"; }
  rend $G0 b0; stat $B/k/bright_b0.json 0
  local KIN="" BIN=$B/k/bright_b0.json LAST="" it
  for it in $(seq 1 $MAXIT); do
    if [ -f $B/k/kb$it.json ] && [ -d $B/glbb$it ]; then echo "KB$it|있음 — 이어서"; else
      $PY $K k --glb_in $G0 --bright $BIN ${KIN:+--kin $KIN} --target $T --gamma 2.2 --kmax 6 --tol 3 --out $B/k/kb$it.json | sed "s/^/KB$it|/"
      if [ -n "$KIN" ] && $PY -c "import json, sys; a=json.load(open('$KIN')); b=json.load(open('$B/k/kb$it.json')); sys.exit(0 if all(abs(a[u]['k'] - b[u]['k']) < 1e-9 for u in b) else 1)"; then echo "KB$it|k가 더 바뀌지 않음 — 멈춤"; break; fi
      $CPU $PY $K scale --glb_in $G0 --glb_out $B/glbb$it --kjson $B/k/kb$it.json > /dev/null; fi
    rend $B/glbb$it nb$it; KIN=$B/k/kb$it.json; BIN=$B/k/bright_nb$it.json; LAST=$it; stat $BIN $it
    $PY -c "import json, numpy as np, sys; b=np.array(list(json.load(open('$BIN')).values())); sys.exit(0 if (abs(b - $T) < 3).all() else 1)" && { echo "IT|$s|$it|모두 목표 ±3 안 — 멈춤"; break; }
  done
  echo $LAST > $B/LAST; }
evalx() { local x=$1 B=$A/pp/$1 YS=$A/yaw/$1/yawsel.json NM=A28_${1}_s1only; local GL=$B/glbb$(cat $B/LAST)
  if [ $x = ap ]; then
    wait_gpu_free a28ns_eval; GLB=$GL TOK=x NAME=$NM OUT=$B/eval YS=$YS EVAL_GPU=0 bash $SD/base/base_eval.sh > $B/logs/eval.log 2>&1
  else
    $CPU $PY $PR/yaw_apply.py --glb $GL --sel $YS --out $B/yawg > /dev/null
    $CPU bash $SHAPE $NM $B/yawg ${LS[apac]} | tail -1
  fi
  echo "EVAL|$NM|$(grep -aE '2way|10way|^CD	|^EMD	|^FPD	' $FE/out/$NM/values.txt 2>/dev/null | tr -s ' \t\n' ' ')|$(ts)"; }

# ③ ~ ⑤ AP 생성 → (AP 12방위 렌더 CPU ‖ APAC 생성 GPU) → AP 후처리 · 평가 → APAC 후처리 · 평가
gen ap
[ "$(ls $A/gen/ap/*/*.glb 2>/dev/null | wc -l)" = 104 ] || { echo "AP 생성 실패 — 멈춤"; exit 1; }
yrender ap & RP=$!
gen apac; wait $RP
[ "$(ls $A/gen/apac/*/*.glb 2>/dev/null | wc -l)" = 220 ] || echo "APAC 생성 $(ls $A/gen/apac/*/*.glb 2>/dev/null | wc -l) / 220 — AP만 이어감"
yawsel ap; [ -f $A/yaw/ap/yawsel.json ] && { bright ap 2>&1 | grep -aE "^(R0|IT|KB)"; evalx ap; }
if [ "$(ls $A/gen/apac/*/*.glb 2>/dev/null | wc -l)" = 220 ]; then
  yrender apac; yawsel apac; [ -f $A/yaw/apac/yawsel.json ] && { bright apac 2>&1 | grep -aE "^(R0|IT|KB)"; evalx apac; }
fi
echo "=== A28NS_END $(ts)"
