#!/bin/bash
# A32 ③ 관문 통과 후보 생성 · 평가 (총괄 인계 12-21 · 05:43 "통과 후보가 나오면 AP · APAC 생성 줄 뒤에 붙여")
#  통과 = P2(ViT 인코더 출력 자리: 새 피험자 평가 입력 평균 빼고 피험자 1 train 평균 더함 → 다른 학습 피험자로 맞춘 정렬 사상), 범주 정확도 8명 중 6명 · 묶음 +0.043 [+0.012, +0.073]
#  바탕 = prism_a28/vit_7000 인코더 + LoRA, 생성 설정은 run_a28ns.sh와 같음 (시드 42, 문장 = 예측 범주, A14 FiLM s_A 8, 외형 값 = 보정된 Mixed 릿지, 평가 입력 전체로 표준화)
#  세트: ap_P2 · apac_P2 → 피험자 2 · 3 · 5 · 6 · 7 · 8 끔 · P2. 끔 재료 = infer_prism --fmri_sub (run_a28ns.sh와 같음), AP · APAC 끔 = A28_ap_s1only · A28_apac_s1only
#  생성(GPU)은 한 줄로, 후처리 · 평가는 다른 줄로(앞 세트 생성 끝나면) — A28 AP · APAC 생성(run_a28ns.sh)이 끝난 뒤 시작
SD=$(cd "$(dirname "$0")/.." && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
M=$W/prism_a28/vit_7000; A=$W/prism_a32/gen; mkdir -p $A/logs $A/q
TR=$MG/repo/third_party/TRELLIS; TM=microsoft/TRELLIS-text-base; PY=$W/venv/bin/python; DR=$W/data/fMRI-Shape; K=$PR/a12_glbk.py; MAXIT=${MAXIT:-3}
FILM=$W/prism_a14/s1/rd_true_l1/film_best.pt; CK=$M/enc/model_final.pt; FT=$M/ft/ft_best.pt; NSL=$W/prism_a28/ns7000/logs/run.log
CPU="taskset -c 6-11,18-23 nice -n 10 ionice -c2 -n7"
F=/home/oem/jhj/fair_eval; export FE=$F/fair_eval FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
SHAPE=$W/mind_neural3d/prism_fmri/scripts/shape_eval_list.sh
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
ts() { date '+%m-%d %H:%M:%S'; }
TEST=$DR/annotations/core_test_list.txt; APACL=$DR/annotations/apac_sub0011_list.txt
[ "$(md5sum < $FILM | cut -c1-8)" = 3446003e ] || { echo "FiLM md5 다름 — 멈춤"; exit 1; }
T=$($PY -c "import json, numpy as np; print(round(float(np.mean(list(json.load(open('$W/prism_a12/k/bright_gt130.json')).values()))), 3))")
echo "=== A32GEN 시작 $(ts) | 코드 $(cat $W/prism_a32/code_gen/COMMIT 2>/dev/null) | 인코더 $(md5sum < $CK | cut -c1-8) · LoRA $(md5sum < $FT | cut -c1-8) | 밝기 목표 $T"
# ① 재료: P2 (a32_diag --dump P2, 8단위) · 피험자 2 ~ 8 끔 (infer_prism --fmri_sub + Mixed 릿지 --eval_sub)
D2=$W/prism_a32/diag_vit/dump_P2
[ -f $D2/s8/a.json ] || (cd $W/MinD-3D && $CPU $PY $PR/a32_diag.py --repo $W/MinD-3D --data_root $DR --ckpt $CK --prism $PR --app_npz $W/prism_a9/app_target_global.npz \
  --tgt $W/data/shape_targets --level vit --dump P2 --out $W/prism_a32/diag_vit 2>&1 | grep -aE "DUMP|Error|Traceback")
for u in ap apac s2 s3 s5 s6 s7 s8; do [ -f $D2/$u/prompt_text.json ] || $CPU $PY $PR/text_prompts.py --comp $D2/$u/components.npz --out $D2/$u/prompt_text.json; done
OFF=$W/prism_a32/off
for n in 2 3 5 6 7 8; do s=sub-000$n; D=$OFF/tok/${s}_as01_keep
  [ "$(ls $D/tokens 2>/dev/null | wc -l)" = 104 ] || (cd $W/MinD-3D && $CPU $PY $PR/infer_prism.py --repo $W/MinD-3D --data_root $DR --ckpt $CK --out $OFF/tok --subs sub-0001 --fmri_sub $s --list $TEST 2>&1 | grep -aE "범주 정확도|Error|Traceback")
  [ -f $D/prompt_text.json ] || $CPU $PY $PR/text_prompts.py --comp $D/components.npz --out $D/prompt_text.json > /dev/null
  [ -f $OFF/a_mixed_s$n.json ] || (cd $W/MinD-3D && $CPU $PY $PR/a28_ridge.py --repo $W/MinD-3D --data_root $DR --ckpt $CK --prism $PR --app_npz $W/prism_a9/app_target_global.npz \
      --out $OFF --feat mixed --eval_sub $s --eval_list $TEST --name a_mixed_s$n 2>&1 | grep -aE "A28_RIDGE|Error|Traceback")
done
# 세트 표: 이름 | 토큰 폴더 | 문장 | a | 물체 수 | 목록 | 평가(full = 8지표 · shape = 형태만)
SETS=("ap_P2|$D2/ap/tokens|$D2/ap/prompt_text.json|$D2/ap/a.json|104|$TEST|full" "apac_P2|$D2/apac/tokens|$D2/apac/prompt_text.json|$D2/apac/a.json|220|$APACL|shape")
for n in 2 3 5 6 7 8; do D=$OFF/tok/sub-000${n}_as01_keep
  SETS+=("s${n}_off|$D/tokens|$D/prompt_text.json|$OFF/a_mixed_s$n.json|104|$TEST|full" "s${n}_P2|$D2/s$n/tokens|$D2/s$n/prompt_text.json|$D2/s$n/a.json|104|$TEST|full"); done
echo "SETS|$(for x in "${SETS[@]}"; do echo -n "${x%%|*} "; done)"

post() {   # 후처리 · 평가 줄: 생성 끝난 세트를 순서대로 (A28 AP · APAC 후처리가 끝난 뒤)
  until grep -aq 'A28NS_END' $NSL; do sleep 120; done; echo "POST|A28NS 끝 확인 $(ts)"
  for x in "${SETS[@]}"; do IFS='|' read nm tok pr ax N L ev <<< "$x"
    until [ -f $A/q/$nm.gen ] || [ -f $A/q/$nm.fail ]; do sleep 60; done; [ -f $A/q/$nm.fail ] && continue
    O=$A/$nm/glb Y=$A/$nm/yaw B=$A/$nm/pp; mkdir -p $Y $B/k $B/in $B/logs; ls $O/*/*.glb > $Y/list.txt
    for try in 1 2; do [ $(ls $Y/render/*/11.png 2>/dev/null | wc -l) -ge $N ] && break
      $CPU $FE_BLENDER -b -t 6 -P $FE/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
        --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 > $A/logs/yawrender_$nm.log 2>&1; done
    [ -f $Y/yawsel.json ] || { wait_gpu_free a32_yaw; mgpy $PR/trellis_tools.py yawsel --trellis_repo $TR --frames $Y/render --pred $tok --out $Y --nview 12 2>&1 | grep -aE "YAWSEL_DONE|Error|없음"; }
    [ -f $Y/yawsel.json ] || { echo "POST|$nm|yawsel 없음 — 건너뜀|$(ts)"; continue; }
    YS=$Y/yawsel.json G0=$O
    rend() { local g=$1 n=$2; $CPU $PY $PR/yaw_apply.py --glb $g --sel $YS --out $B/yaw_$n > /dev/null; ls $B/yaw_$n/*/*.glb > $B/in/list_$n.txt
      for try in 1 2 3; do [ $(ls $B/r0_$n/*/0.png 2>/dev/null | wc -l) -ge $N ] && break
        $CPU $FE_BLENDER -b -t 6 -P $FE/scripts/render.py -- --list $B/in/list_$n.txt --out_root $B/r0_$n --res 1024 --light 8000 --camera_dist 1.5 --fov 56 --views 0:30 --metallic0 > $B/logs/r0_$n.log 2>&1; done
      $PY $K bright --dir $B/r0_$n --out $B/k/bright_$n.json; }
    stat() { $PY -c "import json, numpy as np; b=np.array(list(json.load(open('$1')).values())); print(f'IT|$nm|$2|밝기 평균 {b.mean():.1f} · 목표 ±3 안 {int((abs(b - $T) < 3).sum())} / {len(b)} · 못 미친 물체 {int((b < $T - 3).sum())}')"; }
    rend $G0 b0; stat $B/k/bright_b0.json 0; KIN=""; BIN=$B/k/bright_b0.json; LAST=""
    for it in $(seq 1 $MAXIT); do
      $PY $K k --glb_in $G0 --bright $BIN ${KIN:+--kin $KIN} --target $T --gamma 2.2 --kmax 6 --tol 3 --out $B/k/kb$it.json > /dev/null
      if [ -n "$KIN" ] && $PY -c "import json, sys; a=json.load(open('$KIN')); b=json.load(open('$B/k/kb$it.json')); sys.exit(0 if all(abs(a[u]['k'] - b[u]['k']) < 1e-9 for u in b) else 1)"; then break; fi
      $CPU $PY $K scale --glb_in $G0 --glb_out $B/glbb$it --kjson $B/k/kb$it.json > /dev/null
      rend $B/glbb$it nb$it; KIN=$B/k/kb$it.json; BIN=$B/k/bright_nb$it.json; LAST=$it; stat $BIN $it
      $PY -c "import json, numpy as np, sys; b=np.array(list(json.load(open('$BIN')).values())); sys.exit(0 if (abs(b - $T) < 3).all() else 1)" && break
    done; echo $LAST > $B/LAST; GL=$B/glbb$LAST; NM=A32_$nm
    if [ $ev = full ]; then wait_gpu_free a32_eval; GLB=$GL TOK=x NAME=$NM OUT=$B/eval YS=$YS EVAL_GPU=0 bash $SD/base/base_eval.sh > $B/logs/eval.log 2>&1
    else $CPU $PY $PR/yaw_apply.py --glb $GL --sel $YS --out $B/yawg > /dev/null; $CPU bash $SHAPE $NM $B/yawg $L | tail -1; fi
    echo "EVAL|$NM|$(grep -aE '2way|10way|^CD	|^EMD	|^FPD	' $FE/out/$NM/values.txt 2>/dev/null | tr -s ' \t\n' ' ')|$(ts)"; touch $A/q/$nm.done
  done; echo "POST_END $(ts)"; }
post > $A/logs/post.log 2>&1 &
# ② 생성 줄: A28 APAC 생성이 끝난 뒤
until grep -aq '^GEN|apac' $NSL || grep -aq 'A28NS_END\|멈춤' $NSL; do sleep 60; done; echo "GENQ|A28 APAC 생성 끝 확인 $(ts)"
for x in "${SETS[@]}"; do IFS='|' read nm tok pr ax N L ev <<< "$x"; O=$A/$nm/glb
  for try in 1 2 3; do [ "$(ls $O/*/*.glb 2>/dev/null | wc -l)" = $N ] && break; wait_gpu_free a32_gen
    mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $tok --slat_text $pr --text_model $TM --seed 42 --ss_ft $FT \
      --a14_film $FILM --a14_a $ax --a14_sA 8 --out $O > $A/logs/gen_$nm.log 2>&1; done
  c=$(ls $O/*/*.glb 2>/dev/null | wc -l); echo "GEN|$nm|$c / $N|$(ts)"; [ $c = $N ] && touch $A/q/$nm.gen || touch $A/q/$nm.fail
done
echo "=== A32GEN_GEN_END $(ts)"; wait; echo "=== A32GEN_END $(ts)"
