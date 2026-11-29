#!/bin/bash
# V-13 (11-29, Pro6000 GPU 1, 학습 없음): Variational head 입력 ① V 384(Mixed Features [384:768]) 대 ② 고정 ViT 토큰 1024 — 표준화 조향 생성까지 비교, 피험자 1 · 2 · 3
#  ⓪ 기존 Ours(7명 모델 prism_full/ausvp, 조향 없음) 피험자 1 · 2 · 3 GLB가 이 서버에 없으면 먼저 만듦 (run_branch_subs.sh, 세트 br_fullausvp_s<N>, 방향 보정 + 8지표 포함 — V-10 6번과 같은 흐름)
#  읽기: v13_read.py (V-12와 같은 커널 릿지 · 5겹 CV λ · train out-of-fold μ σ 표준화) → steer_{v384,vit}_s0N.json (α = 0.5 × clip(z, ±2), 쌍1 문장)
#  조향 생성(형상 · seed · 기준 문장 = 기존 Ours와 같음) → 기존 Ours의 yawsel로 회전 → 진단 렌더 → 반응 · 질감 표 (base · v384 · vit)
#  8지표는 조향 세트에 안 돌림 (외형만 바뀜 — 인계 "하지 말 것")
# 필요 용량 (V-10 6번 실측 기준 추정): 조향 세트마다 약 0.46 GB × 6 = 2.8 GB + 기존 Ours가 없으면 피험자마다 약 0.9 GB × 3 = 2.7 GB
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_v13.sh > /home/oem/jhj/MinD-3D++/logs/v13.log 2>&1 < /dev/null & disown
GPU=1 source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/common.sh" || exit 1
GPU=1; export CUDA_VISIBLE_DEVICES=1; PY=$W/venv/bin/python; SC=$PR/scripts; SS=${SS:-"1 2 3"}
CK=$W/prism_full/ausvp/model_final.pt; H=$W/prism_v13; mkdir -p $H
FE2=$W/fair_eval_ref; export FE_PY=$PY FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender FE_WORKERS=8 FE_THREADS=8 TORCH_HOME=$W/cache/torch
TM=microsoft/TRELLIS-text-base
trel() { (cd $MG && source $MG/mg_guard.sh >/dev/null && export HF_HUB_OFFLINE=1 && python $PR/trellis_tools.py "$@"); }
diag() { (cd $MG && source $MG/mg_guard.sh >/dev/null && python $PR/v8_diag_render.py --glb $1 --out $2) 2>&1 | grep -E "DONE|Error"; }
freewait() { until [ "$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
cnt() { ls $1/*/*.glb 2>/dev/null | wc -l; }
B_() { echo $W/prism_branch/subs/fullausvp/sub-000$1_keep; }; Y_() { echo $W/prism_yaw/br_fullausvp_s$1; }
for f in $CK $W/prism_v9/v9_feat.npz $W/prism_v9/v5_feat.npz $FE2/run_eval.sh $PR/v13_read.py; do [ -f $f ] || { echo "없음 $f"; exit 1; }; done
echo "=== V-13 시작 $(date +%H:%M:%S) | 피험자 $SS | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음 ("$5")"}')"
# ⓪ 기존 Ours — 없는 피험자만 (뒤에서 돌게 두고 조향 쪽은 필요한 파일이 생기는 대로 진행)
NEED=""; for k in $SS; do [ -f $(Y_ $k)/yawsel.json ] && [ $(cnt $(Y_ $k)/glb) -ge 104 ] || NEED="$NEED $k"; done
echo "STAGE|기존 Ours 이미 있음: $(for k in $SS; do [[ " $NEED " == *" $k "* ]] || printf 's%s ' $k; done)| 새로 만듦:${NEED:- 없음}|$(date +%H:%M:%S)"
BASE=""; if [ -n "$NEED" ]; then
  wait_gpu_free v13_base
  NAME=fullausvp CK=$CK SS="${NEED# }" GENPAR=2 PAR=2 FE2=$FE2 FE_RUN=run_eval.sh GPU=1 bash $SC/run_branch_subs.sh > $W/logs/v13_base.log 2>&1 & BASE=$!
fi
# 읽기 (피험자마다 기존 Ours 추론이 만든 prompt_text.json이 필요 — 기준 문장 "a {예측 범주}")
for k in $SS; do
  s=s0$k; P0=$(B_ $k)/prompt_text.json
  until [ -f $P0 ]; do sleep 30; [ -n "$BASE" ] && [ ! -d /proc/$BASE ] && [ ! -f $P0 ] && { echo "기존 Ours $s 추론 실패 (logs/v13_base.log)"; exit 1; }; done
  wait_gpu_free v13_read_$s; freewait 12000
  [ -f $H/steer_vit_$s.json ] || (cd $W/run && $PY $PR/v13_read.py --repo $W/MinD-3D --data_root $DR --ckpt $CK --v9 $W/prism_v9/v9_feat.npz --v5 $W/prism_v9/v5_feat.npz \
      --sub sub-000$k --base_prompt $P0 --out $H) | grep -vE "^\s*$"
  [ -f $H/steer_vit_$s.json ] && [ -f $H/steer_v384_$s.json ] || { echo "읽기 실패 $s"; exit 1; }
  echo "STAGE|읽기 끝 $s|$(date +%H:%M:%S)"
done
# 조향 생성 6벌 → 회전 → 진단 렌더 (피험자 순서, 피험자 안에서 v384 → vit)
for k in $SS; do
  s=s0$k; O=$H/$s; TOK=$(B_ $k)/tokens; P0=$(B_ $k)/prompt_text.json; SEL=$(Y_ $k)/yawsel.json; mkdir -p $O/react $O/diag
  for n in v384 vit; do
    mkdir -p $O/$n; wait_gpu_free v13_${n}_$s; freewait 19000
    echo "=== ${n}_$s 생성 시작 $(date +%H:%M:%S)"
    [ $(cnt $O/$n/glb) -ge 104 ] || trel gen --pred $TOK --slat_text $P0 --slat_steer $H/steer_${n}_$s.json --text_model $TM --out $O/$n/glb | grep -E "GEN_DONE|Error|조향|없음"
    until [ -f $SEL ]; do sleep 60; [ -n "$BASE" ] && [ ! -d /proc/$BASE ] && [ ! -f $SEL ] && { echo "기존 Ours $s yawsel 없음 (logs/v13_base.log)"; exit 1; }; done
    $PY $PR/yaw_apply.py --glb $O/$n/glb --sel $SEL --out $O/$n/yawg | grep -o "YAWAPPLY_DONE [0-9]*개"
    [ $(ls $O/diag/${n}_$s 2>/dev/null | wc -l) -ge 104 ] || diag $O/$n/yawg $O/diag/${n}_$s
    echo "STEER|${n}_$s|GLB $(cnt $O/$n/glb)|진단 $(ls $O/diag/${n}_$s 2>/dev/null | wc -l)|$(date +%H:%M:%S)"
  done
done
# 기존 Ours 진단 렌더 + 반응 · 질감 표 (기존 Ours의 방향 보정된 GLB가 다 찰 때까지 기다림)
for k in $SS; do
  s=s0$k; O=$H/$s
  until [ $(cnt $(Y_ $k)/glb) -ge 104 ]; do sleep 60; [ -n "$BASE" ] && [ ! -d /proc/$BASE ] && [ $(cnt $(Y_ $k)/glb) -lt 104 ] && { echo "기존 Ours $s 방향 보정 GLB 모자람"; exit 1; }; done
  [ $(ls $O/diag/base_$s 2>/dev/null | wc -l) -ge 104 ] || diag $(Y_ $k)/glb $O/diag/base_$s
  $PY -I $PR/v8_react_feat.py --diag $O/diag --sets base_$s,v384_$s,vit_$s --out $O/react | grep REACT
  $PY -I $PR/v10_render_tex.py --diag $O/diag --sets base_$s,v384_$s,vit_$s --out $O/react | grep TEX
  echo "STAGE|표 끝 $s|$(date +%H:%M:%S)"
done
cd $W && tar cf $H/v13_pack.tar prism_v13/read_s0*.json prism_v13/read_s0*.npz prism_v13/steer_*.json prism_v13/s0*/react \
  $(for k in $SS; do echo prism_branch/subs/fullausvp/sub-000${k}_keep/prompt_text.json; done)
tar cf $H/v13_diag.tar -C $W $(cd $W && ls -d prism_v13/s0*/diag/*)
echo "DIAG_READY|$(date +%H:%M:%S) | $(ls -la $H/v13_pack.tar $H/v13_diag.tar | awk '{print $5" "$9}' | tr '\n' ' ')"
# 기존 Ours 8지표(새로 만든 피험자만)가 끝나면 값도 담음
[ -n "$BASE" ] && wait $BASE
cd $W && tar rf $H/v13_pack.tar $(ls fair_eval_ref/out/yaw_br_fullausvp_s[123]/values.txt 2>/dev/null)
echo "=== V13_DONE $(date +%H:%M:%S) | $(ls -la $H/v13_pack.tar $H/v13_diag.tar | awk '{print $5" "$9}' | tr '\n' ' ') | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음"}')"
