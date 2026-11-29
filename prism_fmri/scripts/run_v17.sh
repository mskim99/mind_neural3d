#!/bin/bash
# V-17 (11-30, Pro6000 GPU 1, 학습 없음): 5090의 H3 읽기(7명 공유) 예측값으로 조향 생성 — V-13 ② V 384 릿지 조향과 비교, 피험자 1 · 2 · 3
#  예측값: data/v17/h3_pred_s0N.json (5090 커밋, git pull로 받음) → v17_steer.py (V-13과 같은 표준화 z = (ŝ − μ_OOF) / σ_OOF, α = 0.5 × clip(z, ±2), 쌍1 문장)
#  기존 Ours · 방향 보정(yawsel) · 기준 문장 · 형상 토큰 = V-13이 만든 것 재사용 (없으면 생길 때까지 기다림 — V-13과 겹쳐 띄워도 됨)
#  조향 생성 → 회전 → 진단 렌더 → 반응 · 질감 표(h3만, ① · ② · ③은 V-13 표를 씀) → 묶음 → 8지표(확인용, 형상은 같음)
# 필요 용량 (V-13 실측 기준 추정): 조향 세트마다 약 0.46 GB × 3 = 1.4 GB + 8지표 출력
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_v17.sh > /home/oem/jhj/MinD-3D++/logs/v17.log 2>&1 < /dev/null & disown
GPU=1 source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/common.sh" || exit 1
GPU=1; export CUDA_VISIBLE_DEVICES=1; PY=$W/venv/bin/python; SS=${SS:-"1 2 3"}
H=$W/prism_v17; H13=$W/prism_v13; mkdir -p $H
FE2=$W/fair_eval_ref; export FE_PY=$PY FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender FE_WORKERS=8 FE_THREADS=8 TORCH_HOME=$W/cache/torch
TM=microsoft/TRELLIS-text-base
trel() { (cd $MG && source $MG/mg_guard.sh >/dev/null && export HF_HUB_OFFLINE=1 && python $PR/trellis_tools.py "$@"); }
diag() { (cd $MG && source $MG/mg_guard.sh >/dev/null && python $PR/v8_diag_render.py --glb $1 --out $2) 2>&1 | grep -E "DONE|Error"; }
freewait() { until [ "$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
cnt() { ls $1/*/*.glb 2>/dev/null | wc -l; }
B_() { echo $W/prism_branch/subs/fullausvp/sub-000$1_keep; }; Y_() { echo $W/prism_yaw/br_fullausvp_s$1; }
for k in $SS; do f=$PR/data/v17/h3_pred_s0$k.json; [ -f $f ] || { echo "없음 $f (git pull 먼저)"; exit 1; }; done
for f in $PR/v17_steer.py $DR/annotations/core_test_list.txt $FE2/run_eval.sh; do [ -f $f ] || { echo "없음 $f"; exit 1; }; done
echo "=== V-17 시작 $(date +%H:%M:%S) | 피험자 $SS | 코드 $(cd $PR/.. && git log -1 --format=%h) | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음 ("$5")"}')"
# 조향 값 (기존 Ours 추론의 prompt_text.json 필요 — V-13 기존 Ours가 만듦)
for k in $SS; do
  s=s0$k; P0=$(B_ $k)/prompt_text.json
  until [ -f $P0 ]; do sleep 60; done
  $PY -I $PR/v17_steer.py --pred $PR/data/v17/h3_pred_$s.json --base_prompt $P0 --test_list $DR/annotations/core_test_list.txt --out $H/steer_h3_$s.json || { echo "조향 값 실패 $s"; exit 1; }
done
echo "STAGE|조향 값 끝|$(date +%H:%M:%S)"
# 조향 생성 3벌 → 회전 → 진단 렌더
for k in $SS; do
  s=s0$k; O=$H/$s; TOK=$(B_ $k)/tokens; P0=$(B_ $k)/prompt_text.json; SEL=$(Y_ $k)/yawsel.json; mkdir -p $O/h3 $O/diag $O/react
  until [ -d $TOK ]; do sleep 60; done
  wait_gpu_free v17_h3_$s; freewait 19000
  echo "=== h3_$s 생성 시작 $(date +%H:%M:%S)"
  [ $(cnt $O/h3/glb) -ge 104 ] || trel gen --pred $TOK --slat_text $P0 --slat_steer $H/steer_h3_$s.json --text_model $TM --out $O/h3/glb | grep -E "GEN_DONE|Error|조향|없음"
  until [ -f $SEL ]; do sleep 60; done
  $PY $PR/yaw_apply.py --glb $O/h3/glb --sel $SEL --out $O/h3/yawg | grep -o "YAWAPPLY_DONE [0-9]*개"
  [ $(ls $O/diag/h3_$s 2>/dev/null | wc -l) -ge 104 ] || diag $O/h3/yawg $O/diag/h3_$s
  $PY -I $PR/v8_react_feat.py --diag $O/diag --sets h3_$s --out $O/react | grep REACT
  $PY -I $PR/v10_render_tex.py --diag $O/diag --sets h3_$s --out $O/react | grep TEX
  echo "STEER|h3_$s|GLB $(cnt $O/h3/glb)|진단 $(ls $O/diag/h3_$s 2>/dev/null | wc -l)|$(date +%H:%M:%S)"
done
cd $W && tar cf $H/v17_pack.tar prism_v17/steer_h3_*.json prism_v17/s0*/react
tar cf $H/v17_diag.tar -C $W $(cd $W && ls -d prism_v17/s0*/diag/*)
echo "DIAG_READY|$(date +%H:%M:%S) | $(ls -la $H/v17_pack.tar $H/v17_diag.tar | awk '{print $5" "$9}' | tr '\n' ' ')"
# 8지표 (확인용) — H3 조향 세트만
for k in $SS; do
  s=s0$k; E=yaw_v17_h3_$s; wait_gpu_free v17_eval_$s
  [ -f $FE2/out/$E/values.txt ] || bash $FE2/run_eval.sh $E $H/$s/h3/yawg glb 1 > $W/logs/eval_$E.log 2>&1
  echo "CV|h3_$s | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $FE2/out/$E/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
done
cd $W && tar rf $H/v17_pack.tar $(ls fair_eval_ref/out/yaw_v17_h3_s0[123]/values.txt 2>/dev/null)
echo "=== V17_DONE $(date +%H:%M:%S) | $(ls -la $H/v17_pack.tar $H/v17_diag.tar | awk '{print $5" "$9}' | tr '\n' ' ') | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음"}')"
