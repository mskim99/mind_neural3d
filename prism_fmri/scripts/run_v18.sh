#!/bin/bash
# V-18 본 생성 (11-30, Pro6000 GPU 1, 학습 없음 · fMRI 안 씀): 정답 값 조향 — ① 지금 방식(c1) · ③ 두 갈래(c3) · ④ 대역 갈래(c4) × 피험자 1 · 2 · 3, ② 최적 세기 재료(a_m1 · a_m05 · a_p05 · a_p1) × 1번만 (맨 마지막)
#  쓸 후보는 파일럿 판정(로컬 v18_pilot_an.py) → USE 환경 변수로 (예: USE="pc2=pc2_a,low=,mid=mid_b,high=high_a" — 빈 갈래는 뺌), 갈래가 하나도 없으면 그 세트는 건너뜀
#  형상 · seed · 기준 문장 · 방향 보정 = V-13 기존 Ours 재사용 → 세트마다 생성 → 회전(yawsel) → 진단 렌더 → 반응 · 질감 표 → 묶음 → 8지표(1번 c1 · c3 · c4만, 확인용)
#  실행 순서(인계): 피험자마다 c1 → c4 → c3, 다 끝나면 1번 ② 네 세트
# 필요 용량 (V-13 실측 기준 추정): 세트마다 약 0.46 GB × 13 = 6 GB + 8지표 3세트
# 사용: USE="…" nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_v18.sh > /home/oem/jhj/MinD-3D++/logs/v18.log 2>&1 < /dev/null & disown
GPU=1 source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/common.sh" || exit 1
GPU=1; export CUDA_VISIBLE_DEVICES=1; PY=$W/venv/bin/python; SS=${SS:-"1 2 3"}; USE=${USE:?USE 필요 (파일럿 판정)}
H=$W/prism_v18; mkdir -p $H
FE2=$W/fair_eval_ref; export FE_PY=$PY FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender FE_WORKERS=8 FE_THREADS=8 TORCH_HOME=$W/cache/torch
TM=microsoft/TRELLIS-text-base
trel() { (cd $MG && source $MG/mg_guard.sh >/dev/null && export HF_HUB_OFFLINE=1 && python $PR/trellis_tools.py "$@"); }
diag() { (cd $MG && source $MG/mg_guard.sh >/dev/null && python $PR/v8_diag_render.py --glb $1 --out $2) 2>&1 | grep -E "DONE|Error"; }
freewait() { until [ "$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
cnt() { ls $1/*/*.glb 2>/dev/null | wc -l; }
B_() { echo $W/prism_branch/subs/fullausvp/sub-000$1_keep; }; Y_() { echo $W/prism_yaw/br_fullausvp_s$1; }
for k in $SS; do for f in $(B_ $k)/prompt_text.json $(Y_ $k)/yawsel.json; do [ -f $f ] || { echo "없음 $f"; exit 1; }; done; done
for f in $PR/v18_steer.py $PR/data/v18/targets.json $PR/data/v18/cands.json $DR/annotations/core_test_list.txt $FE2/run_eval.sh; do [ -f $f ] || { echo "없음 $f"; exit 1; }; done
echo "=== V-18 시작 $(date +%H:%M:%S) | 피험자 $SS | USE $USE | 코드 $(cd $PR/.. && git log -1 --format=%h) | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음 ("$5")"}')"
SETS="c1 c4 c3"; [[ "$USE" =~ pc2=[a-z] ]] || SETS="c1 c4"; [[ "$USE" =~ (low|mid|high)=[a-z] ]] || SETS=$(echo $SETS | sed 's/c4//')
one() {   # one <k> <세트>
  local k=$1 n=$2 s=s0$1 O=$H/s0$1; local TOK=$(B_ $k)/tokens P0=$(B_ $k)/prompt_text.json SEL=$(Y_ $k)/yawsel.json; mkdir -p $O/$n $O/diag $O/react
  [ -f $O/runs_$n.json ] || $PY -I $PR/v18_steer.py --mode main --sets $n --use "$USE" --targets $PR/data/v18/targets.json --cands $PR/data/v18/cands.json \
      --base_prompt $P0 --test_list $DR/annotations/core_test_list.txt --out $O/runs_$n.json | grep V18_STEER
  wait_gpu_free v18_${n}_$s; freewait 19000
  echo "=== ${n}_$s 생성 시작 $(date +%H:%M:%S)"
  [ $(cnt $O/$n/glb/$n) -ge 104 ] || trel gen --pred $TOK --slat_text $P0 --steer_runs $O/runs_$n.json --text_model $TM --out $O/$n/glb | grep -E "GEN_DONE|Error|없음|Traceback"
  $PY $PR/yaw_apply.py --glb $O/$n/glb/$n --sel $SEL --out $O/$n/yawg | grep -o "YAWAPPLY_DONE [0-9]*개"
  [ $(ls $O/diag/${n}_$s 2>/dev/null | wc -l) -ge 104 ] || diag $O/$n/yawg $O/diag/${n}_$s
  $PY -I $PR/v8_react_feat.py --diag $O/diag --sets ${n}_$s --out $O/react | grep REACT
  $PY -I $PR/v10_render_tex.py --diag $O/diag --sets ${n}_$s --out $O/react | grep TEX
  echo "STEER|${n}_$s|GLB $(cnt $O/$n/glb/$n)|진단 $(ls $O/diag/${n}_$s 2>/dev/null | wc -l)|$(date +%H:%M:%S)"
}
for k in $SS; do for n in $SETS; do one $k $n; done; done
cd $W && tar cf $H/v18_pack.tar $(cd $W && ls -d prism_v18/s0*/runs_*.json prism_v18/s0*/react)
tar cf $H/v18_diag.tar -C $W $(cd $W && ls -d prism_v18/s0*/diag/*)
echo "DIAG_READY|①③④|$(date +%H:%M:%S) | $(ls -la $H/v18_pack.tar $H/v18_diag.tar | awk '{print $5" "$9}' | tr '\n' ' ')"
# ② 최적 세기 재료 (1번만, 맨 마지막)
if [[ " $SS " == *" 1 "* ]]; then for n in a_m1 a_m05 a_p05 a_p1; do one 1 $n; done; fi
cd $W && tar cf $H/v18_pack2.tar $(cd $W && ls -d prism_v18/s01/runs_a_*.json prism_v18/s01/react/*_a_* 2>/dev/null)
tar cf $H/v18_diag2.tar -C $W $(cd $W && ls -d prism_v18/s01/diag/a_* 2>/dev/null)
echo "DIAG_READY|②|$(date +%H:%M:%S) | $(ls -la $H/v18_pack2.tar $H/v18_diag2.tar | awk '{print $5" "$9}' | tr '\n' ' ')"
# 8지표 (확인용) — 1번 ① · ③ · ④
for n in $SETS; do E=yaw_v18_${n}_s01; wait_gpu_free v18_eval_$n
  [ -f $FE2/out/$E/values.txt ] || bash $FE2/run_eval.sh $E $H/s01/$n/yawg glb 1 > $W/logs/eval_$E.log 2>&1
  echo "CV|${n}_s01 | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $FE2/out/$E/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
done
cd $W && tar rf $H/v18_pack.tar $(ls fair_eval_ref/out/yaw_v18_*_s01/values.txt 2>/dev/null)
echo "=== V18_DONE $(date +%H:%M:%S) | $(ls -la $H/v18_*.tar | awk '{print $5" "$9}' | tr '\n' ' ') | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음"}')"
