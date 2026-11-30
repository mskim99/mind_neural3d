#!/bin/bash
# F-4 (11-30, Pro6000 GPU 1, 총괄 인계 · 사용자 확인 16:46): F-3(ausvp_app_v384)에서 Shape Head 빼기 + Semantic attention pooling → 패치 평균, 7명 2만 스텝 → 피험자 1번 평가
#  비교 기준 = 같은 서버(Pro6000)에서 다시 잰 F-3 1번 (F-3 7명 모델은 5090에서 옮겨 옴: $W/prism_full/ausvp_app_v384_5090/model_final.pt)
#  사용: bash run_f4.sh train  → ① 짧은 확인 300 스텝(검증 물체 HOLD 8: NaN · L_var(vt) 0 · sem_pool 없음) ② 2만 스텝 7명(HOLD 0, 시드 1, F-3과 같은 옵션) ③ F-4 1번 평가
#        bash run_f4.sh f3     → F-3(5090 모델) 1번 평가 (학습과 겹쳐 돌려도 됨 — 생성은 gpu_heavy.lock으로 줄을 섬)
#  평가 (모델마다, 피험자 1번 test 104, F-3 5090 흐름과 같음): 추론 → "a {예측 범주}" GLB → 방향 보정 + 8지표(run_branch_subs.sh, 기준 번들 fair_eval_ref)
#        → 조향: 모델 안 Statistic Regressor 예측 → α(f1_steer_json.py) → 생성 → 같은 방향 보정 → 8지표 → 진단 렌더(조향 없음 · 있음) → 반응 · 질감 표 → 묶음 $W/prism_f4/f4_<이름>.tar
# 로그: nohup bash …/run_f4.sh train > $W/logs/f4_train.log 2>&1 < /dev/null & disown   /   … f3 > $W/logs/f4_f3eval.log
GPU=1 source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/common.sh" || exit 1
GPU=1; export CUDA_VISIBLE_DEVICES=1; PY=$W/venv/bin/python; SC=$PR/scripts; F=$W/prism_f4; mkdir -p $F
RUN=ausvp_app_v384_noshapehead_meanpool; CK4=$W/prism_full/$RUN/model_final.pt; CK3=$W/prism_full/ausvp_app_v384_5090/model_final.pt
FE2=$W/fair_eval_ref; export FE_PY=$PY FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender FE_WORKERS=8 FE_THREADS=8 TORCH_HOME=$W/cache/torch
TM=microsoft/TRELLIS-text-base
trel() { (cd $MG && source $MG/mg_guard.sh >/dev/null && export HF_HUB_OFFLINE=1 && python $PR/trellis_tools.py "$@"); }
for f in $TGT/app_target.npz $TGT/view_targets_shape.npz $FE2/run_eval.sh $PR/f1_steer_json.py; do [ -f $f ] || { echo "없음 $f"; exit 1; }; done
evalm() {   # evalm <이름> <체크포인트> [피험자 번호, 기본 1]: 조향 없음 · 있음 8지표 + 진단 렌더 + 묶음 (1번은 11-30 이름 그대로, 다른 피험자는 이름 뒤에 _s<번호>)
  local NM=$1 CK=$2 k=${3:-1}; local s=s0$k D=$W/prism_branch/subs/$1/sub-000${3:-1}_keep Y=$W/prism_yaw/br_${1}_s${3:-1} T=$1; [ $k = 1 ] || T=${NM}_s$k
  local O=$F/$T; mkdir -p $O/diag $O/react
  [ -f $CK ] || { echo "없음 $CK"; return 1; }
  echo "=== $T 조향 없음 (추론 · 생성 · 방향 보정 · 8지표) $(date +%H:%M:%S)"; wait_gpu_free f4_$T
  NAME=$NM CK=$CK SS=$k GENPAR=1 PAR=1 FE2=$FE2 FE_RUN=run_eval.sh GPU=1 bash $SC/run_branch_subs.sh > $W/logs/f4_subs_$T.log 2>&1
  grep -aE "^YV2\||BRANCH_SUBS_DONE|추론 실패|Error|Traceback" $W/logs/f4_subs_$T.log | tail -3
  [ -f $Y/yawsel.json ] || { echo "방향 보정 없음 $Y"; return 1; }
  echo "CV|${T}_ns | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $FE2/out/yaw_br_${NM}_s$k/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
  echo "=== $T 조향 생성 $(date +%H:%M:%S)"
  $PY $PR/f1_steer_json.py --comp $D/components.npz --base $D/prompt_text.json --out $O/steer.json
  wait_gpu_free f4_${T}_st
  [ $(ls $O/glb/*/*.glb 2>/dev/null | wc -l) -ge 104 ] || trel gen --pred $D/tokens --slat_text $D/prompt_text.json --slat_steer $O/steer.json --text_model $TM --out $O/glb | grep -aE "GEN_DONE|Error|없음|Traceback"
  $PY $PR/yaw_apply.py --glb $O/glb --sel $Y/yawsel.json --out $O/yawg | grep -o "YAWAPPLY_DONE [0-9]*개"
  local E=yaw_${NM}st_s$k; [ -f $FE2/out/$E/values.txt ] || bash $FE2/run_eval.sh $E $O/yawg glb 1 > $W/logs/eval_$E.log 2>&1
  echo "CV|${T}_st | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $FE2/out/$E/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
  for t in ns st; do g=$Y/glb; [ $t = st ] && g=$O/yawg
    [ $(ls $O/diag/${t}_$s 2>/dev/null | wc -l) -ge 104 ] || (cd $MG && source $MG/mg_guard.sh >/dev/null && python $PR/v8_diag_render.py --glb $g --out $O/diag/${t}_$s) 2>&1 | grep -E "Error"; done
  $PY -I $PR/v8_react_feat.py --diag $O/diag --sets ns_$s,st_$s --out $O/react | grep -c REACT
  $PY -I $PR/v10_render_tex.py --diag $O/diag --sets ns_$s,st_$s --out $O/react | grep -c TEX
  cp $D/components.npz $D/prompt_text.json $Y/yawsel.json $O/ 2>/dev/null; cp $FE2/out/yaw_br_${NM}_s$k/values.txt $O/values_ns.txt; cp $FE2/out/$E/values.txt $O/values_st.txt
  cd $W && tar cf $F/f4_$T.tar prism_f4/$T/{steer.json,components.npz,prompt_text.json,yawsel.json,values_ns.txt,values_st.txt,react,diag}
  echo "=== F4_EVAL_DONE|$T|$(date +%H:%M:%S) | $(ls -la $F/f4_$T.tar | awk '{print $5}') | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음"}')"
}
case "${1:?train 또는 f3 또는 sub}" in
sub)   # 11-30 21:02 총괄: 경계라 피험자 추가 평가 — bash run_f4.sh sub <번호> f3pro|f4 (학습 없음)
  case "${3:?f3pro 또는 f4}" in f3pro) C=$CK3;; f4) C=$CK4;; *) echo "모르는 모델 $3"; exit 1;; esac
  echo "=== F-4 피험자 $2 평가 시작 ($3) $(date +%H:%M:%S) | 코드 $(cd $PR/.. && git log -1 --format=%h) | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음 ("$5")"}')"
  evalm $3 $C ${2:?피험자 번호};;
f3)
  echo "=== F-4 · F-3 다시 재기 시작 $(date +%H:%M:%S) | 코드 $(cd $PR/.. && git log -1 --format=%h) | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음 ("$5")"}')"
  evalm f3pro $CK3;;
train)
  echo "=== F-4 학습 시작 $(date +%H:%M:%S) | $RUN | 코드 $(cd $PR/.. && git log -1 --format=%h) | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음 ("$5")"}')"
  cd $W/run; wait_gpu_free f4_train
  if [ ! -f $CK4 ]; then
    echo "=== 짧은 확인 300 스텝 $(date +%H:%M:%S)"
    POLITE=0 MAXJ=1 HOLD=8 OUT=$W/prism_f4chk LP=prism_f4chk STEPS=300 SAVE="" GPU=1 RUNS=$RUN bash $SC/run_branch.sh | grep -E "학습 시작|학습 끝|BRANCH_DONE"
    L=$W/prism_f4chk/$RUN/train_log.csv; head -1 $L | cut -c1-300; tail -1 $L | cut -c1-300
    grep -qi nan $L && { echo "NaN — 멈춤"; exit 1; }
    $PY -c "
import torch,sys; ck=torch.load('$W/prism_f4chk/$RUN/model_final.pt',map_location='cpu',weights_only=False); k=list(ck['model']); a=ck['args']
bad=[x for x in k if x.startswith(('sem_pool.','vhead.','aggregate.','scale.'))]
print('F4CHK var_heads',a['var_heads'],'sem_pool',a['sem_pool'],'| 남은 head · pool 키',len(bad)); sys.exit(1 if bad or a['var_heads']!='none' or a['sem_pool']!='mean' else 0)" || { echo "짧은 확인 실패 — 멈춤"; exit 1; }
    echo "=== 2만 스텝 7명 학습 $(date +%H:%M:%S)"
    POLITE=0 HOLD=0 OUT=$W/prism_full LP=prism_full STEPS=20000 SAVE=10000 GPU=1 RUNS=$RUN bash $SC/run_branch.sh | grep -E "학습 시작|학습 끝|BRANCH_DONE"
  fi
  [ -f $CK4 ] || { echo "학습 실패 (logs/prism_full_$RUN.log)"; exit 1; }
  evalm f4 $CK4;;
esac
echo "=== F4_DONE|$1 $2 $3|$(date +%H:%M:%S)"
