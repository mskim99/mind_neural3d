#!/bin/bash
# S-3 (12-01, Pro6000 GPU 1, 총괄 인계 · 사용자 확인 16:19): 구조도 그대로 — S-2(Shape Head 없음 · Semantic 블록 × 2 · patch 토큰 없음) + SV Encoder 켬 + Perceptive Bank(P-5 값: --bank 1 --bank_c 32 --bank_lam 0.9, 온도 없음)
#  Bank는 기준 객체 = train 전부라 짧은 확인도 holdout 0. S-2와 같은 GPU에서 나란히 (S-2 끊지 않음)
#  ① 짧은 확인 300 스텝 ② 7명 2만 스텝 ③ 1 · 6번 평가 → S3_16_DONE ④ 나머지 5명 + AP · APAC → $W/prism_s3/, 비교 기준 = 같은 Pro6000의 S-2
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_s3.sh > /home/oem/jhj/MinD-3D++/logs/s3.log 2>&1 < /dev/null & disown
GPU=1 source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/common.sh" || exit 1
GPU=1; export CUDA_VISIBLE_DEVICES=1; PY=$W/venv/bin/python; SC=$PR/scripts; F=$W/prism_s3; mkdir -p $F
RUN=aup_app_v384_noshapehead_semblock_nopatch_bank; CK=$W/prism_full/$RUN/model_final.pt; NM=s3
FE2=$W/fair_eval_ref; FEA=$W/fair_eval_ref_apac; export FE_PY=$PY FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender FE_WORKERS=8 FE_THREADS=8 TORCH_HOME=$W/cache/torch
TM=microsoft/TRELLIS-text-base
trel() { (cd $MG && source $MG/mg_guard.sh >/dev/null && export HF_HUB_OFFLINE=1 && python $PR/trellis_tools.py "$@"); }
cnt() { ls $1/*/*.glb 2>/dev/null | wc -l; }
for f in $TGT/app_target.npz $TGT/view_targets_shape.npz $FE2/run_eval.sh $FEA/run_eval.sh $PR/f1_steer_json.py $DR/annotations/apac_sub0011_list.txt; do [ -f $f ] || { echo "없음 $f"; exit 1; }; done
echo "=== S-3 시작 $(date +%H:%M:%S) | $RUN | 코드 $(cd $PR/.. && git log -1 --format=%h) | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음 ("$5")"}')"
wait_gpu_free s3_train
cd $W/run
if [ ! -f $CK ]; then
  echo "=== 짧은 확인 300 스텝 $(date +%H:%M:%S)"
  POLITE=0 MAXJ=1 HOLD=0 OUT=$W/prism_s3chk LP=prism_s3chk STEPS=300 SAVE="" GPU=1 RUNS=$RUN bash $SC/run_branch.sh | grep -E "학습 시작|학습 끝|BRANCH_DONE"
  L=$W/prism_s3chk/$RUN/train_log.csv; tail -1 $L | cut -c1-300
  grep -qi nan $L && { echo "NaN — 멈춤"; exit 1; }
  $PY -c "
import torch,sys; ck=torch.load('$W/prism_s3chk/$RUN/model_final.pt',map_location='cpu',weights_only=False); k=list(ck['model']); a=ck['args']
nb=sum(1 for x in k if x.startswith('sem_blk.')); bad=[x for x in k if x.startswith(('vhead.','aggregate.','scale.'))]; sp=sum(1 for x in k if x.startswith('sem_pool.')); vt=[x for x in k if x.startswith(('var_tok.','var_pos')) or '.ca_v.' in x]; sv=sum(1 for x in k if x.startswith('shared.')); bk=sum(1 for x in k if x.startswith(('bank_h','bank_lin')))
print('S3CHK var_heads',a['var_heads'],'sem_block',a['sem_block'],'sem_pool',a['sem_pool'],'| 블록 키',nb,'· attention pooling 키',sp,'· Shape Head 키',len(bad),'· V patch · ca_v 키',len(vt),'· SV Encoder 키',sv,'· Bank 키',bk,'| bank',a['bank'],a['bank_c'],a['bank_lam'])
sys.exit(1 if bad or vt or sv==0 or bk==0 or a['bank']!=1 or nb==0 or sp==0 or a['var_heads']!='none' or a['sem_block']!=2 else 0)" || { echo "짧은 확인 실패 — 멈춤"; exit 1; }
  echo "=== 2만 스텝 7명 학습 $(date +%H:%M:%S)"
  POLITE=0 HOLD=0 OUT=$W/prism_full LP=prism_full STEPS=20000 SAVE=10000 GPU=1 RUNS=$RUN bash $SC/run_branch.sh | grep -E "학습 시작|학습 끝|BRANCH_DONE"
fi
[ -f $CK ] || { echo "학습 실패 (logs/prism_full_$RUN.log)"; exit 1; }
evals() {   # evals <번호>: 한 명 조향 없음 · 있음 8지표 + 진단 렌더 + 묶음 (run_f4.sh evalm과 같은 흐름)
  local k=$1 s=s0$1; local D=$W/prism_branch/subs/$NM/sub-000${1}_keep Y=$W/prism_yaw/br_${NM}_s$1 O=$F/s$1; mkdir -p $O/diag $O/react
  echo "=== $s 조향 없음 (추론 · 생성 · 방향 보정 · 8지표) $(date +%H:%M:%S)"; wait_gpu_free s3_$s
  NAME=$NM CK=$CK SS=$k GENPAR=1 PAR=1 FE2=$FE2 FE_RUN=run_eval.sh GPU=1 bash $SC/run_branch_subs.sh > $W/logs/s3_subs_$s.log 2>&1
  [ -f $Y/yawsel.json ] || { echo "방향 보정 없음 $Y ($s)"; return 1; }
  echo "CV|${s}_ns | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $FE2/out/yaw_br_${NM}_s$k/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
  $PY $PR/f1_steer_json.py --comp $D/components.npz --base $D/prompt_text.json --out $O/steer.json
  wait_gpu_free s3_${s}_st
  [ $(cnt $O/glb) -ge 104 ] || trel gen --pred $D/tokens --slat_text $D/prompt_text.json --slat_steer $O/steer.json --text_model $TM --out $O/glb | grep -aE "GEN_DONE|Error|없음|Traceback"
  $PY $PR/yaw_apply.py --glb $O/glb --sel $Y/yawsel.json --out $O/yawg | grep -o "YAWAPPLY_DONE [0-9]*개"
  local E=yaw_${NM}st_s$k; [ -f $FE2/out/$E/values.txt ] || bash $FE2/run_eval.sh $E $O/yawg glb 1 > $W/logs/eval_$E.log 2>&1
  echo "CV|${s}_st | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $FE2/out/$E/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
  for t in ns st; do g=$Y/glb; [ $t = st ] && g=$O/yawg
    [ $(ls $O/diag/${t}_$s 2>/dev/null | wc -l) -ge 104 ] || (cd $MG && source $MG/mg_guard.sh >/dev/null && python $PR/v8_diag_render.py --glb $g --out $O/diag/${t}_$s) 2>&1 | grep -E "Error"; done
  $PY -I $PR/v8_react_feat.py --diag $O/diag --sets ns_$s,st_$s --out $O/react | grep -c REACT
  $PY -I $PR/v10_render_tex.py --diag $O/diag --sets ns_$s,st_$s --out $O/react | grep -c TEX
  cp $D/components.npz $D/prompt_text.json $Y/yawsel.json $O/ 2>/dev/null; cp $FE2/out/yaw_br_${NM}_s$k/values.txt $O/values_ns.txt; cp $FE2/out/$E/values.txt $O/values_st.txt
  (cd $W && tar cf $F/s3_$s.tar prism_s3/s$k/{steer.json,components.npz,prompt_text.json,yawsel.json,values_ns.txt,values_st.txt,react,diag})
  echo "=== S3_EVAL_DONE|$s|$(date +%H:%M:%S) | $(ls -la $F/s3_$s.tar | awk '{print $5}') | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음"}')"
}
apac() {   # AP · APAC (run_p5_eval.sh와 같은 절차)
  local I=$F/apac; mkdir -p $I; cd $W/run
  for X in AP APAC; do
    local S=$([ $X = AP ] && echo sub-0009 || echo sub-0011) L=$([ $X = AP ] && echo $DR/annotations/core_test_list.txt || echo $DR/annotations/apac_sub0011_list.txt) N=$([ $X = AP ] && echo 104 || echo 220)
    local d=$I/${S}_as01_keep
    [ -f $d/components.npz ] || $PY $PR/infer_prism.py --repo $W/MinD-3D --data_root $DR --ckpt $CK --out $I --subs sub-0001 --fmri_sub $S --list $L --perceptive keep 2>&1 | grep -aE "범주|Error|Traceback"
    $PY $PR/text_prompts.py --comp $d/components.npz --out $I/prompt_$X.json > /dev/null
    wait_gpu_free s3_$X; [ $(cnt $d/glb) -ge $N ] || trel gen --pred $d/tokens --slat_text $I/prompt_$X.json --text_model $TM --out $d/glb 2>&1 | grep -aE "GEN_DONE|Error|없음"
    echo "GLB|s3_$X|$(cnt $d/glb)/$N|$(date +%H:%M:%S)"
  done
  SETS="s3_AP:$I/sub-0009_as01_keep/glb:$I/sub-0009_as01_keep/tokens:shape:v2 s3_APAC220:$I/sub-0011_as01_keep/glb:$I/sub-0011_as01_keep/tokens:shape:apac" \
    PAR=2 FE2=$FE2 FEA=$FEA FE_RUN=run_eval.sh GPU=1 bash $SC/run_yaw_v2.sh > $W/logs/s3_apac.log 2>&1
  echo "CV|AP | $(grep -E '^(CD|EMD|FPD)\s' $FE2/out/yaw_s3_AP/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | CV|APAC | $(grep -E '^(CD|EMD|FPD)\s' $FEA/out/yaw_s3_APAC220/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
  echo "=== S3_APAC_DONE $(date +%H:%M:%S)"
}
# ③ 1 · 6번 먼저
evals 1 & sleep 120; evals 6 & wait
echo "=== S3_16_DONE $(date +%H:%M:%S) | $(ls -la $F/s3_s01.tar $F/s3_s06.tar 2>/dev/null | awk '{print $5" "$9}' | tr '\n' ' ')"
# ④ 나머지 5명 (두 줄) + AP · APAC (한 줄)
(for k in 2 5 8; do evals $k; done) & sleep 120; (for k in 3 7; do evals $k; done) & sleep 120; apac & wait
cd $W && tar cf $F/s3_7_pack.tar $(ls -d prism_s3/s*/values_*.txt prism_s3/s*/components.npz prism_s3/s*/prompt_text.json prism_s3/apac/*/components.npz fair_eval_ref/out/yaw_s3_AP/values.txt fair_eval_ref_apac/out/yaw_s3_APAC220/values.txt prism_full/$RUN/train_log.csv 2>/dev/null)
echo "=== S3_DONE $(date +%H:%M:%S) | $(ls -la $F/*.tar | awk '{print $5" "$9}' | tr '\n' ' ') | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음"}')"
