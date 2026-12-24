#!/bin/bash
# A66 토큰: 7명 학습 모델(A55), 피험자 1에만 맞춤 (a66_align.py --targets sub-0001, A54 P2와 같은 식)
SD=$(cd "$(dirname "$0")/.." && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 MKL_NUM_THREADS=4; A=$W/prism_a66/fit1; PY=$W/venv/bin/python; mkdir -p $A; cd $W/MinD-3D; wait_gpu_free a66_tok
C7=$W/prism_a55/enc/model_final.pt; [ "$(md5sum < $C7 | cut -c1-8)" = 3206d83c ] || { echo "md5 다름 — 멈춤"; exit 1; }
$PY $PR/a66_align.py --repo $W/MinD-3D --data_root $W/data/fMRI-Shape --prism $PR --enc $W/weights/LEA_Visual_UKB/ukb_encoder.pt --ckpt $C7 --mode dump --targets sub-0001 --units ap:sub-0009:core_test_list,apac:sub-0011:apac_sub0011_list --out $A/tok 2>&1 | grep -aE "^\[|Error|Traceback"
for u in ap apac; do mv -T $A/tok/${u}_on7 $A/tok/${u}_on1; $PY $PR/text_prompts.py --comp $A/tok/${u}_on1/components.npz --out $A/tok/${u}_on1/prompt_text.json > /dev/null; done
echo "TOK|ap $(ls $A/tok/ap_on1/tokens | wc -l) apac $(ls $A/tok/apac_on1/tokens | wc -l)|$(date '+%m-%d %H:%M:%S')"
