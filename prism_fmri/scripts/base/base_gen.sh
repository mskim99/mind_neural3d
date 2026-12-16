#!/bin/bash
# Base 생성 (한 피험자, test 104 또는 NAMES 목록): 1단계 = 조건 토큰 + 피험자별 LoRA, 2단계 = TRELLIS-text-base 문장 "a {예측 범주}" + 조향(세밀함 + 밝기 β 0.6), 가이던스 없음
# 사용: TOK=<test 토큰 폴더> FT=<ft_best.pt> I=<prompt_text.json · steer.json 폴더> OUT=<출력> [SEED=42] [NAMES=<이름 목록>] [GPU=0] bash base_gen.sh
SD=$(cd "$(dirname "$0")/.." && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=${GPU:-0}; TR=$MG/repo/third_party/TRELLIS; mkdir -p $OUT
$W/venv/bin/python $PR/base_steer_json.py $I/steer.json $I/prompt_text.json $OUT/steer_base.json 0.6
wait_gpu_free base_gen
(cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python $PR/trellis_tools.py gen --trellis_repo $TR --pred $TOK --ss_ft $FT \
  --slat_text $I/prompt_text.json --slat_steer $OUT/steer_base.json --text_model microsoft/TRELLIS-text-base --seed ${SEED:-42} --save_occ 1 ${NAMES:+--gen_names $NAMES} --out $OUT/glb)
echo "BASE_GEN $(ls $OUT/glb/*/*.glb 2>/dev/null | wc -l)개"
