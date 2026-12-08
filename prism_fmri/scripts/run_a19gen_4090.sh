#!/bin/bash
# A-19 생성 (12-08): A-19 모델로 1번 test 추론 → 문장 · 조향(A-18 방식, β = 물체별 β_i) → 얼린 TRELLIS seed 42 (+ 1단계 점유)
# 사용: GPU=2 NAMES=<목록, 비우면 104> CURVE=<β 곡선 json> nohup bash run_a19gen_4090.sh > <로그> 2>&1 &
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
A=$W/prism_a19; CK=$A/run/model_final.pt; DR=$W/data/fMRI-Shape; TR=$MG/repo/third_party/TRELLIS; TM=microsoft/TRELLIS-text-base; mkdir -p $A/logs $A/in
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
[ -z "$(others_on_gpu)" ] || { echo "GPU $CUDA_VISIBLE_DEVICES에 다른 사람 — 멈춤"; exit 1; }
echo "=== A-19 생성 시작 $(date '+%m-%d %H:%M:%S') | $CK | 코드 $(cd $PR && git log -1 --format=%h)"
I=$A/infer_test/sub-0001_keep
[ $(ls $I/tokens 2>/dev/null | wc -l) -ge 104 ] || (cd $W/MinD-3D && $W/venv/bin/python $PR/infer_prism.py --repo $W/MinD-3D --data_root $DR --ckpt $CK --subs sub-0001 --split test --perceptive keep --out $A/infer_test) 2>&1 | grep -aE "범주 정확도|Error"
$W/venv/bin/python $PR/a19_prep.py $I/components.npz $A/bri_target.json ${CURVE:-$A/beta_curve_interim.json} $A/in
NA=""; [ -n "$NAMES" ] && NA="--gen_names $NAMES"
export GEN_LOCK=$A/gen_gpu$CUDA_VISIBLE_DEVICES.lock STEER_NORM_LOG=$A/logs/steer_gpu$CUDA_VISIBLE_DEVICES.jsonl
mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $I/tokens $NA --slat_text $A/in/prompt_text.json --steer_runs $A/in/steer_runs.json --text_model $TM --seed 42 --save_occ 1 --out $A/gen 2>&1 | grep -aE "\[gen |GEN_DONE|Error|Traceback"
echo "=== A19_GEN_DONE $(date '+%m-%d %H:%M:%S')"
