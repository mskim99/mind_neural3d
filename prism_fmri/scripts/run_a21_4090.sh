#!/bin/bash
# A-21 (12-09 총괄 인계, 사용자 확인 11:39): P-10 피험자 1 train 검증(또는 test) 생성 + 평가 6뷰 TRELLIS 렌더(방위 30 ~ 330 · 고도 20/−10 · 거리 2 · FOV 30, 알파)
# 사용: GPU=0 NAMES=<목록> TAGS="이름=β:g:gα:proj ..." PRED=<토큰 폴더> OUT=<gen 폴더> bash run_a21_4090.sh
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
A=$W/prism_a21; F=$W/from5090/prism_g17/gen_in; TR=$MG/repo/third_party/TRELLIS; mkdir -p $A/in $A/logs
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
[ -z "$(others_on_gpu)" ] || { echo "GPU $CUDA_VISIBLE_DEVICES에 다른 사람 — 멈춤"; exit 1; }
J=$A/in/runs_$(basename ${NAMES%.txt})_$(echo $TAGS | tr ' =:/.' '___..' | cut -c1-80).json
$W/venv/bin/python $PR/a21_prep.py ${RUNS:-$F/runs.json} ${PROMPT:-$F/prompt_text.json} $NAMES $J $TAGS
export GEN_LOCK=$A/gen_gpu$CUDA_VISIBLE_DEVICES.lock STEER_NORM_LOG=$A/logs/steer_gpu$CUDA_VISIBLE_DEVICES.jsonl
echo "=== A-21 생성 $(date '+%H:%M:%S') | GPU $CUDA_VISIBLE_DEVICES | $TAGS | 코드 $(cd $PR && git log -1 --format=%h)"
mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred ${PRED:-$W/prism_g18/infer_train/sub-0001_keep/tokens} --gen_names $NAMES --slat_text ${PROMPT:-$F/prompt_text.json} --steer_runs $J --text_model microsoft/TRELLIS-text-base --seed 42 --save_occ 1 --snap 30,90,150,210,270,330 --snap_els 20,-10,20,-10,20,-10 --snap_r 2.0 --snap_fov 30 --snap_alpha 1 --out ${OUT:-$A/gen} 2>&1 | grep -aE "조향 세트|GEN_DONE|Error|Traceback"
echo "=== A21_GEN_DONE $(date '+%H:%M:%S')"
