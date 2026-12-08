#!/bin/bash
# A-20 (12-08 총괄 인계, 사용자 확인 16:48): 밝기 문장 쌍 후보 생성 (P-10 1번, 형상 = P-10, 세밀함 조향 밝기 성분 뺌, seed 42). GPU 2
# 사용: GPU=2 NAMES=<목록> TAGS="태그=쌍:β ..." OUT=<gen 폴더> nohup bash run_a20_4090.sh > <로그> 2>&1 &
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
A=$W/prism_a20; P=$W/prism_p10; TR=$MG/repo/third_party/TRELLIS; TM=microsoft/TRELLIS-text-base; mkdir -p $A/logs $A/in
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
[ -z "$(others_on_gpu)" ] || { echo "GPU $CUDA_VISIBLE_DEVICES에 다른 사람 — 멈춤"; exit 1; }
J=$A/in/runs_$(basename ${NAMES%.txt})_$(echo $TAGS | tr ' =:/.' '___..' | cut -c1-60).json
$W/venv/bin/python $PR/a20_prep.py $P/in $NAMES $J $TAGS
echo "=== A-20 생성 시작 $(date '+%m-%d %H:%M:%S') | GPU $CUDA_VISIBLE_DEVICES | $TAGS | 코드 $(cd $PR && git log -1 --format=%h)"
export GEN_LOCK=$A/gen_gpu$CUDA_VISIBLE_DEVICES.lock STEER_NORM_LOG=$A/logs/steer_gpu$CUDA_VISIBLE_DEVICES.jsonl
mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $P/infer_test/sub-0001_keep/tokens --gen_names $NAMES --slat_text $P/in/prompt_text.json --steer_runs $J --text_model $TM --seed 42 --save_occ 1 --out ${OUT:-$A/gen} 2>&1 | grep -aE "조향 세트|\[gen |GEN_DONE|Error|Traceback"
echo "=== A20_GEN_DONE $(date '+%m-%d %H:%M:%S')"
