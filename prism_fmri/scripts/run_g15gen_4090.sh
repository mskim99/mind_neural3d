#!/bin/bash
# G-15 생성 (사용자 16:56: 관문 대신 바로 생성): --ss_init(z_prior 또는 1등 train 구조, t0 = f(w)), 외형 · 문장 · 쌍 1 조향 = P-10, seed 42
# 사용: GPU=<2|3> SSI=<ssinit json> OUT=<gen 폴더> NAMES=<목록> bash run_g15gen_4090.sh
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
P=$W/prism_p10; TR=$MG/repo/third_party/TRELLIS; TM=microsoft/TRELLIS-text-base
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
[ -z "$(others_on_gpu)" ] || { echo "GPU $CUDA_VISIBLE_DEVICES에 다른 사람 — 멈춤"; exit 1; }
echo "=== G-15 생성 $(date '+%m-%d %H:%M:%S') | GPU $CUDA_VISIBLE_DEVICES | $SSI → $OUT | 코드 $(cd $PR && git log -1 --format=%h)"
export GEN_LOCK=$W/prism_g15/gen_gpu$CUDA_VISIBLE_DEVICES.lock
mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $P/infer_test/sub-0001_keep/tokens --gen_names $NAMES --ss_init $SSI --slat_text $P/in/prompt_text.json --slat_steer $P/in/steer.json --text_model $TM --seed 42 --save_occ 1 --out $OUT 2>&1 | grep -aE "\[gen |빈 형상|GEN_DONE|Error|Traceback"
echo "=== G15_GEN_DONE $(date '+%m-%d %H:%M:%S')"
