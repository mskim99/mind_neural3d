#!/bin/bash
# A-18 생성 (12-08 총괄 인계, 사용자 확인 11:40): P-10 1번 test, 외형 단계에 밝기 조향 쌍 + 세밀함 조향의 밝기 성분 빼기. 형상 단계 · 가중치 그대로
# 사용: GPU=<2|3> TAGS="태그=β[:목록] ..." NAMES=<목록 파일, 비우면 104> nohup bash run_a18_4090.sh > <로그> 2>&1 &
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
A=$W/prism_a18; P=$W/prism_p10; TR=$MG/repo/third_party/TRELLIS; TM=microsoft/TRELLIS-text-base; mkdir -p $A/logs $A/in
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
[ -z "$(others_on_gpu)" ] || { echo "GPU $CUDA_VISIBLE_DEVICES에 다른 사람 — 멈춤"; exit 1; }
J=$A/in/runs_$(echo $TAGS | tr ' =:/' '__..' | cut -c1-60).json
$W/venv/bin/python $PR/a18_prep.py $P/in $J $TAGS
echo "=== A-18 생성 시작 $(date '+%m-%d %H:%M:%S') | GPU $CUDA_VISIBLE_DEVICES | $TAGS | 코드 $(cd $PR && git log -1 --format=%h)"
NA=""; [ -n "$NAMES" ] && NA="--gen_names $NAMES"
export GEN_LOCK=$A/gen_gpu$CUDA_VISIBLE_DEVICES.lock STEER_NORM_LOG=$A/logs/steer_gpu$CUDA_VISIBLE_DEVICES.jsonl
mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $P/infer_test/sub-0001_keep/tokens $NA --slat_text $P/in/prompt_text.json --steer_runs $J --text_model $TM --seed 42 --save_occ 1 --out $A/gen
echo "=== A18_GEN_DONE $(date '+%m-%d %H:%M:%S')"
