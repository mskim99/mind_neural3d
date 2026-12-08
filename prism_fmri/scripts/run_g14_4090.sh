#!/bin/bash
# G-14 생성 (12-08 총괄 인계, 사용자 확인 13:09): 검색한 train 물체 GT 구조 잠재를 얼린 형상 flow 출발점으로 (t0), 외형 · 문장 · 쌍 1 조향은 P-10 그대로, seed 42
# 사용: GPU=<2|3> SETS="r07 r05 c05" NAMES=<목록, 비우면 104> TAG=<출력 접두, 기본 없음> nohup bash run_g14_4090.sh > <로그> 2>&1 &
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
G=$W/prism_g14; P=$W/prism_p10; TR=$MG/repo/third_party/TRELLIS; TM=microsoft/TRELLIS-text-base; mkdir -p $G/logs
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
[ -z "$(others_on_gpu)" ] || { echo "GPU $CUDA_VISIBLE_DEVICES에 다른 사람 — 멈춤"; exit 1; }
NA=""; [ -n "$NAMES" ] && NA="--gen_names $NAMES"
export GEN_LOCK=$G/gen_gpu$CUDA_VISIBLE_DEVICES.lock
for s in $SETS; do
  echo "=== G-14 $TAG$s 시작 $(date '+%m-%d %H:%M:%S') | GPU $CUDA_VISIBLE_DEVICES | 코드 $(cd $PR && git log -1 --format=%h)"
  mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $P/infer_test/sub-0001_keep/tokens $NA --ss_init $G/in/ssinit_$s.json --slat_text $P/in/prompt_text.json --slat_steer $P/in/steer.json --text_model $TM --seed 42 --save_occ 1 --out $G/gen/$TAG$s 2>&1 | grep -aE "\[gen |빈 형상|GEN_DONE|Error|Traceback"
done
echo "=== G14_GEN_DONE $(date '+%m-%d %H:%M:%S')"
