#!/bin/bash
# G-19 (12-09 총괄 인계, 사용자 확인 10:07) 상한: P-10 피험자 1 train 검증 토큰 · seed 42 · 1단계만, 가이던스 목표 = own(그 물체 GT Uni3D) / other(같은 범주 다른 train 물체)
# 사용: GPU=3 NAMES=<목록> GT3=own|other SS="0 0.1 0.3" OUTP=<접두> bash run_g19_4090.sh
SD=$(cd "$(dirname "$0")" && pwd); GPU=${GPU:-3} source $SD/common.sh || exit 1
G=$W/prism_g19; I=$W/prism_g18/infer_train/sub-0001_keep; TR=$MG/repo/third_party/TRELLIS
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
[ -z "$(others_on_gpu)" ] || { echo "GPU $CUDA_VISIBLE_DEVICES에 다른 사람 — 멈춤"; exit 1; }
export GEN_LOCK=$G/gen_gpu$CUDA_VISIBLE_DEVICES.lock   # GPU마다 다른 잠금 (G-18과 번갈아 돌지 않게)
for s in $SS; do
  echo "=== G-19 ${GT3} s=$s $(date '+%H:%M:%S')"
  mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $I/tokens --gen_names $NAMES --ss_only 1 --seed 42 --ss_g3d $G/in/guide_$GT3.json --ss_g3d_g $G/g/g.pt --ss_g3d_s $s --ss_g3d_frac ${FRAC:-0.6} --out $G/${OUTP}${GT3}_s$s 2>&1 | grep -aE "GEN_DONE|Error|Traceback|가이던스"
done
echo "=== G19_RUN_DONE $(date '+%H:%M:%S')"
