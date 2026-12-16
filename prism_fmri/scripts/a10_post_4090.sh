#!/bin/bash
# A10 4090 GPU 단계 (12-11 사용자 규칙: 렌더 · CD · EMD · FPD는 로컬, 4090은 GPU 일 + 작은 CPU만)
#  yaw   <g>   : 로컬이 올린 br 세트 12방위 렌더($G/yq/yaw_a10_<g>/render)로 yawsel(GPU, 그 피험자 토큰) → $G/yq/yawsel_<g>.json (다섯 세트에 같이 씀, A-24와 같음)
#  apply <g> <t>: 방향 적용(작은 CPU, 2코어) → $G/yq/yawg_a10_<g>_<t> + 진단 렌더(nvdiffrast GPU, 조명 없음, 6뷰 512) → $G/diag/<g>/<t>
#  <g> = s<k>_<seed>, <t> = none · br · r384 · cx · cxsh
J=/home/jhj/neuro3d_work/jhj; W=$J/MinD-3D++; PR=$W/mind_neural3d/prism_fmri; MG=$J/meshgen_tools; G=$W/prism_a10
source $PR/scripts/common.sh > /dev/null
CPU="taskset -c 5-6,15-16 nice -n 10 ionice -c2 -n7"; PY=$W/venv/bin/python; export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
pickgpu() { local need=${1:-4000}; while true; do best=""; bf=0
    for g in 0 3; do [ -n "$(CUDA_VISIBLE_DEVICES=$g others_on_gpu)" ] && continue
      f=$(nvidia-smi -i $g --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' '); [ "$f" -gt "$bf" ] && { bf=$f; best=$g; }; done
    [ -n "$best" ] && [ $bf -ge $need ] && { echo $best; return; }; sleep 60; done; }
tok() { case ${1%%_*} in s1) echo $W/prism_g28/feat/sub-0001/test/tokens;; s6) echo $W/prism_g33/s6/test/tokens;; s8) echo $G/in/s8/tokens;; esac; }
M=$1; g=$2; t=$3; Y=$G/yq/yaw_a10_$g
case $M in
yaw) N=$(ls -d $Y/render/*/ | wc -l); q=$(pickgpu 3000); echo "  yawsel $g GPU $q $(date +%H:%M:%S) 렌더 $N"
  (export CUDA_VISIBLE_DEVICES=$q; mgpy $PR/trellis_tools.py yawsel --trellis_repo $MG/repo/third_party/TRELLIS --frames $Y/render --pred $(tok $g) --out $Y --nview 12 2>&1 | grep -E "YAWSEL_DONE|Error|없음" | tail -2)
  [ -f $Y/yawsel.json ] && cp $Y/yawsel.json $G/yq/yawsel_$g.json && echo "STAGE_YAW_DONE $g";;
apply) O=$G/yq/yawg_a10_${g}_$t
  [ $(ls $O/*/*.glb 2>/dev/null | wc -l) = 104 ] || $CPU $PY $PR/yaw_apply.py --glb $G/$g/raw/$t --sel $G/yq/yawsel_$g.json --out $O | grep -o "YAWAPPLY_DONE [0-9]*개"
  D=$G/diag/$g/$t
  if [ "$(ls $D/*/5.png 2>/dev/null | wc -l)" -lt 104 ]; then q=$(pickgpu 3000); (export CUDA_VISIBLE_DEVICES=$q; mgpy $PR/v8_diag_render.py --glb $O --out $D 2>&1 | grep -aE "DONE|Error" | tail -1); fi
  echo "STAGE_APPLY_DONE $g $t glb $(ls $O/*/*.glb 2>/dev/null | wc -l) diag $(ls $D/*/5.png 2>/dev/null | wc -l)";;
esac
