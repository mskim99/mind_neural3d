#!/bin/bash
# A05 세밀함 (12-15 22:09 사용자 결정, 총괄 전달): 방향 보정 GLB → 진단 렌더(v8_diag_render 기본값, nvdiffrast GPU 0 · 3) → band_hi(v8_react_feat, 우리 CPU 몫 2코어)
#  세트: base_s43 · base_s44 = G-31c Base(LoRA) yawg, a05_{e,f}_sNN = A05 yawg(로컬 run_local_a05.sh가 yawsel 끝낸 뒤). 5090 seed 42와 같은 절차(5090 22:17 답)
J=/home/jhj/neuro3d_work/jhj; W=$J/MinD-3D++; PR=$W/mind_neural3d/prism_fmri; MG=$J/meshgen_tools
source $PR/scripts/common.sh > /dev/null
CPU="taskset -c 5-6,15-16 nice -n 10 ionice -c2 -n7"; PY=$W/venv/bin/python; O=$W/prism_a05/fine; mkdir -p $O/diag $O/react
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
pickgpu() { while true; do best=""; bf=0
    for g in 0 3; do [ -n "$(CUDA_VISIBLE_DEVICES=$g others_on_gpu)" ] && continue
      f=$(nvidia-smi -i $g --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' '); [ "$f" -gt "$bf" ] && { bf=$f; best=$g; }; done
    [ -n "$best" ] && [ $bf -ge 3000 ] && { echo $best; return; }; sleep 60; done; }
declare -A SRC=( [base_s43]=$W/prism_g31c/yq/yawg_g31c_43_lora [base_s44]=$W/prism_g31c/yq/yawg_g31c_44_lora
  [a05_e_s43]=$W/prism_a05/yq/yawg_a05_e_s43 [a05_e_s44]=$W/prism_a05/yq/yawg_a05_e_s44 [a05_f_s44]=$W/prism_a05/yq/yawg_a05_f_s44 )
ready() { case $1 in base_*) return 0;; *) [ -f $W/prism_a05/yq/out/yawsel_${1}.json ];; esac; }
t0=$(date +%s); echo "=== A05 세밀함 시작 $(date '+%m-%d %H:%M:%S')"
while true; do left=0
  for s in base_s43 base_s44 a05_e_s44 a05_f_s44 a05_e_s43; do
    [ -f $O/react/react_$s.npz ] && continue; left=1
    ready $s || continue
    n=$(ls ${SRC[$s]}/*/*.glb 2>/dev/null | wc -l); [ $n = 104 ] || continue
    g=$(pickgpu); echo "diag $s GPU $g GLB $n $(date +%H:%M:%S)"
    (export CUDA_VISIBLE_DEVICES=$g; mgpy $PR/v8_diag_render.py --glb ${SRC[$s]} --out $O/diag/$s 2>&1 | grep -aE "DONE|Error|없음" | tail -3)
    $CPU $PY -I $PR/v8_react_feat.py --diag $O/diag --sets $s --out $O/react --workers 2 2>&1 | grep -aE "REACT |Error" 
  done
  [ $left = 0 ] && break
  [ $(( $(date +%s) - t0 )) -gt 43200 ] && { echo "12시간 — 끝"; break; }
  sleep 120
done
echo "=== A05_FINE_DONE $(date '+%m-%d %H:%M:%S')"
