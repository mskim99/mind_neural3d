#!/bin/bash
# 4090 GPU 단계만 (12-11 16:10 사용자 규칙: CPU 병목 일 = 렌더 · CD/EMD는 로컬, 4090은 GPU 일만)
#  yaw  <폴더 T> <세트>            : 로컬이 올린 12방위 렌더(T/yaw_<세트>/render)로 yawsel(GPU) → 방향 적용(작은 CPU, 우리 몫 2코어) → T/out/yawsel_<세트>.json
#  tex  <이름> <태그=렌더루트 ...>  : out/<이름>/render_R2 텍스처 · n-way(GPU) + CLIP 범주(GPU, 태그별)
#  fpd  <이름> <yawg 폴더> <목록>   : FPD(GPU, 점 뽑기 CPU 2코어) → out/<이름>/fpd.json, 그리고 로컬이 올린 dist_perobj.csv와 모아 values.txt
J=/home/jhj/neuro3d_work/jhj; W=$J/MinD-3D++; PR=$W/mind_neural3d/prism_fmri; MG=$J/meshgen_tools; FE=$J/fair_eval; V=$FE/fair_eval
source $PR/scripts/common.sh > /dev/null
export FE_PY=$FE/venv/bin/python TORCH_HOME=$FE/torch_home FE_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
CPU="taskset -c 5-6,15-16 nice -n 10 ionice -c2 -n7"; PY=$W/venv/bin/python
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
pickgpu() { [ -n "${PIN_GPU:-}" ] && { echo $PIN_GPU; return; }; local need=${1:-4000}; while true; do best=""; bf=0
    for g in 0 3; do [ -n "$(CUDA_VISIBLE_DEVICES=$g others_on_gpu)" ] && continue
      f=$(nvidia-smi -i $g --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' '); [ "$f" -gt "$bf" ] && { bf=$f; best=$g; }; done
    [ -n "$best" ] && [ $bf -ge $need ] && { echo $best; return; }; sleep 60; done; }
M=$1; shift
case $M in
yaw) T=$1; t=$2; Y=$T/yaw_$t; N=$(ls -d $Y/render/*/ | wc -l)
  g=$(pickgpu 3000); echo "  yawsel $t GPU $g $(date +%H:%M:%S) 렌더 $N"
  (export CUDA_VISIBLE_DEVICES=$g; mgpy $PR/trellis_tools.py yawsel --trellis_repo $MG/repo/third_party/TRELLIS --frames $Y/render --pred $T/in/$t/tokens --out $Y --nview 12 2>&1 | grep -E "YAWSEL_DONE|Error|없음" | tail -2)
  $CPU $PY $PR/yaw_apply.py --glb $T/in/$t/gen --sel $Y/yawsel.json --out $T/yawg_$t | grep -o "YAWAPPLY_DONE [0-9]*개"
  mkdir -p $T/out; cp $Y/yawsel.json $T/out/yawsel_$t.json; echo "STAGE_YAW_DONE $t";;
tex) E=$1; shift; O=$V/out/$E; cut -f1 $O/pairs.tsv > $O/keys.txt
  g=$(pickgpu 15000); echo "  tex $E GPU $g $(date +%H:%M:%S)"
  CUDA_VISIBLE_DEVICES=$g $CPU $FE_PY $V/scripts/tex.py --pred $O/render_R2 --gt $V/gt_render/R2 --keys $O/keys.txt --out $O/tex_R2.json > $O/logs/tex_R2.log 2>&1 && echo "  tex 끝"
  CL=$1; shift; g=$(pickgpu 3000); (export CUDA_VISIBLE_DEVICES=$g; mgpy $PR/d1_clip.py --out $CL --dirs "$@" 2>&1 | grep -aE "CLIP_DONE|Error" | tail -3)
  echo "STAGE_TEX_DONE $E";;
fpd) E=$1; YG=$2; LS=$3; O=$V/out/$E; mkdir -p $O/logs; echo "+x,+y,+z" > $O/frame.txt
  awk -F/ -v d="$YG" 'NF{u=$2; sub(/\r$/,"",u); print u"\t"d"/"u"/"u".glb"}' $LS > $O/pairs.tsv
  g=$(pickgpu 3000); echo "  fpd $E GPU $g $(date +%H:%M:%S)"
  CUDA_VISIBLE_DEVICES=$g $CPU $FE_PY $V/scripts/fpd.py --pairs $O/pairs.tsv --root $V --frame="+x,+y,+z" --out $O/fpd.json > $O/logs/fpd.log 2>&1 && echo "  fpd 끝"
  echo "STAGE_FPD_DONE $E";;
collect) E=$1; O=$V/out/$E; $FE_PY $V/scripts/collect.py --out $O > $O/values.txt; grep -E "^R2\|(2way|10way)|^(CD|EMD|FPD)	" $O/values.txt | tr '\n' ' '; echo; echo "STAGE_COLLECT_DONE $E";;
esac
