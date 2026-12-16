#!/bin/bash
# AB-3p · P-12 평가 보충 (12-11 05:50): 원래 스크립트의 yawsel 호출에 --trellis_repo가 빠져(기본값이 5090 경로) 4090에서 trellis를 못 찾아 "yawsel 없음 — 건너뜀".
# 돌고 있는 스크립트는 고칠 수 없어서(bash가 열린 파일을 계속 읽음), 원래 루프가 세트를 건너뛴 줄("yawsel 없음 <E>")이 로그에 찍히면 — 즉 렌더는 끝났으면 —
# 이 스크립트가 그 세트의 yawsel(고친 호출)부터 이어서 같은 평가를 한다. 렌더는 다시 하지 않고 원래 루프가 만든 $Y/render를 쓴다.
# 사용: eval_fix_4090.sh ab3p | p12
J=/home/jhj/neuro3d_work/jhj; W=$J/MinD-3D++; PR=$W/mind_neural3d/prism_fmri; MG=$J/meshgen_tools; FE=$J/fair_eval; V=$FE/fair_eval; DR=$W/data/fMRI-Shape
source $PR/scripts/common.sh > /dev/null
export FE_PY=$FE/venv/bin/python FE_BLENDER=$J/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$FE/torch_home FE_WORKERS=5 FE_THREADS=5 OMP_NUM_THREADS=5
CPU="taskset -c 5-9,15-19 nice -n 10 ionice -c2 -n7"; PY=$W/venv/bin/python
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
declare -A LS=([AP]=$DR/annotations/core_test_list.txt [APAC]=$DR/annotations/apac_sub0011_list.txt) NN=([AP]=104 [APAC]=220)
M=$1
if [ "$M" = ab3p ]; then T=$W/prism_ab3p; PFX=ab3p4090_; SETS="AP_keep AP_noP APAC_keep APAC_noP"
else T=$W/prism_p12; PFX=p12_; SETS="AP_A AP_B AP_C APAC_A APAC_B APAC_C"; fi
MAINLOG=$T/logs/run.log
echo "=== 평가 보충 $M 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h)"
for t in $SETS; do X=${t%_*}; St=$T/in/$t; E=$PFX$t; Y=$T/yaw_$t; g=0; [ "$M" = ab3p ] && [ ${t#*_} = noP ] && g=3
  until grep -q "yawsel 없음 $E " $MAINLOG || [ -f $Y/yawsel.json ]; do sleep 60; done
  n=$(ls -d $Y/render/*/ 2>/dev/null | wc -l); echo "SET|$t | 렌더 $n / ${NN[$X]} | $(date +%H:%M:%S)"
  if [ ! -f $Y/yawsel.json ]; then
    (export CUDA_VISIBLE_DEVICES=$g; mgpy $PR/trellis_tools.py yawsel --trellis_repo $MG/repo/third_party/TRELLIS --frames $Y/render --pred $St/tokens --out $Y --nview 12 | grep -E "YAWSEL_DONE|Error|없음")
  fi
  [ -f $Y/yawsel.json ] || { echo "yawsel 또 없음 $E — 멈춤"; continue; }
  [ $(ls $T/yawg_$t/*/*.glb 2>/dev/null | wc -l) -ge ${NN[$X]} ] || $CPU $PY $PR/yaw_apply.py --glb $St/gen --sel $Y/yawsel.json --out $T/yawg_$t | grep -o "YAWAPPLY_DONE [0-9]*개"
  cp $Y/yawsel.json $T/out/yawsel_$t.json
  if [ $X = AP ]; then
    [ -f $V/out/$E/values.txt ] || $CPU bash $V/run_eval.sh $E $T/yawg_$t glb $g > $T/logs/eval_$t.log 2>&1
    mgpy $PR/d1_clip.py --out $T/clip --dirs $t=$V/out/$E/render_R2 2>&1 | grep -aE "CLIP_DONE|Error" | tail -1
    $CPU $PY $PR/scripts/a17_lstat.py $V/out/$E/render_R2 --json $T/out/L_$t.json > /dev/null
    echo "CV|$E | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/$E/values.txt | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
  else
    O=$V/out/$E; mkdir -p $O/logs; F="+x,+y,+z"
    if [ ! -f $O/values.txt ]; then
      awk -F/ -v d="$T/yawg_$t" 'NF{u=$2; sub(/\r$/,"",u); print u"\t"d"/"u"/"u".glb"}' ${LS[$X]} > $O/pairs.tsv; echo "$F" > $O/frame.txt
      (cd $V/scripts && CUDA_VISIBLE_DEVICES=$g $CPU $FE_PY -I dist.py --pairs $O/pairs.tsv --root $V --frame="$F" --out $O --workers 5 > $O/logs/dist.log 2>&1)
      CUDA_VISIBLE_DEVICES=$g $CPU $FE_PY $V/scripts/fpd.py --pairs $O/pairs.tsv --root $V --frame="$F" --out $O/fpd.json > $O/logs/fpd.log 2>&1
      $FE_PY $V/scripts/collect.py --out $O > $O/values.txt; fi
    echo "CV|$E | 물체 $(wc -l < $O/pairs.tsv) | $(grep -E '^(CD|EMD|FPD)\s' $O/values.txt | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
  fi
  cp $V/out/$E/values.txt $T/out/values_$t.txt; cp $V/out/$E/dist_perobj.csv $T/out/dist_perobj_$t.csv 2>/dev/null; echo "=== SET_DONE $t $(date +%H:%M:%S)"
done
if [ "$M" = ab3p ]; then
  (cd $W && tar cf $T/ab3p_4090.tar prism_ab3p/out prism_ab3p/clip prism_ab3p/json $(ls prism_ab3p/infer/*/components.npz)) && (cd $V/out && for c in keep noP; do tar rf $T/ab3p_4090.tar ab3p4090_AP_$c/render_R2/*/0.png; done)
else
  (cd $W && tar cf $T/p12_4090.tar prism_p12/out prism_p12/clip prism_p12/json prism_p12/check $(ls prism_p12/infer/*/head*/components.npz 2>/dev/null)) && (cd $V/out && for c in A B C; do tar rf $T/p12_4090.tar p12_AP_$c/render_R2/*/0.png; done)
fi
echo "=== EVALFIX_${M}_DONE $(date '+%m-%d %H:%M:%S')"
