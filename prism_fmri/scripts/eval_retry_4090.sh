#!/bin/bash
# AB-3p · P-12 평가 재시도 (12-11 06:00): eval_fix_4090.sh가 GPU 메모리 부족(생성 17 GB + 렌더 2.6 GB와 겹침)으로 세트를 건너뛰면
# ("yawsel 또 없음 <E>") 또는 SET_DONE인데 values.txt가 없으면, 이 스크립트가 그 세트를 다시 한다.
# GPU는 0 · 3 중 빈 메모리가 큰 쪽(5 GB 이상, 다른 사람 프로세스 없음)을 고르고, 실패하면 5분 뒤 다시(최대 12번).
# 사용: eval_retry_4090.sh ab3p | p12
J=/home/jhj/neuro3d_work/jhj; W=$J/MinD-3D++; PR=$W/mind_neural3d/prism_fmri; MG=$J/meshgen_tools; FE=$J/fair_eval; V=$FE/fair_eval; DR=$W/data/fMRI-Shape
source $PR/scripts/common.sh > /dev/null
export FE_PY=$FE/venv/bin/python FE_BLENDER=$J/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$FE/torch_home FE_WORKERS=5 FE_THREADS=5 OMP_NUM_THREADS=5
CPU="taskset -c 5-9,15-19 nice -n 10 ionice -c2 -n7"; PY=$W/venv/bin/python
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
declare -A LS=([AP]=$DR/annotations/core_test_list.txt [APAC]=$DR/annotations/apac_sub0011_list.txt) NN=([AP]=104 [APAC]=220)
M=$1
if [ "$M" = ab3p ]; then T=$W/prism_ab3p; PFX=ab3p4090_; SETS="AP_keep AP_noP APAC_keep APAC_noP"
else T=$W/prism_p12; PFX=p12_; SETS="AP_A AP_B AP_C APAC_A APAC_B APAC_C"; fi
FIXLOG=$T/logs/evalfix.log
pickgpu() {   # 빈 메모리 큰 쪽, 5 GB 미만이거나 다른 사람 있으면 기다림
  while true; do best=""; bf=0
    for g in 0 3; do [ -n "$(CUDA_VISIBLE_DEVICES=$g others_on_gpu)" ] && continue
      f=$(nvidia-smi -i $g --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' '); [ "$f" -gt "$bf" ] && { bf=$f; best=$g; }; done
    [ -n "$best" ] && [ $bf -ge 5000 ] && { echo $best; return; }; sleep 120; done; }
echo "=== 평가 재시도 $M 시작 $(date '+%m-%d %H:%M:%S')"
for t in $SETS; do X=${t%_*}; St=$T/in/$t; E=$PFX$t; Y=$T/yaw_$t; O=$V/out/$E
  until grep -q "SET_DONE $t \|yawsel 또 없음 $E " $FIXLOG; do sleep 60; done
  if grep -q "SET_DONE $t " $FIXLOG && [ -f $O/values.txt ] && [ -f $T/out/values_$t.txt ]; then
    [ $X = AP ] && [ ! -f $T/clip/$t.json ] && [ -z "$(ls $T/clip 2>/dev/null | grep -F "$t")" ] && echo "주의: $t CLIP 파일 확인 필요"
    echo "SET|$t | 보충 스크립트가 끝냄 — 넘어감"; continue; fi
  echo "SET|$t | 다시 함 $(date +%H:%M:%S)"
  for k in $(seq 1 12); do [ -f $Y/yawsel.json ] && break; g=$(pickgpu); echo "  yawsel 시도 $k GPU $g $(date +%H:%M:%S)"
    (export CUDA_VISIBLE_DEVICES=$g; mgpy $PR/trellis_tools.py yawsel --trellis_repo $MG/repo/third_party/TRELLIS --frames $Y/render --pred $St/tokens --out $Y --nview 12 2>&1 | grep -E "YAWSEL_DONE|Error|없음" | tail -2)
    [ -f $Y/yawsel.json ] || sleep 300; done
  [ -f $Y/yawsel.json ] || { echo "yawsel 12번 실패 $E — 멈춤"; continue; }
  [ $(ls $T/yawg_$t/*/*.glb 2>/dev/null | wc -l) -ge ${NN[$X]} ] || $CPU $PY $PR/yaw_apply.py --glb $St/gen --sel $Y/yawsel.json --out $T/yawg_$t | grep -o "YAWAPPLY_DONE [0-9]*개"
  cp $Y/yawsel.json $T/out/yawsel_$t.json
  for k in $(seq 1 6); do [ -f $O/values.txt ] && break; g=$(pickgpu); echo "  평가 시도 $k GPU $g $(date +%H:%M:%S)"
    if [ $X = AP ]; then $CPU bash $V/run_eval.sh $E $T/yawg_$t glb $g > $T/logs/eval_$t.log 2>&1
    else mkdir -p $O/logs; F="+x,+y,+z"
      awk -F/ -v d="$T/yawg_$t" 'NF{u=$2; sub(/\r$/,"",u); print u"\t"d"/"u"/"u".glb"}' ${LS[$X]} > $O/pairs.tsv; echo "$F" > $O/frame.txt
      (cd $V/scripts && CUDA_VISIBLE_DEVICES=$g $CPU $FE_PY -I dist.py --pairs $O/pairs.tsv --root $V --frame="$F" --out $O --workers 5 > $O/logs/dist.log 2>&1)
      CUDA_VISIBLE_DEVICES=$g $CPU $FE_PY $V/scripts/fpd.py --pairs $O/pairs.tsv --root $V --frame="$F" --out $O/fpd.json > $O/logs/fpd.log 2>&1 && \
      $FE_PY $V/scripts/collect.py --out $O > $O/values.txt.tmp && grep -q "^CD" $O/values.txt.tmp && mv $O/values.txt.tmp $O/values.txt; fi
    [ -f $O/values.txt ] || sleep 300; done
  [ -f $O/values.txt ] || { echo "평가 6번 실패 $E — 멈춤"; continue; }
  if [ $X = AP ]; then g=$(pickgpu); (export CUDA_VISIBLE_DEVICES=$g; mgpy $PR/d1_clip.py --out $T/clip --dirs $t=$O/render_R2 2>&1 | grep -aE "CLIP_DONE|Error" | tail -1)
    $CPU $PY $PR/scripts/a17_lstat.py $O/render_R2 --json $T/out/L_$t.json > /dev/null
    echo "CV|$E | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $O/values.txt | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
  else echo "CV|$E | 물체 $(wc -l < $O/pairs.tsv) | $(grep -E '^(CD|EMD|FPD)\s' $O/values.txt | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"; fi
  cp $O/values.txt $T/out/values_$t.txt; cp $O/dist_perobj.csv $T/out/dist_perobj_$t.csv 2>/dev/null; echo "=== SET_DONE $t $(date +%H:%M:%S)"
done
until grep -q "EVALFIX_${M}_DONE" $FIXLOG; do sleep 60; done
if [ "$M" = ab3p ]; then
  (cd $W && tar cf $T/ab3p_4090.tar prism_ab3p/out prism_ab3p/clip prism_ab3p/json $(ls prism_ab3p/infer/*/components.npz)) && (cd $V/out && for c in keep noP; do tar rf $T/ab3p_4090.tar ab3p4090_AP_$c/render_R2/*/0.png; done)
else
  (cd $W && tar cf $T/p12_4090.tar prism_p12/out prism_p12/clip prism_p12/json prism_p12/check $(ls prism_p12/infer/*/head*/components.npz 2>/dev/null)) && (cd $V/out && for c in A B C; do tar rf $T/p12_4090.tar p12_AP_$c/render_R2/*/0.png; done)
fi
echo "=== EVALRETRY_${M}_DONE $(date '+%m-%d %H:%M:%S')"
