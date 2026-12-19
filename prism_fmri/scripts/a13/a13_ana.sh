#!/bin/bash
# A13 분석 (CPU만, 5090 우리 몫 6-11,18-23): CLIP 범주 → A-23 색 지표 → A11 색 · 다양성 → a13_ana(8지표 · 짝 차 · 세밀함)
# 사용: nohup bash a13_ana.sh > logs/a13_ana.log 2>&1 < /dev/null & disown
W=/home/oem/jhj/MinD-3D++; A=$W/prism_a13; FE=/home/oem/jhj/fair_eval/fair_eval; PY=$W/venv/bin/python; C=$A/code/prism_fmri; O=$A/ana
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
RUN="taskset -c 6-11,18-23 nice -n 10 ionice -c2 -n7"
mkdir -p $O/clip $O/a23; cp $W/prism_a15/clip_all/a12_Rnb.json $O/clip/
echo "=== A13 분석 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cat $A/code/COMMIT)"
S="ga0 ga1 ga2 ga3 nb dc0 dc1 dc2 dc3"
D=""; for s in $S; do [ -f $O/clip/A13_$s.json ] || D="$D A13_$s=$FE/out/A13_$s/render_R2"; done
[ -n "$D" ] && (cd /home/oem/jhj/meshgen_tools && source mg_guard.sh > /dev/null && HF_HUB_OFFLINE=1 $RUN python $C/d1_clip.py --out $O/clip --dirs $D 2>&1 | grep -aE "Error|done|DONE" | tail -3)
echo "=== CLIP 끝 $(date '+%m-%d %H:%M:%S')"
A23="base=$FE/out/a12_Rnb/render_R2"; for s in $S; do A23="$A23 $s=$FE/out/A13_$s/render_R2"; done
$RUN $PY $C/a23_metrics.py --gt $FE/gt_render/R2 --keys $FE/out/a12_Rnb/keys.txt --out $O/a23 --base base --sets $A23 2>&1 | grep -aE "^\w|DONE|Error" | tail -12
echo "=== A-23 끝 $(date '+%m-%d %H:%M:%S')"
SS="base=$FE/out/a12_Rnb/render_R2"; for s in $S; do SS="$SS $s=$FE/out/A13_$s/render_R2"; done
GA=$(for i in 0 1 2 3; do printf "$FE/out/A13_ga$i/render_R2,"; done | sed 's/,$//'); DC=$(for i in 0 1 2 3; do printf "$FE/out/A13_dc$i/render_R2,"; done | sed 's/,$//')
$RUN $PY $C/a11_color.py --out $O/color.json --frames $W/data/shape_targets/frames --ann $W/data/fMRI-Shape/annotations --sets $SS --div ga=$GA dc=$DC \
  --pairs ga0-base ga1-base ga2-base ga3-base nb-base dc0-base dc1-base dc2-base dc3-base 2>&1 | grep -aE "^\[|DONE|Error"
echo "=== 색 끝 $(date '+%m-%d %H:%M:%S')"
$RUN $PY $C/a13_ana.py --fe $FE --app_npz $W/prism_a9/app_target_global.npz --test_list $W/data/fMRI-Shape/annotations/core_test_list.txt --clipdir $O/clip --a23 $O/a23/a23_perobj.json --out $O/ana.json 2>&1 | grep -aE "^\[|DONE|Error"
echo "=== A13_ANA_END $(date '+%m-%d %H:%M:%S')"
