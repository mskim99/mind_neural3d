#!/bin/bash
# A15 ② 정정 (총괄 12-18 02:56, 사용자 02:54 "정성 결과 선정"): MinD-3D++ 저자 공개 결과 피험자 1만 — 8지표 없이 R2 카메라 렌더 + CLIP 범주
#  렌더 = run_eval.sh의 R2와 같은 인자(objZ: --obj_up Z, 1024², 거리 1.5 · FOV 56 · 고도 30 · 방위 0 ~ 300 60° 간격, Area 8000) — CLIP은 Base와 같이 6뷰 평균, 정성은 0번 뷰
SD=$(cd "$(dirname "$0")/.." && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=0
F=/home/oem/jhj/fair_eval; FE=$F/fair_eval; FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
E=$W/prism_e1; A=$W/prism_a15/mpp; mkdir -p $A/logs
[ -d $E/shape_sub01 ] || (cd $E && tar xf shape_sub01.tar --exclude='*/._*')
awk -F/ -v d="$E/shape_sub01" 'NF{u=$2; sub(/\r$/,"",u); print d"/"u".obj"}' $FE/core_test_list.txt > $A/list_s1.txt
echo "=== MinD-3D++ 피험자 1 렌더 $(date '+%m-%d %H:%M:%S') | obj $(while read p; do [ -f $p ] && echo x; done < $A/list_s1.txt | wc -l) / 104"
wait_gpu_free a15m
$FE_BLENDER -b -t 4 -P $FE/scripts/render.py -- --list $A/list_s1.txt --out_root $A/r2_s1 --res 1024 --light 8000 --camera_dist 1.5 --fov 56 --views 0:30,60:30,120:30,180:30,240:30,300:30 --obj_up Z 2>&1 | grep -E "FAIL|DONE" > $A/logs/r2_s1.log
echo "R2|$(ls $A/r2_s1/*/0.png | wc -l) / 104|$(date '+%m-%d %H:%M:%S')"
mgpy $PR/d1_clip.py --out $A/clip --dirs A15_mpp_s1=$A/r2_s1 > $A/logs/clip_s1.log 2>&1; tail -1 $A/logs/clip_s1.log
echo "=== A15_MPP1_DONE $(date '+%m-%d %H:%M:%S')"
