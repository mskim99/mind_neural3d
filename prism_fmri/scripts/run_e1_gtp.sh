#!/bin/bash
# (12-04 이름: 12-01 E-1(run_e1.sh · prism_e1 = 자극 프레임을 정답으로)과 겹치지 않게 run_e1_gtp.sh · prism_e1_gtp)
# E-1 (12-04, 5090 GPU 0, 총괄 인계 · 사용자 확인 17:16, 서버로 옮김 17:4x): 평가 GT를 자극과 같은 겉모습(텍스처 깨진 판)으로 — 확인만 (번들 · 기준 문서 안 덮어씀)
#  ① GT′ = 평가 GT 메시(eval_gt_shape/ShapeNetCore_sub01, 지금 R2를 만든 메시)에서 텍스처 이미지 파일만 뺀 사본 → Blender가 이미지를 못 찾아 그 재질을 자홍으로 칠함(자극이 깨진 방식)
#     렌더 설정은 R2 그대로 (fair_eval run_eval.sh: 거리 1.5 · FOV 56 · 방위 0 ~ 300 60° · 고도 30 · Area 8000 · 1024²)
#     대조: 텍스처 그대로 같은 메시 3개도 렌더 → 번들 R2와 같은 그림인지 (서버 렌더 재현성)
#  ② 같은 예측 렌더(MinD-3D++ 저자 1번 = out/e1_mpp_sub01, 우리 1번 기준 행 = out/a4_s1_p1 A-4 쌍 1)를 GT 두 개(R2 · GT′)에 대해 tex.py 그대로
#     물체 묶음 3가지: 전체 104 · 자극에서 자홍(A-10 L1′ 자홍색) 27 · 아닌 것 77  (n-way는 묶음 안에서 짝을 뽑음)
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_e1_gtp.sh > /home/oem/jhj/MinD-3D++/logs/e1_gtp.log 2>&1 < /dev/null & disown
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
A=$W/prism_e1_gtp; F=/home/oem/jhj/fair_eval; V=$F/fair_eval; G=$W/eval_gt_shape/ShapeNetCore_sub01; BL=$W/tools/blender-4.2.3-linux-x64/blender
export TORCH_HOME=$F/torch_home; FPY=$F/venv/bin/python; mkdir -p $A/meshes_notex $A/tex $A/logs
for f in $W/keys_all.txt $W/keys_mag.txt $W/keys_nonmag.txt; do [ -f $f ] || { echo "없음 $f"; exit 1; }; cp $f $A/; done
echo "=== E-1 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h) | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음"}')"
# ① 메시 사본 (models/만, images/ 뺌)
for d in $G/*/*; do c=$(basename $(dirname $d)); u=$(basename $d); mkdir -p $A/meshes_notex/$c/$u; cp -r $d/models $A/meshes_notex/$c/$u/; done
ls -d $A/meshes_notex/*/*/models/model_normalized.obj > $A/list_notex.txt
ls -d $G/*/*/models/model_normalized.obj | head -3 > $A/list_full3.txt
echo "MESH|$(wc -l < $A/list_notex.txt)개 · 이미지 뺀 수 $(find $G -path '*/images/*' -type f | wc -l)"
wait_gpu_free e1_render
RA="--res 1024 --light 8000 --camera_dist 1.5 --fov 56 --views 0:30,60:30,120:30,180:30,240:30,300:30 --name shapenet"
$BL -b -t 4 -P $V/scripts/render.py -- --list $A/list_full3.txt --out_root $A/full3 $RA 2>&1 | grep -E "FAIL|DONE" | tail -2
echo "GTP|start|$(date +%H:%M:%S)"
$BL -b -t 4 -P $V/scripts/render.py -- --list $A/list_notex.txt --out_root $A/gt_render_Rs $RA 2>&1 | grep -E "FAIL|DONE|^\[" > $A/logs/render_Rs.log
echo "GTP|done|$(ls $A/gt_render_Rs | wc -l)개 · $(find $A/gt_render_Rs -name '*.png' | wc -l)장|$(date +%H:%M:%S)"
# ② 지표
for p in e1_mpp_sub01 a4_s1_p1; do for g in R2 Rs; do for k in all mag nonmag; do
  gd=$V/gt_render/R2; [ $g = Rs ] && gd=$A/gt_render_Rs
  $FPY $V/scripts/tex.py --pred $V/out/$p/render_R2 --gt $gd --keys $A/keys_$k.txt --out $A/tex/${p}_${g}_${k}.json > $A/logs/tex_${p}_${g}_${k}.log 2>&1
  echo "TEX|$p|$g|$k|$(tail -c 300 $A/tex/${p}_${g}_${k}.json 2>/dev/null | tr -d ' \n')|$(date +%H:%M:%S)"
done; done; done
(cd $W && tar cf $A/e1.tar prism_e1_gtp/tex prism_e1_gtp/full3 prism_e1_gtp/gt_render_Rs prism_e1_gtp/logs prism_e1_gtp/keys_*.txt)
echo "=== E1_ALL_DONE $(date +%H:%M:%S) | $(ls -la $A/e1.tar | awk '{print $5}') B"
