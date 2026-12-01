#!/bin/bash
# E-1 (12-01 사용자 확인 14:51, 학습 · 생성 없음): 평가 정답 이미지 (A) GT 메시 렌더(gt_render/R2, 지금 기준) 대 (B) 자극 영상 프레임(prism_e1/stimR2, 프레임 32k = 같은 카메라)
#  이미지 5지표(2-way · 10-way · LPIPS · PSNR · SSIM)만 평가 번들 tex.py 그대로, 정답 폴더만 바꿈. (B)는 흰 배경 프레임이라 --pred_white (tex.py 11-11 주석과 같음)
#  결과물: F-3 조향 있음(yaw_f3st_s01) · 기존 Ours(yaw_fullausvp_s01) · MinD-3D sub01(5090 preds, objY — 렌더부터 run_eval.sh). MinD-3D++ 공개 가중치 결과는 5090에 없음(Pro6000)
#  물체 나눔: 자극 물체 전체 색이 자홍(purple)인 28개 · 아닌 76개 (keys_purple.txt · keys_nonpurple.txt, n-way 후보도 그 안에서)
source "$(dirname "$0")/common.sh" || exit 1
E=$W/prism_e1; F=/home/oem/jhj/fair_eval; V=$F/fair_eval; PY=$F/venv/bin/python; export FE_PY=$PY FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home
mkdir -p $E/tex
[ -f $V/out/e1_mind3d_sub01/tex_R2.json ] || bash $V/run_eval.sh e1_mind3d_sub01 $F/preds/mind3d_sub01 objY 0 > $F/logs/eval_e1_mind3d_sub01.log 2>&1
for s in yaw_f3st_s01 yaw_fullausvp_s01 e1_mind3d_sub01; do O=$V/out/$s
  for ks in all purple nonpurple; do K=$O/keys.txt; [ $ks = all ] || K=$E/keys_$ks.txt
    [ -f $E/tex/${s}_A_$ks.json ] || { [ $ks = all ] && [ -f $O/tex_R2.json ] && cp $O/tex_R2.json $E/tex/${s}_A_$ks.json || $PY $V/scripts/tex.py --pred $O/render_R2 --gt $V/gt_render/R2 --keys $K --out $E/tex/${s}_A_$ks.json > /dev/null 2>&1; }
    [ -f $E/tex/${s}_B_$ks.json ] || $PY $V/scripts/tex.py --pred $O/render_R2 --gt $E/stimR2 --keys $K --out $E/tex/${s}_B_$ks.json --pred_white > /dev/null 2>&1
    echo "E1|$s|$ks|A $(cat $E/tex/${s}_A_$ks.json | tr -d '\n ' | cut -c1-140)|B $(cat $E/tex/${s}_B_$ks.json | tr -d '\n ' | cut -c1-140)"
  done; done
echo "=== E1_DONE $(date +%H:%M:%S)"
