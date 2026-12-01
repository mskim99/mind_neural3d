#!/bin/bash
# E-1 추가 행 (총괄 15:10, 사용자 확인 15:08): MinD-3D++ 저자 공개 생성 결과 sub01 (HF Fudan-fMRI/MinD-3DPP-Results shape_sub01.tar, 로컬 원본 복사 → prism_e1/shape_sub01, InstantMesh z-up → objZ)
#  평가 번들 그대로(objZ 고정 축 · R2 6뷰 렌더) → (A) GT 렌더 · (B) 자극 프레임(--pred_white) 이미지 5지표, 전체 · 자홍 · 비자홍. run_e1.sh가 끝난 뒤 시작 (CPU 렌더 겹치지 않게)
source "$(dirname "$0")/common.sh" || exit 1
E=$W/prism_e1; F=/home/oem/jhj/fair_eval; V=$F/fair_eval; PY=$F/venv/bin/python; export FE_PY=$PY FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home
until grep -q E1_DONE $W/logs/e1.log 2>/dev/null; do sleep 60; done
S=e1_mpp_sub01; O=$V/out/$S
[ -f $O/tex_R2.json ] || bash $V/run_eval.sh $S $E/shape_sub01 objZ 0 > $F/logs/eval_$S.log 2>&1
for ks in all purple nonpurple; do K=$O/keys.txt; [ $ks = all ] || K=$E/keys_$ks.txt
  [ -f $E/tex/${S}_A_$ks.json ] || { [ $ks = all ] && cp $O/tex_R2.json $E/tex/${S}_A_$ks.json || $PY $V/scripts/tex.py --pred $O/render_R2 --gt $V/gt_render/R2 --keys $K --out $E/tex/${S}_A_$ks.json > /dev/null 2>&1; }
  [ -f $E/tex/${S}_B_$ks.json ] || $PY $V/scripts/tex.py --pred $O/render_R2 --gt $E/stimR2 --keys $K --out $E/tex/${S}_B_$ks.json --pred_white > /dev/null 2>&1
  echo "E1|$S|$ks|A $(cat $E/tex/${S}_A_$ks.json | tr -d '\n ' | cut -c1-140)|B $(cat $E/tex/${S}_B_$ks.json | tr -d '\n ' | cut -c1-140)"
done
echo "CV|$S | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $O/values.txt 2>/dev/null | tr -s ' \t\n' ' ')"
echo "=== E1_MPP_DONE $(date +%H:%M:%S)"
