#!/bin/bash
# E-1 (A′) 대조 (총괄 16:24): GT 렌더(gt_render/R2, 투명 배경)를 흰 배경에 합성한 RGB 폴더 prism_e1/gtR2_white + 예측도 흰 배경(--pred_white)
#  → A → A′ = 배경색 몫, A′ → B = 정답 출처(GT 렌더 → 자극 프레임) 몫. 세트 · 물체 나눔은 run_e1.sh와 같음, MinD-3D++ 저자 결과는 run_e1_mpp.sh 뒤
source "$(dirname "$0")/common.sh" || exit 1
E=$W/prism_e1; F=/home/oem/jhj/fair_eval; V=$F/fair_eval; PY=$F/venv/bin/python
[ -d $E/gtR2_white ] || $PY - $V/gt_render/R2 $E/gtR2_white <<'PY'
import os, sys
from PIL import Image
S, O = sys.argv[1:3]; n = 0
for u in sorted(os.listdir(S)):
    os.makedirs(f'{O}/{u}', exist_ok=True)
    for f in os.listdir(f'{S}/{u}'):
        im = Image.open(f'{S}/{u}/{f}').convert('RGBA'); bg = Image.new('RGBA', im.size, (255, 255, 255, 255)); bg.paste(im, (0, 0), im); bg.convert('RGB').save(f'{O}/{u}/{f}'); n += 1
print('GT_WHITE', n)
PY
run() { local s=$1 O=$V/out/$1
  for ks in all purple nonpurple; do K=$O/keys.txt; [ $ks = all ] || K=$E/keys_$ks.txt
    [ -f $E/tex/${s}_Aw_$ks.json ] || $PY $V/scripts/tex.py --pred $O/render_R2 --gt $E/gtR2_white --keys $K --out $E/tex/${s}_Aw_$ks.json --pred_white > /dev/null 2>&1
    echo "E1AW|$s|$ks|$(cat $E/tex/${s}_Aw_$ks.json | tr -d '\n ' | cut -c1-140)"; done; }
for s in yaw_f3st_s01 yaw_fullausvp_s01 e1_mind3d_sub01; do run $s; done
until grep -q E1_MPP_DONE $W/logs/e1_mpp.log 2>/dev/null; do sleep 60; done; run e1_mpp_sub01
echo "=== E1_AW_DONE $(date +%H:%M:%S)"
