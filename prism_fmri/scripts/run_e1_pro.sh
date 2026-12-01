#!/bin/bash
# E-1 Pro6000 몫 (12-01, 총괄 인계 · 사용자 확인 14:51, 학습 · 생성 없음): 평가 정답 이미지 (A) GT 메시 렌더(fair_eval_ref/gt_render/R2) 대 (B) 자극 영상 프레임(prism_e1/stimR2)
#  run_e1.sh(5090)와 같은 식: 평가 번들 tex.py 그대로, 정답 폴더만 바꿈, (B)는 --pred_white. 물체 나눔 all · purple(28) · nonpurple(76) (data/e1/keys_*.txt)
#  세트: S-1 1번 조향 있음(yaw_s1st_s1, render_R2 남아 있음). MinD-3D++ 공개 가중치 결과물은 Pro6000에 없음(11-30 정리 전부터 out에 없음) → 이 스크립트에서 뺌
#  SETS로 다른 세트를 줄 수 있음 (render_R2가 남은 것만: 11-30 디스크 정리로 fullausvp 말고는 대부분 지워짐)
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_e1_pro.sh > /home/oem/jhj/MinD-3D++/logs/e1_pro.log 2>&1 < /dev/null & disown
GPU=1 source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/common.sh" || exit 1
GPU=1; export CUDA_VISIBLE_DEVICES=1; PY=$W/venv/bin/python; V=$W/fair_eval_ref; E=$W/prism_e1; K=$PR/data/e1; export TORCH_HOME=$W/cache/torch
SETS=${SETS:-"yaw_s1st_s1"}; mkdir -p $E/tex
for f in $V/scripts/tex.py $E/stimR2 $K/keys_purple.txt $K/keys_nonpurple.txt; do [ -e $f ] || { echo "없음 $f"; exit 1; }; done
grep -q pred_white $V/scripts/tex.py || { echo "tex.py에 --pred_white 없음"; exit 1; }
echo "=== E-1 Pro6000 시작 $(date +%H:%M:%S) | 세트 $SETS | tex.py md5 $(md5sum $V/scripts/tex.py | cut -c1-12) | 자극 프레임 $(ls $E/stimR2 | wc -l)"
wait_gpu_free e1_pro
for s in $SETS; do O=$V/out/$s
  [ $(ls $O/render_R2 2>/dev/null | wc -l) -ge 104 ] || { echo "렌더 없음 $O/render_R2 — 건너뜀"; continue; }
  for ks in all purple nonpurple; do KK=$O/keys.txt; [ $ks = all ] || KK=$K/keys_$ks.txt
    [ -f $E/tex/${s}_A_$ks.json ] || { [ $ks = all ] && [ -f $O/tex_R2.json ] && cp $O/tex_R2.json $E/tex/${s}_A_$ks.json || $PY $V/scripts/tex.py --pred $O/render_R2 --gt $V/gt_render/R2 --keys $KK --out $E/tex/${s}_A_$ks.json > $W/logs/e1_tex_${s}_A_$ks.log 2>&1; }
    [ -f $E/tex/${s}_B_$ks.json ] || $PY $V/scripts/tex.py --pred $O/render_R2 --gt $E/stimR2 --keys $KK --out $E/tex/${s}_B_$ks.json --pred_white > $W/logs/e1_tex_${s}_B_$ks.log 2>&1
    echo "E1|$s|$ks|A $(tr -d '\n ' < $E/tex/${s}_A_$ks.json 2>/dev/null | cut -c1-160)|B $(tr -d '\n ' < $E/tex/${s}_B_$ks.json 2>/dev/null | cut -c1-160)|$(date +%H:%M:%S)"
  done; done
cd $W && tar cf $E/e1_pro.tar prism_e1/tex
echo "=== E1_PRO_DONE $(date +%H:%M:%S) | $(ls -la $E/e1_pro.tar | awk '{print $5}')"
