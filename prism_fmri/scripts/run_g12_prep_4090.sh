#!/bin/bash
# G-12 ① 정답 준비 (12-07 총괄 인계, 사용자 확인 22:17): train 1,300 + test 104 물체 × 6뷰(vframes 2 ~ 7 = 영상 프레임 38 · 58 · 77 · 96 · 115 · 134) DINOv2 조건 토큰
#  G-11과 같은 전처리(trellis_tools dino: min(RGB) < 235 alpha → preprocess_image → get_cond), fp16 [1374, 1024] → prism_g12/dv/v<k>/<uid>.npy
# 사용: nohup bash run_g12_prep_4090.sh <GPU> > $W/logs/g12_prep.log 2>&1 &
SD=$(cd "$(dirname "$0")" && pwd); GPU=$1 source $SD/common.sh || exit 1
G=$W/prism_g12; TR=$MG/repo/third_party/TRELLIS; VF=$W/data/shape_targets/vframes; mkdir -p $G/logs
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
[ -z "$(others_on_gpu)" ] || { echo "GPU $1에 다른 사람 — 멈춤"; exit 1; }
echo "=== G-12 정답 준비 시작 $(date '+%m-%d %H:%M:%S') | GPU $1 | 디스크 $(df -h $W | tail -1 | awk '{print $4}')"
for k in 2 3 4 5 6 7; do
  [ $(df -BG $W | tail -1 | awk '{print $4}' | tr -d G) -ge 8 ] || { echo "디스크 8 GB 밑 — 멈춤"; exit 1; }
  mgpy $PR/trellis_tools.py dino --trellis_repo $TR --frames $VF --view $k --out $G/dv/v$k 2>&1 | grep -aE "DINO_DONE|Error|\[dino"
  echo "DINO|v$k|$(ls $G/dv/v$k/*.npy | wc -l)|$(date '+%H:%M:%S')"; done
echo "=== G12_PREP_DONE $(date '+%m-%d %H:%M:%S') | $(du -sh $G/dv | cut -f1)"
