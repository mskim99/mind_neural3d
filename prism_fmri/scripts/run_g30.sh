#!/bin/bash
# G-30 (12-12, 총괄 인계 · 사용자 확인 20:42): 찢어짐 원인 가르기 — 점유 7종을 같은 텍스트판 외형 단계에 넣는 무학습 대조 (피험자 1, 검증 물체 20개)
#  occ  : 공식 점유(Open3D, meshgen venv) · 점 20만 · 겉면 → TRELLIS 좌표 packbits ($G/occ/<종류>/<uid>.npy)
#  ss   : 피험자 1 fMRI 토큰(학습 쪽 토큰, 검증 물체) → 1단계만 seed 42: 얼린 · fMRI 토큰 조건 LoRA(g28 ㉯ best) · 같은 LoRA 세기 0.5 · GT 그림 조건 LoRA(G-27 best)
#  stats: 점유 통계 (공식 대비)
#  app  : 7종 각각 --occ_in으로 1단계 건너뛰고 외형 단계만, 문장 "a {GT 범주}", 조향 없음(검증 물체는 학습 쪽이라 조향 값이 없음), seed 42,
#         --slat_dense_noise 1(같은 칸 = 같은 noise) · --save_raw 1(원시 메시 ply) → $G/app/<종류>/<uid>/{<uid>.glb, <uid>_raw.ply}
# 사용: nohup bash .../scripts/run_g30.sh occ ss stats app > /home/oem/jhj/MinD-3D++/logs/g30.log 2>&1 < /dev/null & disown
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
G=$W/prism_g30; D=$W/prism_g29/g28; TOK=$D/feat/sub-0001/train/tokens; TM=microsoft/TRELLIS-text-base; UL=$G/uids.txt
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
declare -A FT=([frz]="" [lora]="--ss_ft $D/ft_b/ft_best.pt" [lora05]="--ss_ft $D/ft_b/ft_best.pt --ss_ft_mix 0.5" [gtlora]="--ss_ft $W/prism_g27/ft/ft_best.pt")
echo "=== G-30 $* 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h)"
for st in "$@"; do case $st in
occ)   mgpy $PR/g30_occ.py make $UL $G/meshes $W/data/shape_targets/voxels $D/tgt_surf/voxels $G/occ | tail -3 ;;
ss)
  wait_gpu_free g30ss
  for k in frz lora lora05 gtlora; do
    mgpy $PR/trellis_tools.py gen --pred $TOK --gen_names $UL --ss_only 1 --seed 42 ${FT[$k]} --out $G/ss/$k 2>&1 | grep -aE "GEN_DONE|형상 flow|Error|Traceback" | cut -c1-160
    mkdir -p $G/occ/$k; for u in $(cat $UL); do cp $G/ss/$k/$u/occ.npy $G/occ/$k/$u.npy; done
    echo "SS|$k|$(ls $G/occ/$k | wc -l)/20|$(date +%H:%M:%S)"
  done ;;
stats) mgpy $PR/g30_occ.py stats $UL $G/occ $G/occ_stats.json $G/objects.txt ;;
app)
  wait_gpu_free g30app
  for k in off p200k surf frz lora lora05 gtlora; do
    mgpy $PR/trellis_tools.py gen --pred $TOK --gen_names $UL --occ_in $G/occ/$k --slat_text $G/prompts.json --text_model $TM --seed 42 --slat_dense_noise 1 --save_raw 1 --out $G/app/$k 2>&1 | grep -aE "GEN_DONE|텍스트판|Error|Traceback|없음" | cut -c1-200
    echo "APP|$k|glb $(ls $G/app/$k/*/*.glb 2>/dev/null | wc -l) · raw $(ls $G/app/$k/*/*_raw.ply 2>/dev/null | wc -l)/20|$(date +%H:%M:%S)"
  done
  cd $W && tar cf $G/g30.tar prism_g30/app prism_g30/occ prism_g30/occ_stats.json && echo "TAR|$G/g30.tar|$(du -h $G/g30.tar | cut -f1)" ;;
*) echo "모르는 단계 $st"; exit 1;;
esac; echo "STAGE_DONE|$st|$(date +%H:%M:%S)"; done
echo "=== G30_DONE $* $(date '+%m-%d %H:%M:%S')"
