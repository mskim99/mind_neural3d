#!/bin/bash
# G-33 5090: 피험자 7 얼린 원본 8지표 다시 재기 — 12-13 19:46 tex.py가 같은 GPU의 학습과 겹쳐 OOM으로 멈춤(렌더 R2 104개는 끝나 있음)
#  tex.py만 다시(같은 인자) → run_eval.sh FE_SKIP_TEX=1(렌더 · tex 건너뛰고 dist · fpd · collect) → 평가 체인과 같은 out 복사
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh > /dev/null || exit 1
G=$W/prism_g33; F=/home/oem/jhj/fair_eval; V=$F/fair_eval; export FE_PY=$F/venv/bin/python TORCH_HOME=$F/torch_home FE_WORKERS=6
E=g33_s7_frz; O=$V/out/$E; S=$G/s7
wait_gpu_free g33redo
echo "TEX시작 $(date '+%H:%M:%S')"
CUDA_VISIBLE_DEVICES=0 $FE_PY $V/scripts/tex.py --pred $O/render_R2 --gt $V/gt_render/R2 --keys $O/keys.txt --out $O/tex_R2.json > $O/logs/tex_R2.log 2>&1 || { echo "TEX 실패"; tail -3 $O/logs/tex_R2.log; exit 1; }
echo "TEX끝 $(date '+%H:%M:%S')"
FE_SKIP_TEX=1 bash $V/run_eval.sh $E $S/yaw_frz/glb glb 0 > $F/logs/eval_${E}_redo.log 2>&1
echo "CV|$E | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $O/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(date '+%H:%M:%S')"
cp $O/values.txt $G/out/s7/values_frz.txt; cp $O/dist_perobj.csv $G/out/s7/dist_perobj_frz.csv && echo "OUT|$E"
