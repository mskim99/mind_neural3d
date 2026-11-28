#!/bin/bash
# P-5 APAC 평가만 다시 (11-29, Pro6000 GPU 1): run_p5_eval.sh에서 APAC 지표가 dist.py에서 멈춤
#  원인: APAC 옆 번들 fair_eval_ref_apac/gt_pc 링크가 지워진 fair_eval_v2/gt_pc_y를 가리킴 (11-24 정리 뒤 깨짐)
#  ① 기준 번들 fair_eval_ref의 gt_pc · fpd 실제 경로로 링크를 다시 걺 (같은 정답 파일 = 5090과 지문 같은 것) — 목록 220개 정답이 다 있는지 먼저 확인, 없으면 멈춤
#  ② 방향 보정까지 끝난 GLB(prism_yaw/<모델>_APAC220/glb)로 형태 지표만 (FE_SKIP_TEX=1, 생성 · 렌더 다시 안 함)
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_p5_apac.sh > /home/oem/jhj/MinD-3D++/logs/p5_apac.log 2>&1 < /dev/null & disown
GPU=1 source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/common.sh" || exit 1
GPU=1; export CUDA_VISIBLE_DEVICES=1; PY=$W/venv/bin/python
FER=$W/fair_eval_ref; FEA=$W/fair_eval_ref_apac; export FE_PY=$PY TORCH_HOME=$W/cache/torch FE_SKIP_TEX=1
G=$(readlink -f $FER/gt_pc); P=$(readlink -f $FER/fpd)
n=$(grep -c . $FEA/core_test_list.txt); m=$(while IFS=/ read s u; do u=${u%$'\r'}; [ -n "$u" ] && { [ -f $G/P2/$u.npy ] || echo x; }; done < $FEA/core_test_list.txt | wc -l)
echo "=== P-5 APAC 다시 $(date +%H:%M:%S) | 정답 $G (파일 $(find -L $G -type f | wc -l)개) · 목록 $n개 중 정답 없음 $m"
[ "$n" = 220 ] && [ "$m" = 0 ] && [ -f $P/pointnet_fpd.pth ] || { echo "정답 · 목록 · fpd 확인 실패 → 멈춤"; exit 1; }
ln -sfn $G $FEA/gt_pc; ln -sfn $P $FEA/fpd; echo "링크: $(readlink $FEA/gt_pc) · $(readlink $FEA/fpd)"
wait_gpu_free p5_apac
for k in p5bank p5temp; do
  I=$W/prism_yaw/${k}_APAC220/glb; echo "--- $k GLB $(ls $I/*/*.glb 2>/dev/null | wc -l)/220 $(date +%H:%M:%S)"
  bash $FEA/run_eval.sh yaw_${k}_APAC220 $I glb 1 > $W/logs/yawv2_${k}_APAC220_redo.log 2>&1
  grep -aE "^(CD|EMD|FPD)	|EVAL_DONE" $W/logs/yawv2_${k}_APAC220_redo.log || { echo "$k 실패:"; tail -5 $W/logs/yawv2_${k}_APAC220_redo.log; }
done
cd $W && tar cf prism_p5/p5_apac_pack.tar $(ls fair_eval_ref_apac/out/yaw_p5*_APAC220/values.txt 2>/dev/null)
echo "=== P5_APAC_DONE $(date +%H:%M:%S) | $(ls -la prism_p5/p5_apac_pack.tar | awk '{print $5}') 바이트"
