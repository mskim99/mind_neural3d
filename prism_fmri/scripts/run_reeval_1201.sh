#!/bin/bash
# 12-01 밤 (S-2 · S-3): 8지표가 빈 값으로 끝난 두 건 다시 재기 — Blender 렌더가 중간에 끊겨(render_R2 15 · 10 / 104) tex.py가 PNG를 못 찾음
#  yaw_s2st_s1 = S-2 1번 조향 있음 (prism_s2/s1/yawg) · yaw_br_s3_s6 = S-3 6번 조향 없음 (prism_yaw/br_s3_s6/glb)
#  옛 out 폴더(반쯤 된 렌더)는 사용자가 먼저 지움 — 남아 있으면 멈춤. 끝나면 S-2 1번 묶음(s2_s01.tar)을 values_st 넣어 다시 만듦
#  S-3 6번 values_ns는 run_s3.sh가 6번 조향 평가 끝에 복사하므로 그 전에 끝나면 자동으로 들어감
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_reeval_1201.sh > /home/oem/jhj/MinD-3D++/logs/reeval_1201.log 2>&1 < /dev/null & disown
GPU=1 source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/common.sh" || exit 1
GPU=1; export CUDA_VISIBLE_DEVICES=1; PY=$W/venv/bin/python
FE2=$W/fair_eval_ref; export FE_PY=$PY FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender FE_WORKERS=8 FE_THREADS=8 TORCH_HOME=$W/cache/torch
for x in "yaw_s2st_s1:$W/prism_s2/s1/yawg" "yaw_br_s3_s6:$W/prism_yaw/br_s3_s6/glb"; do
  N=${x%%:*}; P=${x#*:}; O=$FE2/out/$N
  [ -f $O/values.txt ] && { echo "이미 있음 $N"; continue; }
  [ -d $O ] && { echo "옛 폴더 남음 $O — 지운 뒤 다시"; exit 1; }
  [ $(ls $P/*/*.glb 2>/dev/null | wc -l) -ge 104 ] || { echo "GLB 부족 $P"; exit 1; }
  echo "=== $N 시작 $(date +%H:%M:%S)"; wait_gpu_free re_$N
  bash $FE2/run_eval.sh $N $P glb 1 > $W/logs/eval_$N.log 2>&1
  echo "CV|$N | 렌더 $(ls $O/render_R2 2>/dev/null | wc -l)/104 | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $O/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
  [ -f $O/values.txt ] || { echo "또 실패 $N — logs/eval_$N.log · $O/logs"; tail -3 $O/logs/tex_R2.log; }
done
S=$W/prism_s2/s1
if [ -f $FE2/out/yaw_s2st_s1/values.txt ]; then cp $FE2/out/yaw_s2st_s1/values.txt $S/values_st.txt
  (cd $W && tar cf prism_s2/s2_s01.tar prism_s2/s1/{steer.json,components.npz,prompt_text.json,yawsel.json,values_ns.txt,values_st.txt,react,diag})
  echo "S2 1번 묶음 다시 $(ls -la $W/prism_s2/s2_s01.tar | awk '{print $5}')"; fi
echo "=== REEVAL_DONE $(date +%H:%M:%S)"
