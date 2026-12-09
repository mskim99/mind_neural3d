#!/bin/bash
# G-20k-all 4090 평가 (피험자 1 · 5090 evalset own 모드와 같은 절차): 자기 토큰 12방위 yawsel → yaw_apply → run_eval(8지표) → CLIP 범주(d1_clip) → 밝기(a17_lstat)
#  CPU 우리 몫 절반(taskset 5-9,15-19 · nice 10 · ionice), Blender -t 4(run_eval) · -t 5(yawsel 렌더). 피험자 순서대로, s<N>/GEN_DONE을 기다림
# 12-09 22:20 고침: yawsel에 --trellis_repo(기본값이 5090 경로라 4090에서 trellis 못 찾음). OLD_PID가 끝날 때까지 기다림
# 사용: OLD_PID=<pid> GPU=<0|3> SUBS="2 5 7" nohup bash eval_g20k_4090.sh > <로그> 2>&1 &
J=/home/jhj/neuro3d_work/jhj; W=$J/MinD-3D++; K=$W/prism_g20k; PR=$W/mind_neural3d/prism_fmri; MG=$J/meshgen_tools; FE=$J/fair_eval; V=$FE/fair_eval
source $PR/scripts/common.sh > /dev/null; export CUDA_VISIBLE_DEVICES=$GPU
export FE_PY=$FE/venv/bin/python FE_BLENDER=$J/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$FE/torch_home FE_WORKERS=5 FE_THREADS=5 OMP_NUM_THREADS=5
CPU="taskset -c 5-9,15-19 nice -n 10 ionice -c2 -n7"; PY=$W/venv/bin/python
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
while [ -d /proc/${OLD_PID:-0} ]; do sleep 20; done; echo "이전 평가 스크립트 끝남 — 시작 $(date +%H:%M:%S)"
for n in $SUBS; do D=$K/s$n; E=g20k_s$n; G=$D/gen/s3_b06; TK=$D/infer/sub-000${n}_keep/tokens; Y=$D/yaw; mkdir -p $Y $D/clip $D/out
  until [ -f $D/GEN_DONE ]; do sleep 60; done; [ -f $D/out/EVAL_DONE ] && continue
  bad=$(cd $G && sha256sum -c --quiet glb.sha256 2>&1 | wc -l); echo "SET|$E|GLB $(ls $G/*/*.glb | wc -l)|sha 불일치 $bad|$(date +%H:%M:%S)"; [ $bad -eq 0 ] || continue
  if [ ! -f $Y/yawsel.json ]; then ls $G/*/*.glb > $Y/list.txt
    $CPU $FE_BLENDER -b -t 5 -P $V/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
      --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -5
    mgpy $PR/trellis_tools.py yawsel --trellis_repo $MG/repo/third_party/TRELLIS --frames $Y/render --pred $TK --out $Y --nview 12 | grep -E "YAWSEL_DONE|Error|없음"; fi
  [ -f $Y/yawsel.json ] || { echo "SET|$E|yawsel 없음 — 건너뜀"; continue; }
  [ $(ls $D/yawg/*/*.glb 2>/dev/null | wc -l) -ge 104 ] || $CPU $PY $PR/yaw_apply.py --glb $G --sel $Y/yawsel.json --out $D/yawg | grep -o "YAWAPPLY_DONE [0-9]*개"
  [ -f $V/out/$E/values.txt ] || $CPU bash $V/run_eval.sh $E $D/yawg glb $GPU > $D/out/eval.log 2>&1
  mgpy $PR/d1_clip.py --out $D/clip --dirs s3_b06=$V/out/$E/render_R2 2>&1 | grep -aE "CLIP_DONE|Error" | tail -1
  cp $V/out/$E/values.txt $D/out/values.txt; cp $V/out/$E/dist_perobj.csv $D/out/dist_perobj.csv; $CPU $PY $PR/scripts/a17_lstat.py $V/out/$E/render_R2 --json $D/out/L.json
  echo "CV|$E | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $D/out/values.txt | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"; touch $D/out/EVAL_DONE
done
echo "G20K_EVAL4090_DONE $(date +%H:%M:%S)"
