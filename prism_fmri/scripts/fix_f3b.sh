#!/bin/bash
# F-3 다시 하기 뒤 확인 (11-30 16:3x): fix_f3.sh가 끝난 뒤 8번 조향 있음 8지표(values.txt)가 없으면(B-0 인코딩 2병렬과 겹쳐 LPIPS OOM)
#  B-0 인코딩이 끝나고 GPU 0 남은 메모리 16 GB가 되면 run_eval.sh 다시(렌더 그대로). 끝나면 prism_f3/FIX2_DONE (B-0 학습이 이것을 기다림)
GPU=0 source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/common.sh" || exit 1
F=$W/prism_f3; FE=/home/oem/jhj/fair_eval; V=$FE/fair_eval; export FE_PY=$FE/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$FE/torch_home
until [ -f $F/FIX_DONE ]; do sleep 30; done
for n in 07 08; do E=yaw_f3st_s$n
  if [ ! -s $V/out/$E/values.txt ]; then
    while pgrep -f "b0/b0_encode.py" > /dev/null; do sleep 30; done
    until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 16000 ]; do sleep 30; done
    echo "=== $E 8지표 다시 $(date +%H:%M:%S)"; bash $V/run_eval.sh $E $F/st_s$n/yawg glb 0 > $FE/logs/eval_${E}_fix2.log 2>&1
  fi
  echo "CV|st_s$n | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/$E/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
done
touch $F/FIX2_DONE; echo "=== F3_FIX2_DONE $(date +%H:%M:%S)"
