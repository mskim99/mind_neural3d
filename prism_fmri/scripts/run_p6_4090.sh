#!/bin/bash
# P-6 (12-07 총괄 인계, 사용자 확인 13:25 "perceptive를 4090 0번에서 체크"): Perceptive 구현 검토 · 끄면 달라지나 — 추론만 (학습 · 생성 없음)
#  최종 인코더 = S-3 7명 체크포인트(4090 경로 사본 model_final_4090.pt). 7명 test 104 + train 200 → p6_perceptive_diag.py
#  GPU 0번(사용자 지정, 12-07 13:19부터 4090은 0 · 3번). 0번에 다른 사람 작업이 있으면 3번(우리 T-1 생성이 끝나 20 GB 넘게 빈 뒤), 둘 다 안 되면 기다림
# 사용: nohup bash ~/neuro3d_work/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_p6_4090.sh > ~/neuro3d_work/jhj/MinD-3D++/logs/p6.log 2>&1 < /dev/null & disown
SD=$(cd "$(dirname "$0")" && pwd); GPU=0 source $SD/common.sh || exit 1
O=$W/prism_p6; CK=$W/prism_full/aup_app_v384_noshapehead_semblock_nopatch_bank/model_final_4090.pt; mkdir -p $O
gpu_ok() { [ -z "$(CUDA_VISIBLE_DEVICES=$1 others_on_gpu)" ] && [ "$(nvidia-smi -i $1 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 20000 ]; }
while :; do g=""; for x in 0 3; do gpu_ok $x && { g=$x; break; }; done; [ -n "$g" ] && break
  echo "GPU 0 3 모두 다른 사람 작업 또는 사용 중 — 띄우지 않고 기다림 ($(date '+%m-%d %H:%M'))"; sleep 300; done
echo "=== P-6 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h) | GPU $g"
(cd $W/MinD-3D && CUDA_VISIBLE_DEVICES=$g $W/venv/bin/python $PR/p6_perceptive_diag.py --ckpt $CK --out $O)
echo "=== P6_END $(date '+%m-%d %H:%M:%S')"
