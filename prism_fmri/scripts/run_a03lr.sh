#!/bin/bash
# A03 ③ 짧은 학습 (총괄 12-15 14:03): 외형 LoRA lr별 500 step — 학습 손실 · 고정 검증 손실이 내려가는지. 5090 첫 학습과 같은 설정(r 64, bs 4 × 누적 2, EMA 0.999)에서 lr만 바꿈
# 사용: GPU=3 LRS="1e-5 3e-5" XF=cutlass TAG=… nohup bash run_a03lr.sh > log 2>&1 &   (LRS 여러 개면 같은 GPU에서 동시에)
W=~/neuro3d_work/jhj/MinD-3D++; MG=~/neuro3d_work/jhj/meshgen_tools; A=$W/prism_a03; PR=$W/mind_neural3d/prism_fmri
export CUDA_VISIBLE_DEVICES=$GPU A03_XF=${XF:-cutlass}
cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1
others() { nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | while IFS=', ' read pid u; do [ "$u" = "$(nvidia-smi -i $GPU --query-gpu=uuid --format=csv,noheader)" ] && [ "$(ps -o user= -p $pid 2>/dev/null)" != "jhj" ] && echo $pid; done; }
[ -n "$(others)" ] && { echo "GPU $GPU에 다른 사람 프로세스 — 안 띄움"; exit 1; }
echo "=== A03 lr 짧은 학습 GPU $GPU lr $LRS xformers $A03_XF 시작 $(date '+%m-%d %H:%M:%S') 코드 $(md5sum $PR/a03_slat_train.py | cut -c1-8)"
for lr in $LRS; do
  O=$A/lr/${TAG:-xf_$A03_XF}_lr$lr; mkdir -p $O
  taskset -c 5-9,15-19 nice -n 10 ionice -c2 -n7 python $PR/a03_slat_train.py --trellis_repo $MG/repo/third_party/TRELLIS --tok $W/prism_g28/feat/sub-0001/train --z $A/lat150 \
    --train_list $A/diag/v0/train_keep.txt --val_list $A/diag/v0/val_keep.txt --out $O --lr $lr --steps 500 --val_every 250 ${EXTRA} > $O/train.log 2>&1 &
done
wait; echo "=== 끝 $(date '+%m-%d %H:%M:%S')"; for lr in $LRS; do echo "--- lr $lr"; cat $A/lr/${TAG:-xf_$A03_XF}_lr$lr/train_log.csv; done
