#!/bin/bash
# A03 ④ 재학습 (총괄 12-15 14:03, 원인 분석 ③ 뒤 lr 1e-5): KIND=app(외형, 조건 = 자기 토큰) | sh(범주 안 섞기 seed 0) — 4,000 step, 나머지 설정은 5090 첫 학습과 같음
# 사용: GPU=0 KIND=app LR=1e-5 WAITFOR=<이 파일 생기면 시작> nohup bash run_a03ft.sh > log 2>&1 &
W=~/neuro3d_work/jhj/MinD-3D++; MG=~/neuro3d_work/jhj/meshgen_tools; A=$W/prism_a03; PR=$W/mind_neural3d/prism_fmri
export CUDA_VISIBLE_DEVICES=$GPU A03_XF=cutlass
[ -n "$WAITFOR" ] && while [ ! -f "$WAITFOR" ]; do sleep 30; done
cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1
uuid=$(nvidia-smi -i $GPU --query-gpu=uuid --format=csv,noheader)
while nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | while IFS=', ' read pid u; do [ "$u" = "$uuid" ] && echo $pid; done | grep -q .; do sleep 30; done   # 우리 것 포함 GPU가 빌 때까지
SH=-1; [ "$KIND" = sh ] && SH=0; O=$A/ft2/${KIND}_lr$LR; mkdir -p $O
echo "=== A03 재학습 $KIND lr $LR GPU $GPU 시작 $(date '+%m-%d %H:%M:%S') (서버 시각, 실제 KST −45분) 코드 $(md5sum $PR/a03_slat_train.py | cut -c1-8)"
taskset -c 5-9,15-19 nice -n 10 ionice -c2 -n7 python $PR/a03_slat_train.py --trellis_repo $MG/repo/third_party/TRELLIS --tok $W/prism_g28/feat/sub-0001/train --z $A/lat150 \
  --train_list $A/diag/v0/train_keep.txt --val_list $A/diag/v0/val_keep.txt --out $O --lr $LR --steps 4000 --shuffle_in_cat $SH > $O/train.log 2>&1
grep -aE "\[lists\]|\[shuffle\]|A03_TRAIN_DONE|Traceback" $O/train.log | tail -4; md5sum $O/ft_best.pt
echo "=== 끝 $(date '+%m-%d %H:%M:%S')"
