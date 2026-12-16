#!/bin/bash
# A05 텍스트판 2단계 외형 어댑터 (총괄 인계 12-15, 사용자 확인 15:04) — 4090
# 사용: GPU=0 RUNS="<이름>:<추가 인자>;…" nohup bash run_a05.sh > log 2>&1 &   (RUNS 여러 개면 같은 GPU에서 동시에)
W=~/neuro3d_work/jhj/MinD-3D++; MG=~/neuro3d_work/jhj/meshgen_tools; A=$W/prism_a05; PR=$W/mind_neural3d/prism_fmri
export CUDA_VISIBLE_DEVICES=$GPU
cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1
uuid=$(nvidia-smi -i $GPU --query-gpu=uuid --format=csv,noheader)
for pid in $(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | awk -F', ' -v u=$uuid '$2==u{print $1}'); do [ "$(ps -o user= -p $pid)" != jhj ] && { echo "GPU $GPU에 다른 사람 프로세스 $pid — 안 띄움"; exit 1; }; done
echo "=== A05 GPU $GPU 시작 $(date '+%m-%d %H:%M:%S') (서버 시각, 실제 KST −45분) 코드 $(md5sum $PR/a05_train.py $PR/a05_adapter.py | cut -c1-8 | paste -sd' ')"
IFS=';' read -ra RR <<< "$RUNS"
for r in "${RR[@]}"; do n=${r%%:*}; x=${r#*:}; O=$A/$n; mkdir -p $O
  taskset -c 5-9,15-19 nice -n 10 ionice -c2 -n7 python $PR/a05_train.py --trellis_repo $MG/repo/third_party/TRELLIS --tok $W/prism_g28/feat/sub-0001/train --z $W/prism_a03/lat150 \
    --train_list $W/prism_a03/diag/v0/train_keep.txt --val_list $W/prism_a03/diag/v0/val_keep.txt --out $O $x > $O/train.log 2>&1 &
done
wait; echo "=== 끝 $(date '+%m-%d %H:%M:%S')"
for r in "${RR[@]}"; do n=${r%%:*}; echo "--- $n"; grep -aE '^\[check\]|^\[lists\]|^\[shuffle\]|A05_TRAIN_DONE|Traceback|Error' $A/$n/train.log | tail -5; [ -f $A/$n/train_log.csv ] && grep -v ',nan,nan' $A/$n/train_log.csv; done
