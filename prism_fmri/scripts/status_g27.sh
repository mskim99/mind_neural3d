#!/bin/bash
# G-27 진행: watch -n 1 'bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/status_g27.sh'
W=/home/oem/jhj/MinD-3D++; G=$W/prism_g27
grep -aE "^===|STAGE_DONE|DINO\||CHK\||SMOKE|GEN16|TAR\||멈춤|기다림" $W/logs/g27.log | tail -12
for k in 0 1 2 3 4 5; do printf "dino %s: %s/1404  " $k $(ls $G/gtv/$k 2>/dev/null | grep -c npy); done; echo
L=$(grep -aE "^\[train tok\]" $W/logs/g27_train.log 2>/dev/null | tail -1); [ -n "$L" ] && echo "학습: $L"
grep -aE "최저" $W/logs/g27_train.log 2>/dev/null | tail -2
for c in A/frz A/ft B/frz B/ft; do printf "%s 1단계 %s/104  " $c $(ls $G/$c/ss/occ 2>/dev/null | wc -l); done; echo
nvidia-smi -i 0 --query-gpu=memory.used,utilization.gpu --format=csv,noheader
