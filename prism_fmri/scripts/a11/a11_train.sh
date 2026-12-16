#!/bin/bash
# A11 학습 (12-16 총괄 인계, 사용자 확인 14:35): 텍스트판 2단계 범주 LoRA (fMRI 없음), 5090 GPU 0
#  STAGE=check : step 0 확인 (LoRA 0 = 원래 출력, 검증 손실 범주 문장 · 빈 문장)
#  STAGE=lr    : lr 후보(LRS, 기본 "1e-5 3e-6 1e-6") 500 step 짧은 학습을 함께 → $A/lr/<lr>
#  STAGE=main  : LR로 본 학습 STEPS(기본 4000) step, EMA 0.999, 검증 최저 → $A/ft
SD=$(cd "$(dirname "$0")/.." && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=0
A=$W/prism_a11; Z=$W/prism_a03/lat150; TR=$MG/repo/third_party/TRELLIS; mkdir -p $A/logs
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
ts() { date '+%m-%d %H:%M:%S'; }
ARG="--z $Z --train_list $Z/train_uids.txt --val_list $Z/val_uids.txt --trellis_repo $TR"
echo "=== A11 $STAGE 시작 $(ts) | 코드 $PR"
wait_gpu_free a11_$STAGE
case $STAGE in
  check) mgpy $PR/a11_train.py $ARG --out $A/check --check 1 2>&1 | grep -aE "\[lists\]|\[check\]|Error|Traceback";;
  lr) for lr in ${LRS:-1e-5 3e-6 1e-6}; do mgpy $PR/a11_train.py $ARG --out $A/lr/$lr --lr $lr --steps 500 --val_every 250 > $A/logs/lr_$lr.log 2>&1 & sleep 20; done; wait
      for lr in ${LRS:-1e-5 3e-6 1e-6}; do echo "LR|$lr|$(grep -aE '^\[val\]|val_ema' $A/logs/lr_$lr.log | grep -aE 'step 0|step 250/|step 500/' | sed 's/ [0-9.]*s\/step.*//' | tr '\n' ' ')|$(grep -a -m1 -E 'Error|Traceback' $A/logs/lr_$lr.log)"; done;;
  main) mgpy $PR/a11_train.py $ARG --out $A/ft --lr ${LR:?LR 필요} --steps ${STEPS:-4000} --val_every 500 > $A/logs/main.log 2>&1
      grep -aE "\[state\]|A11_TRAIN_DONE|Error|Traceback" $A/logs/main.log;;
esac
echo "=== A11 $STAGE 끝 $(ts)"
