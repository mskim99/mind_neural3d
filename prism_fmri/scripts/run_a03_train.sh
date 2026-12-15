#!/bin/bash
# A03 (12-15 총괄 인계): 2단계(외형 flow) LoRA 두 개를 차례로 — ① 외형 LoRA(조건 = 그 물체 토큰) → ② 범주 안 섞기 LoRA(조건 = 같은 GT 범주 다른 물체 토큰, seed 0)
#  정답 = 4090 a03_encode 150뷰 잠재(prism_a03/lat150, IoU < 0.9 64개 뺌 → 학습 1,112 · 검증 123), 토큰 = 피험자 1 P-10 조건 토큰(prism_a03/tok/train)
#  설정 = 인계 그대로: Q · V r 64 · α 64 · lr 1e-4 · bs 4 × 누적 2 · EMA 0.999 · 4,000 step · 검증 최저(EMA) · 조건 버림 0.1, gradient checkpointing 켬(6 GB — 평가 대기열과 같이 돌게, 생성 잠금 안 잡음)
#  둘 다 끝나면 ⓒ · ⓓ seed 42 생성(run_a03_5090.sh MODE=gen SETS="sh app" SEEDS=42)
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=0
A=$W/prism_a03; L=$A/lat150; CPU="taskset -c 6-11,18-23 nice -n 10 ionice -c2 -n7"
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
ts() { date '+%m-%d %H:%M:%S'; }
echo "=== A03 학습 시작 $(ts) | 코드 $(cd $PR && git log -1 --format=%h)"
for kind in app sh; do O=$A/ft_$kind; mkdir -p $O
  [ -f $O/ft_best.pt ] && [ -f $O/ft_4000.pt ] && { echo "SKIP|$kind"; continue; }
  SH=-1; [ $kind = sh ] && SH=0
  wait_gpu_free a03train_$kind; echo "TRAIN시작|$kind|$(ts)"
  mgpy $PR/a03_slat_train.py --tok $A/tok/train --z $L --train_list $L/train_uids.txt --val_list $L/val_uids.txt --out $O --shuffle_in_cat $SH --grad_ckpt 1 > $A/logs/train_$kind.log 2>&1
  grep -aE "\[lists\]|\[shuffle\]|A03_TRAIN_DONE|Error|Traceback" $A/logs/train_$kind.log | tail -4
  [ -f $O/ft_best.pt ] || { echo "TRAIN실패|$kind|$(ts)"; exit 1; }
  echo "TRAIN끝|$kind|최저 $(cat $O/best.json)|$(ts)"
done
cd $SD && MODE=gen SETS="sh app" SEEDS="42" bash run_a03_5090.sh
echo "=== A03_TRAIN_CHAIN_DONE $(ts)"
