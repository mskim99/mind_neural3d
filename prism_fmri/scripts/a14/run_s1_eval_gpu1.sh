#!/bin/bash
# A14 S1 판정 평가를 GPU 1에서 나눠 맡음 (사용자 12-16 22:55 "5090 1번 임시로 쓰자", 실행은 사용자 직접)
#  GPU 0 순서(run_s1_eval.sh)가 s_A를 고른 뒤(select.json) 시작. GPU 0은 시드 42부터 앞으로, 여기는 시드 44부터 거꾸로 → 이미 eval.json이 있는 세트는 서로 건너뜀
SD=$(cd "$(dirname "$0")/.." && pwd); GPU=1 source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=1
A=$W/prism_a14; L=$W/prism_a03/lat150; TR=$MG/repo/third_party/TRELLIS; O=$A/s1; E=$O/eval
ts() { date '+%m-%d %H:%M:%S'; }
COMMON="--trellis_repo $TR --lat $L --masks $O/masks --app_npz $W/prism_a9/app_target_global.npz --p1 $A/p1 --ann $W/data/fMRI-Shape/annotations/core_train_list.txt"
ev() { [ -f $E/$1/eval.json ] || [ -f $E/$1/.busy ] && { echo "SKIP|$1"; return; }; mkdir -p $E/$1; touch $E/$1/.busy
  (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python $A/code/prism_fmri/a14_s1_eval.py $COMMON --film $2 --sA $3 --seed $4 --out $E/$1) > $A/logs/ev1_$1.log 2>&1
  echo "EVAL1|$1|$(grep -a A14_S1_EVAL_DONE $A/logs/ev1_$1.log)|$(grep -a -m1 -E 'Error|Traceback' $A/logs/ev1_$1.log)|$(ts)"; }
echo "=== A14 S1 평가 GPU 1 시작 $(ts)"; wait_gpu_free a14_s1_eval_gpu1
until [ -f $E/select.json ] && [ -f $O/lam_star.json ]; do sleep 60; done
RDK=$($W/venv/bin/python -c "import json; print(json.load(open('$O/lam_star.json'))['pick'])")
SAF=$($W/venv/bin/python -c "import json; print(json.load(open('$E/select.json'))['pick'].get('fm_true', 1))"); SAR=$($W/venv/bin/python -c "import json; print(json.load(open('$E/select.json'))['pick'].get('rd_true', 1))")
echo "PICK|$RDK · s_A L_FM $SAF · 렌더 $SAR|$(ts)"
for sd in 44 43 42; do ev rd_true_s$sd $O/$RDK/film_best.pt $SAR $sd; ev fm_shuf_s$sd $O/fm_shuf/film_best.pt $SAF $sd; ev fm_true_s$sd $O/fm_true/film_best.pt $SAF $sd; ev base_s$sd none 0 $sd; done
until grep -q A14_S1_TRAIN_DONE $A/logs/s1_rd_shuf.log 2>/dev/null; do sleep 60; done
for sd in 44 43; do ev rd_shuf_s$sd $O/rd_shuf/film_best.pt $SAR $sd; done
echo "=== A14_S1_EVAL_GPU1_END $(ts)"
