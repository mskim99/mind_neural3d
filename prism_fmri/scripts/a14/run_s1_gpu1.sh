#!/bin/bash
# A14 S1 GPU 1 몫 (사용자 12-16 22:55 · 23:00, 실행은 사용자 직접): ① 렌더 섞기 λ2 학습(λ = 렌더 진짜 λ2의 lam.json 값) ② 판정 평가를 시드 44부터 거꾸로 나눠 맡음
#  λ* = λ1이면 렌더 섞기 λ1은 GPU 0 순서(run_s1_eval2.sh)가 학습. 이미 만든 · 도는 평가 세트(eval.json · .busy)는 서로 건너뜀
SD=$(cd "$(dirname "$0")/.." && pwd); GPU=1 source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=1
A=$W/prism_a14; L=$W/prism_a03/lat150; TR=$MG/repo/third_party/TRELLIS; O=$A/s1; E=$O/eval; mkdir -p $E
ts() { date '+%m-%d %H:%M:%S'; }
COMMON="--trellis_repo $TR --lat $L --masks $O/masks --app_npz $W/prism_a9/app_target_global.npz --p1 $A/p1 --ann $W/data/fMRI-Shape/annotations/core_train_list.txt"
ev() { { [ -f $E/$1/eval.json ] || [ -f $E/$1/.busy ]; } && { echo "SKIP|$1"; return; }; mkdir -p $E/$1; touch $E/$1/.busy
  (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python $A/code/prism_fmri/a14_s1_eval.py $COMMON --film $2 --sA $3 --seed $4 --out $E/$1) > $A/logs/ev1_$1.log 2>&1
  echo "EVAL1|$1|$(grep -a A14_S1_EVAL_DONE $A/logs/ev1_$1.log)|$(grep -a -m1 -E 'Error|Traceback' $A/logs/ev1_$1.log)|$(ts)"; }
echo "=== A14 S1 GPU 1 시작 $(ts) | 코드 $(cat $A/code/COMMIT)"; wait_gpu_free a14_s1_gpu1
LAM2=$($W/venv/bin/python -c "import json; print(json.load(open('$O/rd_true_l2/lam.json'))['lam'])")
(cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python $A/code/prism_fmri/a14_s1_train.py $COMMON --out $O/rd_shuf_l2 --shuffle 1 --lam $LAM2) > $A/logs/s1_rd_shuf_l2.log 2>&1
echo "TRAIN1|rd_shuf_l2 (λ $LAM2)|$(grep -a A14_S1_TRAIN_DONE $A/logs/s1_rd_shuf_l2.log | cut -c1-160)|$(grep -a -m1 -E 'Error|Traceback' $A/logs/s1_rd_shuf_l2.log)|$(ts)"
until [ -f $E/select.json ] && [ -f $O/lam_star.json ] && [ -f $O/rd_shuf_pick.txt ]; do sleep 60; done
RDK=$($W/venv/bin/python -c "import json; print(json.load(open('$O/lam_star.json'))['pick'])"); SH=$(cat $O/rd_shuf_pick.txt)
SAF=$($W/venv/bin/python -c "import json; print(json.load(open('$E/select.json'))['pick'].get('fm_true', 1))"); SAR=$($W/venv/bin/python -c "import json; print(json.load(open('$E/select.json'))['pick'].get('rd_true', 1))")
echo "PICK1|$RDK · $SH · s_A L_FM $SAF · 렌더 $SAR|$(ts)"
for sd in 44 43 42; do ev rd_true_s$sd $O/$RDK/film_best.pt $SAR $sd; ev fm_shuf_s$sd $O/fm_shuf/film_best.pt $SAF $sd; ev fm_true_s$sd $O/fm_true/film_best.pt $SAF $sd; ev base_s$sd none 0 $sd; done
until grep -q A14_S1_TRAIN_DONE $A/logs/s1_$SH.log 2>/dev/null; do sleep 60; done
for sd in 44 43 42; do ev rd_shuf_s$sd $O/$SH/film_best.pt $SAR $sd; done
echo "=== A14_S1_GPU1_END $(ts)"
