#!/bin/bash
# A14 S1 GPU 0 순서 v2 (사용자 23:00 GPU 1에 학습 나눔): 렌더 섞기 λ2는 GPU 1(run_s1_gpu1.sh)이 지금 학습 → λ* = λ2면 그것을 씀, λ* = λ1이면 렌더 섞기 λ1을 여기(GPU 0)서 학습
#  시작 조건: 이전 순서 스크립트(run_s1_eval.sh 2935476)를 사용자가 끄고, 돌던 평가(2935526)가 끝난 뒤
SD=$(cd "$(dirname "$0")/.." && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=0
A=$W/prism_a14; L=$W/prism_a03/lat150; TR=$MG/repo/third_party/TRELLIS; O=$A/s1; E=$O/eval; mkdir -p $E
ts() { date '+%m-%d %H:%M:%S'; }
COMMON="--trellis_repo $TR --lat $L --masks $O/masks --app_npz $W/prism_a9/app_target_global.npz --p1 $A/p1 --ann $W/data/fMRI-Shape/annotations/core_train_list.txt"
ev() { { [ -f $E/$1/eval.json ] || [ -f $E/$1/.busy ]; } && { echo "SKIP|$1"; return; }; mkdir -p $E/$1; touch $E/$1/.busy
  (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python $A/code/prism_fmri/a14_s1_eval.py $COMMON --film $2 --sA $3 --seed $4 --out $E/$1) > $A/logs/ev_$1.log 2>&1
  echo "EVAL|$1|$(grep -a A14_S1_EVAL_DONE $A/logs/ev_$1.log)|$(grep -a -m1 -E 'Error|Traceback' $A/logs/ev_$1.log)|$(ts)"; }
trn() { local n=$1; shift
  (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python $A/code/prism_fmri/a14_s1_train.py $COMMON --out $O/$n "$@") > $A/logs/s1_$n.log 2>&1
  echo "TRAIN|$n|$(grep -a A14_S1_TRAIN_DONE $A/logs/s1_$n.log | cut -c1-160)|$(grep -a -m1 -E 'Error|Traceback' $A/logs/s1_$n.log)|$(ts)"; }
while [ -d /proc/2935476 ] || [ -d /proc/2935526 ]; do sleep 20; done
[ -f $E/base_s0/eval.json ] || rm -f $E/base_s0/.busy 2>/dev/null
echo "=== A14 S1 GPU 0 순서 v2 시작 $(ts) | 코드 $(cat $A/code/COMMIT)"; wait_gpu_free a14_s1_eval2
ev base_s0 none 0 0; for s in 1 2 4; do ev fm_true_sA${s}_s0 $O/fm_true/film_best.pt $s 0; done
until grep -q A14_S1_TRAIN_DONE $A/logs/s1_rd_true_l1.log 2>/dev/null && grep -q A14_S1_TRAIN_DONE $A/logs/s1_rd_true_l2.log 2>/dev/null; do sleep 60; done
LS=$($W/venv/bin/python - $O <<'P'
import json, sys
O = sys.argv[1]; R = {k: json.load(open(f'{O}/{k}/best.json')) | {'lam': json.load(open(f'{O}/{k}/lam.json'))['lam']} for k in ('rd_true_l1', 'rd_true_l2')}
ok = [k for k, v in R.items() if v['val_fm'] <= v['val_fm_off']]; k = min(ok or R, key=lambda k: R[k]['val_tex'] if ok else R[k]['val_fm'])
json.dump({'pick': k, 'runs': R, 'rule': 'val_fm ≤ A 끔인 것 중 val_tex 최소 (없으면 val_fm 최소)'}, open(f'{O}/lam_star.json', 'w'), indent=1); print(k, R[k]['lam'])
P
); RDK=${LS% *}; LAM=${LS#* }; echo "LAMSTAR|$RDK|λ* $LAM|$(ts)"
if [ "$RDK" = rd_true_l1 ]; then trn rd_shuf_l1 --shuffle 1 --lam $LAM & PT=$!; SH=rd_shuf_l1; else PT=""; SH=rd_shuf_l2; fi
echo "$SH" > $O/rd_shuf_pick.txt
for s in 1 2 4; do ev rd_true_sA${s}_s0 $O/$RDK/film_best.pt $s 0; done
$W/venv/bin/python $A/code/prism_fmri/a14_s1_ana.py select --runs base=$E/base_s0/eval.json $(for f in fm_true rd_true; do for s in 1 2 4; do echo -n "${f}_sA$s=$E/${f}_sA${s}_s0/eval.json "; done; done) --out $E/select.json | tee -a $A/logs/s1_select.log
SAF=$($W/venv/bin/python -c "import json; print(json.load(open('$E/select.json'))['pick'].get('fm_true', 1))"); SAR=$($W/venv/bin/python -c "import json; print(json.load(open('$E/select.json'))['pick'].get('rd_true', 1))")
echo "PICK|s_A L_FM $SAF · 렌더 $SAR · 섞기 $SH|$(ts)"
for sd in 42 43 44; do ev base_s$sd none 0 $sd; ev fm_true_s$sd $O/fm_true/film_best.pt $SAF $sd; ev fm_shuf_s$sd $O/fm_shuf/film_best.pt $SAF $sd; ev rd_true_s$sd $O/$RDK/film_best.pt $SAR $sd; done
[ -n "$PT" ] && wait $PT
until grep -q A14_S1_TRAIN_DONE $A/logs/s1_$SH.log 2>/dev/null; do sleep 60; done
for sd in 42 43 44; do ev rd_shuf_s$sd $O/$SH/film_best.pt $SAR $sd; done
until [ $(ls $E/*_s4[234]/eval.json 2>/dev/null | wc -l) -ge 15 ]; do sleep 60; done
$W/venv/bin/python $A/code/prism_fmri/a14_s1_ana.py final --pairs fm_true:fm_shuf rd_true:rd_shuf fm_true:base rd_true:base \
  --runs $(for m in base fm_true fm_shuf rd_true rd_shuf; do for sd in 42 43 44; do echo -n "$m@$sd=$E/${m}_s$sd/eval.json "; done; done) --out $E/final.json | tee -a $A/logs/s1_final.log
echo "=== A14_S1_EVAL_END $(ts)"
