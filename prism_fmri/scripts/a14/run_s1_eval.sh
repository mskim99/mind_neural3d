#!/bin/bash
# A14 S1 평가 순서 (총괄 21:1x): ① s_A 고르기 = 시드 0 (Base · L_FM 진짜 s_A 1 · 2 · 4) → ② 렌더 진짜 λ1 · λ2가 끝나면 λ* 고름(검증 L_FM ≤ A 끔이면서 검증 L_tex 작은 쪽)
#  → 렌더 섞기 학습(λ*)을 띄우고 옆에서 렌더 진짜(λ*) s_A 1 · 2 · 4 시드 0 → 모델마다 s_A 고름(a14_s1_ana select)
#  → ③ 판정 = 시드 42 · 43 · 44: Base · L_FM 진짜 · L_FM 섞기 · 렌더 진짜 · 렌더 섞기(학습 끝난 뒤) → a14_s1_ana final
SD=$(cd "$(dirname "$0")/.." && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=0
A=$W/prism_a14; L=$W/prism_a03/lat150; TR=$MG/repo/third_party/TRELLIS; O=$A/s1; E=$O/eval; mkdir -p $E
ts() { date '+%m-%d %H:%M:%S'; }
COMMON="--trellis_repo $TR --lat $L --masks $O/masks --app_npz $W/prism_a9/app_target_global.npz --p1 $A/p1 --ann $W/data/fMRI-Shape/annotations/core_train_list.txt"
ev() {   # ev <출력 이름> <film> <s_A> <seed>
  [ -f $E/$1/eval.json ] && { echo "SKIP|$1"; return; }
  (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python $A/code/prism_fmri/a14_s1_eval.py $COMMON --film $2 --sA $3 --seed $4 --out $E/$1) > $A/logs/ev_$1.log 2>&1
  echo "EVAL|$1|$(grep -a A14_S1_EVAL_DONE $A/logs/ev_$1.log)|$(grep -a -m1 -E 'Error|Traceback' $A/logs/ev_$1.log)|$(ts)"; }
trn() {   # trn <이름> <추가 인자>
  local n=$1; shift
  (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python $A/code/prism_fmri/a14_s1_train.py $COMMON --out $O/$n "$@") > $A/logs/s1_$n.log 2>&1
  echo "TRAIN|$n|$(grep -a A14_S1_TRAIN_DONE $A/logs/s1_$n.log | cut -c1-160)|$(grep -a -m1 -E 'Error|Traceback' $A/logs/s1_$n.log)|$(ts)"; }
echo "=== A14 S1 평가 시작 $(ts) | 코드 $(cat $A/code/COMMIT)"; wait_gpu_free a14_s1_eval
ev base_s0 none 0 0; for s in 1 2 4; do ev fm_true_sA${s}_s0 $O/fm_true/film_best.pt $s 0; done
until grep -q A14_S1_TRAIN_DONE $A/logs/s1_rd_true_l1.log 2>/dev/null && grep -q A14_S1_TRAIN_DONE $A/logs/s1_rd_true_l2.log 2>/dev/null; do sleep 60; done
LS=$($W/venv/bin/python - $O <<'P'
import json, sys
O = sys.argv[1]; R = {k: json.load(open(f'{O}/{k}/best.json')) | {'lam': json.load(open(f'{O}/{k}/lam.json'))['lam']} for k in ('rd_true_l1', 'rd_true_l2')}
ok = [k for k, v in R.items() if v['val_fm'] <= v['val_fm_off']]; k = min(ok or R, key=lambda k: R[k]['val_tex'] if ok else R[k]['val_fm'])
json.dump({'pick': k, 'runs': R, 'rule': 'val_fm ≤ A 끔인 것 중 val_tex 최소 (없으면 val_fm 최소)'}, open(f'{O}/lam_star.json', 'w'), indent=1); print(k, R[k]['lam'])
P
); RDK=${LS% *}; LAM=${LS#* }; echo "LAMSTAR|$RDK|λ* $LAM|$(ts)"
trn rd_shuf --shuffle 1 --lam $LAM & PT=$!
for s in 1 2 4; do ev rd_true_sA${s}_s0 $O/$RDK/film_best.pt $s 0; done
$W/venv/bin/python $A/code/prism_fmri/a14_s1_ana.py select --runs base=$E/base_s0/eval.json $(for f in fm_true rd_true; do for s in 1 2 4; do echo -n "${f}_sA$s=$E/${f}_sA${s}_s0/eval.json "; done; done) --out $E/select.json | tee -a $A/logs/s1_select.log
SAF=$($W/venv/bin/python -c "import json; print(json.load(open('$E/select.json'))['pick'].get('fm_true', 1))"); SAR=$($W/venv/bin/python -c "import json; print(json.load(open('$E/select.json'))['pick'].get('rd_true', 1))")
echo "PICK|s_A L_FM $SAF · 렌더 $SAR|$(ts)"
for sd in 42 43 44; do ev base_s$sd none 0 $sd; ev fm_true_s$sd $O/fm_true/film_best.pt $SAF $sd; ev fm_shuf_s$sd $O/fm_shuf/film_best.pt $SAF $sd; ev rd_true_s$sd $O/$RDK/film_best.pt $SAR $sd; done
wait $PT
for sd in 42 43 44; do ev rd_shuf_s$sd $O/rd_shuf/film_best.pt $SAR $sd; done
$W/venv/bin/python $A/code/prism_fmri/a14_s1_ana.py final --pairs fm_true:fm_shuf rd_true:rd_shuf fm_true:base rd_true:base \
  --runs $(for m in base fm_true fm_shuf rd_true rd_shuf; do for sd in 42 43 44; do echo -n "$m@$sd=$E/${m}_s$sd/eval.json "; done; done) --out $E/final.json | tee -a $A/logs/s1_final.log
echo "=== A14_S1_EVAL_END $(ts)"
