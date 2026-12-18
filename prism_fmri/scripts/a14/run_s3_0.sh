#!/bin/bash
# A14 S3 0단계 (총괄 인계 12-18, 사용자 14:59): val 123, 피질 판독 a(S2a 그대로), s_A 8을 시드 43 · 44로 더 → s_A 4 · 8 고르기 (a14_s3_sA.py)
SD=$(cd "$(dirname "$0")/.." && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=0
A=$W/prism_a14; L=$W/prism_a03/lat150; TR=$MG/repo/third_party/TRELLIS; O=$A/s1; S=$A/s2a; E=$S/eval; mkdir -p $A/s3 $A/logs
ts() { date '+%m-%d %H:%M:%S'; }
COMMON="--trellis_repo $TR --lat $L --masks $O/masks --app_npz $W/prism_a9/app_target_global.npz --p1 $A/p1 --ann $W/data/fMRI-Shape/annotations/core_train_list.txt"
FILM=$O/rd_true_l1/film_best.pt
ev() {   # ev <이름> <a json> <s_A> <seed>
  [ -f $E/$1_s$4/eval.json ] && { echo "SKIP|$1_s$4"; return; }
  (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python $A/code/prism_fmri/a14_s1_eval.py $COMMON --film $FILM --sA $3 --seed $4 --a_json $2 --out $E/$1_s$4) > $A/logs/s3_0_$1_s$4.log 2>&1
  echo "EVAL|$1_s$4|$(grep -a A14_S1_EVAL_DONE $A/logs/s3_0_$1_s$4.log)|$(grep -a -m1 -E 'Error|Traceback' $A/logs/s3_0_$1_s$4.log)|$(ts)"; }
echo "=== A14 S3 0단계 시작 $(ts) | 코드 $(cat $A/code/COMMIT)"; wait_gpu_free a14_s3_0
for sd in 43 44; do for sn in 1 6 8; do ev sA8_cx${sn}_true $S/a_cx${sn}_true.json 8 $sd; ev sA8_cx${sn}_shuf $S/a_cx${sn}_shuf.json 8 $sd; done; done
$W/venv/bin/python $A/code/prism_fmri/a14_s3_sA.py --E $E --oracle $O/eval --out $A/s3/sA_pick.json 2>&1 | tee $A/logs/s3_0_pick.log
echo "=== A14_S3_0_END $(ts)"
