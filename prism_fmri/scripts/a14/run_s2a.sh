#!/bin/bash
# A14 S2a (총괄 인계 12-17, 사용자 확인 01:48): 피질 판독(val 123 뺀 train으로 맞춤) · 머리 값 → S1 렌더 진짜 모델(λ1)에 a만 바꿔 생성(학습 없음) + S1 감시 지표
SD=$(cd "$(dirname "$0")/.." && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=0
A=$W/prism_a14; L=$W/prism_a03/lat150; TR=$MG/repo/third_party/TRELLIS; O=$A/s1; S=$A/s2a; E=$S/eval; mkdir -p $E $A/logs
ts() { date '+%m-%d %H:%M:%S'; }
COMMON="--trellis_repo $TR --lat $L --masks $O/masks --app_npz $W/prism_a9/app_target_global.npz --p1 $A/p1 --ann $W/data/fMRI-Shape/annotations/core_train_list.txt"
FILM=$O/rd_true_l1/film_best.pt
ev() {   # ev <이름> <a json|''> <s_A> <seed> [추가]
  [ -f $E/$1_s$4/eval.json ] && { echo "SKIP|$1_s$4"; return; }
  local aj=""; [ -n "$2" ] && aj="--a_json $2"
  (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python $A/code/prism_fmri/a14_s1_eval.py $COMMON --film ${FILMX:-$FILM} --sA $3 --seed $4 $aj ${@:5} --out $E/$1_s$4) > $A/logs/s2a_$1_s$4.log 2>&1
  echo "EVAL|$1_s$4|$(grep -a A14_S1_EVAL_DONE $A/logs/s2a_$1_s$4.log)|$(grep -a -m1 -E 'Error|Traceback' $A/logs/s2a_$1_s$4.log)|$(ts)"; }
echo "=== A14 S2a 시작 $(ts) | 코드 $(cat $A/code/COMMIT)"; wait_gpu_free a14_s2a
(cd $W/MinD-3D && $W/venv/bin/python $A/code/prism_fmri/a14_s2a_read.py --repo $W/MinD-3D --data_root $W/data/fMRI-Shape --ckpt $W/ckpt4090/p10/model_final_5090.pt --app_npz $W/prism_a9/app_target_global.npz --val $L/val_uids.txt --out $S) 2>&1 | grep -aE "^\[|A14_S2A|Error|Traceback"
# S1 감시 ① ② (CPU, 생성과 나란히)
( export OMP_NUM_THREADS=6 CUDA_VISIBLE_DEVICES=""; $W/venv/bin/python $A/code/prism_fmri/a14_s1_watch.py --frames $W/data/shape_targets/frames --sets $(for m in base fm_true fm_shuf rd_true rd_shuf; do echo -n "$m=$O/eval/${m}_s42 "; done) --pairs rd_true:rd_shuf fm_true:fm_shuf rd_true:base --ctrl $O/eval/rd_true_s42 --out $S/watch.json > $A/logs/s2a_watch.log 2>&1; echo "WATCH|$(tail -1 $A/logs/s2a_watch.log)" ) &
# S1 감시 ③ 학습에 안 쓴 카메라 (S1 렌더 진짜 · 섞기를 같은 시드로 다시 생성, 다른 방위 · 고도)
XV="30:30,90:30,150:10,210:50,270:10,330:50"
ev xv_rd_true "" 4 42 --extra_views $XV; FILMX=$O/rd_shuf/film_best.pt ev xv_rd_shuf "" 4 42 --extra_views $XV
for sd in 42 43 44; do for sn in 1 6 8; do ev cx${sn}_true $S/a_cx${sn}_true.json 4 $sd; ev cx${sn}_shuf $S/a_cx${sn}_shuf.json 4 $sd; done; ev head1_true $S/a_head1_true.json 4 $sd; ev head1_shuf $S/a_head1_shuf.json 4 $sd; done
for sn in 1 6 8; do ev sA8_cx${sn}_true $S/a_cx${sn}_true.json 8 42; ev sA8_cx${sn}_shuf $S/a_cx${sn}_shuf.json 8 42; ev cx${sn}_raw $S/a_cx${sn}_raw.json 4 42; ev cx${sn}_rawshuf $S/a_cx${sn}_rawshuf.json 4 42; done
wait
$W/venv/bin/python $A/code/prism_fmri/a14_s2a_ana.py --E $E --oracle $O/eval --out $S/s2a_ana.json 2>&1 | tee $A/logs/s2a_ana.log
echo "=== A14_S2A_END $(ts)"
