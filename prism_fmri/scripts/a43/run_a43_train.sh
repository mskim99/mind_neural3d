#!/bin/bash
# A43 ③ 모듈 학습 + 검증 123개 세기 고르기 (5090 GPU 0) — 렌더 · 인코딩이 끝나면 자동 시작
#  원래(A14 S1 rd_true_l1)에서 바뀌는 것은 정답 잠재(lat_new)와 그 잠재로 다시 만든 마스크뿐. λ는 옛 학습이 구한 값을 그대로 고정
#  사용: run_a43_train.sh masks <목록> | ridge | chain
SD=$(cd "$(dirname "$0")/.." && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=0; D=$W/prism_a43; A=$W/prism_a14; C=$A/code/prism_fmri; N=$D/lat_new; M=$D/mod; L=$D/logs; APPN=$W/prism_a9/app_target_global.npz; ANN=$W/data/fMRI-Shape/annotations/core_train_list.txt
mkdir -p $M/masks $M/val $L; T=$MG/repo/third_party/TRELLIS
mg() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
masks() { mg $C/a14_s1_prep.py --trellis_repo $T --lat $N --lists $1 --p1 $D/p1 --out $M/masks; }
ridge() { mkdir -p $M/vit_val; grep -F -f $D/chk/val.txt $ANN > $M/vit_val/keys.txt; [ $(grep -c . $M/vit_val/keys.txt) = 123 ] || { echo "검증 키 수 이상"; exit 1; }
  (cd $W/MinD-3D && source $W/venv/bin/activate && python $PR/a28_ridge.py --repo $W/MinD-3D --data_root $DR --ckpt $W/prism_a28/vit_7000/enc/model_final.pt --prism $PR --app_npz $APPN --out $M/vit_val --eval_list $M/vit_val/keys.txt --fit_exclude $D/chk/val.txt); }
ev() { local n=$1; shift; [ -s $M/val/$n/eval.json ] || mg $C/a14_s1_eval.py --trellis_repo $T --lat $N --masks $M/masks --app_npz $APPN --p1 $D/p1 --ann $ANN --val_list $D/chk/val.txt --seed 42 --out $M/val/$n "$@" > $L/val_$n.log 2>&1
  echo "VAL|$n|$(grep -a EVAL_DONE $L/val_$n.log)|$(grep -a -m1 -E "Error|Traceback" $L/val_$n.log)|$(date '+%H:%M:%S')"; }
case $1 in
masks) masks $2;; ridge) ridge;;
chain)
  until grep -q A43_MAIN_END $D/main.log; do sleep 10; done
  for k in train val; do cp $W/prism_a03/lat150/${k}_uids.txt $M/${k}_uids.txt; done
  grep -vxF -f $W/prism_a03/lat150/val_uids.txt $M/train_uids.txt | while read u; do [ -f $W/prism_a03/lat150/$u.npz ] && echo $u; done > $M/tr.txt
  miss=$(cat $M/tr.txt $D/chk/val.txt | while read u; do [ -s $N/$u.npz ] || echo $u; done); echo "학습 $(grep -c . $M/tr.txt) · 검증 $(grep -c . $D/chk/val.txt) · 새 잠재 없는 것 $(echo -n "$miss" | grep -c .) | $(date '+%m-%d %H:%M:%S')"
  [ -z "$miss" ] || { echo "$miss" | head; echo CHAIN_STOP; exit 1; }
  [ $(grep -c . $M/tr.txt) = 1112 ] || { echo "학습 목록 수가 1,112가 아님"; echo CHAIN_STOP; exit 1; }
  wait_gpu_free masks; masks $M/tr.txt,$D/chk/val.txt > $L/masks.log 2>&1; echo "MASKS $(grep -a PREP_DONE $L/masks.log) 전체 $(ls $M/masks | wc -l)"; [ $(ls $M/masks | wc -l) = 1235 ] || { echo CHAIN_STOP; exit 1; }
  LAM=0.02149804402701037   # 옛 rd_true_l1의 λ (기울기 비 × 1로 구한 값)
  if [ ! -s $M/train/film_4000.pt ]; then wait_gpu_free train; mg $C/a14_s1_train.py --trellis_repo $T --lat $N --masks $M/masks --app_npz $APPN --p1 $D/p1 --ann $ANN --train_list $M/tr.txt --val_list $D/chk/val.txt --out $M/train --lam $LAM > $L/train.log 2>&1; fi
  echo "TRAIN|$(grep -a A14_S1_TRAIN_DONE $L/train.log)|$(grep -a '\[state\]' $L/train.log)|$(grep -a -m1 -E "Error|Traceback" $L/train.log)|$(date '+%H:%M:%S')"
  [ -s $M/train/film_4000.pt ] && [ -s $M/train/film_best.pt ] || { echo CHAIN_STOP; exit 1; }
  wait_gpu_free val; ev off --film none
  for g in 1 2 4 8; do ev vit_g$g --film $M/train/film_best.pt --sA $g --a_json $M/vit_val/a_ridge.json; ev true_g$g --film $M/train/film_best.pt --sA $g; done
  echo "=== A43_VAL_END $(date '+%m-%d %H:%M:%S')";;
esac
