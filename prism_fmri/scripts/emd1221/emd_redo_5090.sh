#!/bin/bash
# EMD 정의 변경 12-21 (사용자 16:14, 총괄 인계): 5090 fair_eval/out 세트의 EMD를 새 정의(근사 매칭 · 제곱 ÷ N × 100)로 다시
#  세트마다: dist.py(4090이 올린 f8b1dd53) --no_exact 1 → prism_emd/<세트>/dist_perobj.csv (같은 점: CD가 옛 csv와 같은지 확인)
#            옛 csv의 EMD(정확 OT · 유클리드) → EMD_euc, EMD2 그대로 붙임 → out/<세트>/dist_perobj.csv 교체(옛것 dist_perobj_1221전.csv)
#            collect.py(b0b03605)로 values.txt · values.json 다시(옛것 _1221전)
# 사용: SETS="a12_Rnb …" nohup bash emd_redo_5090.sh > log 2>&1 < /dev/null &
R=/home/oem/jhj/fair_eval/fair_eval; E=/home/oem/jhj/MinD-3D++/prism_emd; PY=$R/../venv/bin/python; mkdir -p $E
CPU="taskset -c 6-11,18-23 nice -n 10 ionice -c2 -n7"; export OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=0
[ "$(md5sum < $R/scripts/dist.py | cut -c1-8)" = f8b1dd53 ] && [ "$(md5sum < $R/scripts/collect.py | cut -c1-8)" = b0b03605 ] || { echo "dist · collect md5 다름 — 멈춤"; exit 1; }
N=$(echo $SETS | wc -w); i=0; t0=$(date +%s)
for s in $SETS; do i=$((i + 1)); O=$R/out/$s
  if [ -f $O/dist_perobj_1221전.csv ]; then echo "[$i/$N] $s 이미 바꿈 — 건너뜀"; continue; fi
  [ -f $O/pairs.tsv ] && [ -f $O/dist_perobj.csv ] || { echo "[$i/$N] $s 입력 없음 — 건너뜀"; continue; }
  if head -1 $O/dist_perobj.csv | grep -q EMD_euc; then echo "[$i/$N] $s 이미 새 정의 csv — 건너뜀"; continue; fi
  F=$(cat $O/frame.txt); mkdir -p $E/$s
  (cd $R/scripts && $CPU $PY -I dist.py --pairs $O/pairs.tsv --root $R --frame="$F" --out $E/$s --workers 6 --no_exact 1 --emd_dev cuda > $E/$s.log 2>&1)
  grep -q DIST_DONE $E/$s.log || { echo "[$i/$N] $s dist 실패 — $(tail -2 $E/$s.log | tr '\n' ' ')"; continue; }
  $PY - $O/dist_perobj.csv $E/$s/dist_perobj.csv $E/$s/merged.csv <<'P' || { echo "[$i/$N] $s 합치기 실패(CD 다름?) — 바꾸지 않음"; continue; }
import csv, sys
o = {(r['uid'], r['seed']): r for r in csv.DictReader(open(sys.argv[1]))}; n = list(csv.DictReader(open(sys.argv[2])))
assert len(n) == len(o), (len(n), len(o))
mx = max(abs(float(r['CD']) - float(o[(r['uid'], r['seed'])]['CD'])) for r in n); assert mx < 1e-9, f'CD 차 {mx}'
w = csv.writer(open(sys.argv[3], 'w', newline='')); w.writerow(['uid', 'seed', 'CD', 'EMD', 'EMD_euc', 'EMD2'])
for r in n: q = o[(r['uid'], r['seed'])]; w.writerow([r['uid'], r['seed'], r['CD'], r['EMD'], q['EMD'], q['EMD2']])
P
  cp -p $O/dist_perobj.csv $O/dist_perobj_1221전.csv; cp -p $O/values.txt $O/values_1221전.txt; [ -f $O/values.json ] && cp -p $O/values.json $O/values_1221전.json
  cp $E/$s/merged.csv $O/dist_perobj.csv; $PY $R/scripts/collect.py --out $O > $O/values.txt
  el=$(( $(date +%s) - t0 )); eta=$(date -d "@$(( $(date +%s) + el * (N - i) / i ))" '+%H:%M')
  echo "[$i/$N] $s CD $(grep -P '^CD\t' $O/values.txt | cut -f2) EMD $(grep -P '^EMD\t' $O/values.txt | cut -f2) EMD_euc $(grep -P '^EMD_euc\t' $O/values.txt | cut -f2) | $((el / i))s/세트 · 끝 $eta"
done
echo "EMD_REDO_DONE $(date '+%m-%d %H:%M')"
