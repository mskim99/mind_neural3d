#!/bin/bash
# A70 (총괄 인계 12-24, 사용자 확인 14:56): 피험자 1 인코더, Semantic 읽기 = lin(Patch Linear만) · cnx(그 앞 ConvNeXt 블록 × 2). 나머지 인자는 기준 ②(A40 none) 체크포인트 그대로. GPU 0
# 사용: NAME=lin|cnx [CHK=1] bash run_a70.sh   (CHK=1: 100 step만)
: "${NAME:?lin 또는 cnx}"; export GPU=0 CUDA_DEVICE_ORDER=PCI_BUS_ID; SD=$(cd "$(dirname "$0")/.." && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; T=$W/prism_a70; O=$T/$NAME; PY=$W/venv/bin/python; LOG=$T/logs/$NAME.log; mkdir -p $T/logs; ts() { date '+%m-%d %H:%M:%S'; }
o=$(others_on_gpu); [ -z "$o" ] || { echo "GPU 0에 다른 사람 작업 — 띄우지 않음: $o"; exit 1; }
[ -n "$CHK" ] && { O=$T/chk_$NAME; LOG=$T/logs/chk_$NAME.log; }
[ -e $O/train_log.csv ] && { echo "이미 있음 — 멈춤"; exit 1; }; mkdir -p $O
$PY - $T/args_base.json $NAME $O "$CHK" > $O/args.txt <<P
import json, sys
a = json.load(open(sys.argv[1])); a.update(sem_read=sys.argv[2], out_dir=sys.argv[3])
if sys.argv[4]: a.update(stop_step=100, val_every=1000)
for k, v in a.items():
    if k in ('resume', 'vdim'): assert not v; continue   # vdim은 학습 코드가 스스로 정하는 값
    print(f'--{k}={v}')
P
echo "=== A70 $NAME 시작 $(ts) | train_prism $(md5sum < $PR/train_prism.py | cut -c1-8) · prism $(md5sum < $PR/prism.py | cut -c1-8)"
(cd $W/MinD-3D && $PY $PR/train_prism.py $(cat $O/args.txt) > $LOG 2>&1)
echo "=== A70_END $NAME $(grep -a TRAIN_DONE $LOG) $(grep -a -m1 -E 'Error|Traceback' $LOG) $(ts)"
