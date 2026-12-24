#!/bin/bash
# A71 (총괄 인계 12-24, 사용자 확인 17:55): 피험자 1 인코더, 작은 conv 뒤 dcv(벡터 1개) · dcvg(벡터 1개 + 격자 토큰 64개). 4090. 나머지 인자는 A70 args_base.json 그대로 (경로 · sem_read, model_latest만 안 씀)
# 사용: GPU=0|3 NAME=dcv|dcvg [CHK=1] bash run_a71.sh
: "${NAME:?dcv 또는 dcvg}" "${GPU:?0 또는 3}"; export GPU CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; SD=$(cd "$(dirname "$0")/.." && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=$GPU; T=$W/prism_a71; O=$T/$NAME; PY=$W/venv/bin/python; LOG=$T/logs/$NAME.log; mkdir -p $T/logs; ts() { date '+%m-%d %H:%M:%S'; }
o=$(others_on_gpu); [ -z "$o" ] || { echo "GPU $GPU에 다른 사람 작업 — 띄우지 않음: $o"; exit 1; }
[ -n "$CHK" ] && { O=$T/chk_$NAME; LOG=$T/logs/chk_$NAME.log; }
[ -e $O/train_log.csv ] && { echo "이미 있음 — 멈춤"; exit 1; }; mkdir -p $O
$PY - $T/args_base.json $NAME $O "$CHK" > $O/args.txt <<P
import json, sys
b = json.load(open(sys.argv[1])); a = {k: v.replace('/home/oem/jhj/', '/home/jhj/neuro3d_work/jhj/') if isinstance(v, str) else v for k, v in b.items()}; a.update(sem_read=sys.argv[2], out_dir=sys.argv[3], save_every=0)
if sys.argv[4]: a.update(stop_step=100, val_every=1000)
for k, v in a.items():
    if k in ('resume', 'vdim'): assert not v; continue   # vdim은 학습 코드가 스스로 정하는 값
    print(f'--{k}={v}')
P
echo "=== A71 $NAME GPU $GPU 시작 $(ts) | train_prism $(md5sum < $PR/train_prism.py | cut -c1-8) · prism $(md5sum < $PR/prism.py | cut -c1-8)"
(cd $W/MinD-3D && $PY $PR/train_prism.py $(cat $O/args.txt) > $LOG 2>&1)
echo "=== A71_END $NAME $(grep -a TRAIN_DONE $LOG) $(grep -a -m1 -E 'Error|Traceback' $LOG) $(ts)"
