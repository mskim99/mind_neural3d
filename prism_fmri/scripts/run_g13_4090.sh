#!/bin/bash
# G-13 (12-08 총괄 인계, 사용자 확인 11:23): 인코더 특징 → GT 구조 잠재 선형 읽기 + 얼린 형상 디코더 IoU. GPU 3번만, 학습 없음
# 사용: nohup bash run_g13_4090.sh > $W/prism_g13/run.log 2>&1 &
SD=$(cd "$(dirname "$0")" && pwd); GPU=3 source $SD/common.sh || exit 1
G=$W/prism_g13; CK=$W/prism_p10/run/model_final.pt; TR=$MG/repo/third_party/TRELLIS; mkdir -p $G
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
[ -z "$(others_on_gpu)" ] || { echo "GPU 3에 다른 사람 — 멈춤"; exit 1; }
echo "=== G-13 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h) | ckpt $CK"
printf "6e91124a\n1b77f2fb\n5695a98b\n336fcd76\nb5d0ae4f\n" > $G/five.txt
[ -f $G/feat/sub-0006.npz ] || (cd $W/MinD-3D && $W/venv/bin/python $PR/g13_feat.py --repo $W/MinD-3D --data_root $DR --ckpt $CK --subs sub-0001,sub-0006 --out $G/feat) 2>&1 | grep -avE "^\s*$|Warning"
mgpy $PR/g13_read.py --feat $G/feat --zgt $W/prism_v4/zgt --tgt $W/data/shape_targets --trellis_repo $TR --five $G/five.txt --out $G
echo "=== G13_ALL_DONE $(date '+%m-%d %H:%M:%S')"
