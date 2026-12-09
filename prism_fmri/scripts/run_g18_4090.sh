#!/bin/bash
# G-18 (12-09 총괄 인계, 사용자 확인 10:07) 상한: P-10 피험자 1 train 검증 104 추론 → seed 8개(42, 0 ~ 6) 1단계만 → Uni3D 고르기 채점. GPU 0
SD=$(cd "$(dirname "$0")" && pwd); GPU=${GPU:-0} source $SD/common.sh || exit 1
G=$W/prism_g18; F=$W/from5090/prism_g17; TR=$MG/repo/third_party/TRELLIS; mkdir -p $G/logs
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
[ -z "$(others_on_gpu)" ] || { echo "GPU $CUDA_VISIBLE_DEVICES에 다른 사람 — 멈춤"; exit 1; }
echo "=== G-18 시작 $(date '+%m-%d %H:%M:%S') | GPU $CUDA_VISIBLE_DEVICES | 코드 $(cd $PR && git log -1 --format=%h)"
cut -d/ -f2 $F/train104.txt > $G/train104_uid.txt
I=$G/infer_train/sub-0001_keep
[ $(ls $I/tokens 2>/dev/null | wc -l) -ge 104 ] || (cd $W/MinD-3D && $W/venv/bin/python $PR/infer_prism.py --repo $W/MinD-3D --data_root $DR --ckpt $W/prism_p10/run/model_final.pt --subs sub-0001 --split train --names $G/train104_uid.txt --perceptive keep --out $G/infer_train) 2>&1 | grep -aE "범주 정확도|Error"
until [ -f $W/prism_g19/gt_emb_train.npz ]; do sleep 20; done   # GPU 3이 만드는 GT 점유 임베딩
export GEN_LOCK=$G/gen_gpu$CUDA_VISIBLE_DEVICES.lock   # GPU마다 다른 잠금
for s in 42 0 1 2 3 4 5 6; do
  mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $I/tokens --gen_names $G/train104_uid.txt --ss_only 1 --seed $s --out $G/seed$s 2>&1 | grep -aE "GEN_DONE|Error|Traceback" | sed "s/^/[seed $s] /"
done
$W/venv/bin/python $PR/g18_score.py $W/from5090/tools/Uni3D $W/data/shape_targets $F/train104.txt $W/prism_g19/gt_emb_train.npz $G/seed 42,0,1,2,3,4,5,6 $G/g18.json 2>&1 | grep -aE "G18_SUMMARY|Error|Traceback|LOAD"
echo "=== G18_DONE $(date '+%m-%d %H:%M:%S')"
