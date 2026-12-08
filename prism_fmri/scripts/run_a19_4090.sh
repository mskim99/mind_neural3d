#!/bin/bash
# A-19 학습 (12-08 총괄 인계, 사용자 확인 13:25): P-10 체크포인트 전체에서 시작 + Semantic 밝기 머리(sem_vec → 1), 학습 범위 = P-10과 같음 + 밝기 머리, 5,000 step, 7명
# 사용: GPU=2 STEPS=5000 OUT=run LAM=0.06 nohup bash run_a19_4090.sh > $W/prism_a19/logs/train.log 2>&1 &
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
CK=$W/prism_p10/run/model_final.pt; A=$W/prism_a19; O=$A/${OUT:-run}; STEPS=${STEPS:-5000}; mkdir -p $O $A/logs
[ -z "$(others_on_gpu)" ] || { echo "GPU $CUDA_VISIBLE_DEVICES에 다른 사람 — 멈춤"; exit 1; }
[ -f $A/bri_target.npz ] || $W/venv/bin/python $PR/a19_target.py $DR/annotations $W/data/shape_targets/frames $W/prism_a18/train200_renderL.json $A/bri_target.npz $A/bri_target.json
ARGS=$($W/venv/bin/python - <<PY
import torch, shlex, re
a = torch.load('$CK', map_location='cpu', weights_only=False)['args']
a.update(out_dir='$O', max_step=$STEPS, p9_init='', p9_freeze=1, a19_init='$CK', lam_bri=${LAM:-0.06}, bri_tgt='$A/bri_target.npz', save_steps='', save_every=1000, val_every=500 if $STEPS > 500 else $STEPS)
OK = set(re.findall(r"add_argument\('--(\w+)'", open('$PR/train_prism.py').read())) - {'resume'}; a = {k: v for k, v in a.items() if k in OK}
print(' '.join(f'--{k} {shlex.quote(str(v))}' for k, v in a.items() if v != ''))
PY
)
echo "=== A-19 학습 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h) | GPU $CUDA_VISIBLE_DEVICES | step $STEPS → $O"
cd $W/MinD-3D && eval $W/venv/bin/python $PR/train_prism.py $ARGS ${RESUME:+--resume}   # RESUME=1이면 model_latest.pt에서 이어감
echo "=== A19_END $(date '+%m-%d %H:%M:%S')"
