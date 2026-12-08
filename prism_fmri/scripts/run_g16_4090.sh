#!/bin/bash
# G-16 1단계 (12-08 총괄 인계, 진단 0 통과 19:01): P-10 체크포인트 전체에서 + Uni3D 3D 형상 보조 정답(Mixed 풀링 → MLP), 학습 범위 = P-10 범위 + Temporal Stem · shared · frame_emb, 7명, 5,000 step
# 사용: GPU=2 LAM=0.06 OUT=lam006 STEPS=5000 nohup bash run_g16_4090.sh > $W/prism_g16/logs/<OUT>.log 2>&1 &
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
CK=$W/prism_p10/run/model_final.pt; G=$W/prism_g16; O=$G/${OUT:-run}; STEPS=${STEPS:-5000}; mkdir -p $O $G/logs
[ -z "$(others_on_gpu)" ] || { echo "GPU $CUDA_VISIBLE_DEVICES에 다른 사람 — 멈춤"; exit 1; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ARGS=$($W/venv/bin/python - <<PY
import torch, shlex, re
a = torch.load('$CK', map_location='cpu', weights_only=False)['args']
a.update(out_dir='$O', max_step=$STEPS, p9_init='', p9_freeze=1, g16_init='$CK', lam_3d=${LAM:-0.06}, t3d='$G/teacher/uni3d_train_s0.npz', save_steps='', save_every=1000, val_every=500 if $STEPS > 500 else $STEPS, bs=${BS:-14})
OK = set(re.findall(r"add_argument\('--(\w+)'", open('$PR/train_prism.py').read())) - {'resume'}; a = {k: v for k, v in a.items() if k in OK}
print(' '.join(f'--{k} {shlex.quote(str(v))}' for k, v in a.items() if v != ''))
PY
)
echo "=== G-16 학습 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h) | GPU $CUDA_VISIBLE_DEVICES | λ ${LAM:-0.06} · step $STEPS → $O"
cd $W/MinD-3D && eval $W/venv/bin/python $PR/train_prism.py $ARGS
echo "=== G16_END $(date '+%m-%d %H:%M:%S')"
