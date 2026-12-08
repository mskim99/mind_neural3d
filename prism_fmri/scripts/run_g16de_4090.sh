#!/bin/bash
# G-16d · G-16e (12-08 총괄 인계, 사용자 확인 20:56): P-10 체크포인트 전체 + 고정 ViT 특징 → 조건 토큰 머리 query 연결, d 보조 정답 / e 짝 맞추기, 학습 범위 = P-10 범위 + 새 경로, 7명, 5,000 step
# 사용: GPU=2 MODE=d LAM=0.06 OUT=d STEPS=5000 bash run_g16de_4090.sh
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
CK=$W/prism_p10/run/model_final.pt; G=$W/prism_g16; O=$G/${OUT:-$MODE}; STEPS=${STEPS:-5000}; mkdir -p $O $G/logs
[ -z "$(others_on_gpu)" ] || { echo "GPU $CUDA_VISIBLE_DEVICES에 다른 사람 — 멈춤"; exit 1; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ARGS=$($W/venv/bin/python - <<PY
import torch, shlex, re
a = torch.load('$CK', map_location='cpu', weights_only=False)['args']
a.update(out_dir='$O', max_step=$STEPS, p9_init='', p9_freeze=1, g16_init='$CK', lam_3d=${LAM:-0.06}, t3d='$G/teacher/uni3d_train_s0.npz', g16v='$MODE', g16v_feats='$G/vfeat_train.npz', g16v_bs=256, save_steps='', save_every=1000, val_every=500 if $STEPS > 500 else $STEPS)
OK = set(re.findall(r"add_argument\('--(\w+)'", open('$PR/train_prism.py').read())) - {'resume'}; a = {k: v for k, v in a.items() if k in OK}
print(' '.join(f'--{k} {shlex.quote(str(v))}' for k, v in a.items() if v != ''))
PY
)
echo "=== G-16$MODE 학습 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h) | GPU $CUDA_VISIBLE_DEVICES | λ ${LAM:-0.06} · step $STEPS → $O"
cd $W/MinD-3D && eval $W/venv/bin/python $PR/train_prism.py $ARGS
echo "=== G16DE_END $(date '+%m-%d %H:%M:%S')"
