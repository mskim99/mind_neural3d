#!/bin/bash
# G-12 ② 학습 (12-07 총괄 인계, 사용자 확인 22:17): 정답 토큰 = 6뷰(prism_g12/dv/v2 ~ v7), P-9 체크포인트 전체에서 시작해 Transformer Decoder · 출력층 · query · type_emb + 뷰 번호 임베딩 6개(0 초기화)만 학습
#  설정 = P-9 체크포인트 args 그대로(bs 14 · lr 1e-4 · warmup 500 · 손실 그대로) + --g12_init <P-9> --tok_views 6 --tok_dir prism_g12/dv (--p9_init · --p9_freeze 끔), 손실 = 6뷰 전부의 MSE + (1 − cos) 평균 (TVS=1이면 표본마다 뷰 하나)
# 사용: STEPS=50 OUT=smoke … 또는 STEPS=5000 OUT=run nohup bash run_g12_4090.sh <GPU> > $W/logs/g12_<OUT>.log 2>&1 &
SD=$(cd "$(dirname "$0")" && pwd); GPU=$1 source $SD/common.sh || exit 1
CK=$W/prism_p9/run/model_final.pt; O=$W/prism_g12/${OUT:-run}; STEPS=${STEPS:-5000}; mkdir -p $O
[ -z "$(others_on_gpu)" ] || { echo "GPU $1에 다른 사람 — 멈춤"; exit 1; }
for k in 2 3 4 5 6 7; do [ $(ls $W/prism_g12/dv/v$k | wc -l) -ge 1404 ] || { echo "정답 토큰 v$k 모자람 — 멈춤"; exit 1; }; done
ARGS=$($W/venv/bin/python - <<PY
import torch, shlex, re
a = torch.load('$CK', map_location='cpu', weights_only=False)['args']
a.update(out_dir='$O', max_step=$STEPS, p9_init='', p9_freeze=0, g12_init='$CK', tok_views=6, tok_dir='$W/prism_g12/dv', tok_view_sample=${TVS:-0}, save_steps='', save_every=1000, val_every=500 if $STEPS > 500 else $STEPS)
OK = set(re.findall(r"add_argument\('--(\w+)'", open('$PR/train_prism.py').read())) - {'resume'}; a = {k: v for k, v in a.items() if k in OK}
print(' '.join(f'--{k} {shlex.quote(str(v))}' for k, v in a.items() if v != ''))
PY
)
echo "=== G-12 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h) | GPU $1 | step $STEPS → $O"
cd $W/MinD-3D && eval $W/venv/bin/python $PR/train_prism.py $ARGS
echo "=== G12_END $(date '+%m-%d %H:%M:%S')"
