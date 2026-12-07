#!/bin/bash
# P-10 (12-07 총괄 인계, 사용자 확인 23:44): Perceptive 단에서 Match to Bank(r_k, w_k)만 Semantic 출력 sem_vec(기울기 끊음) → 표준화 → Linear · BN [256] "고르기 Bank"로. Bank U_s · ΔS · Profile · z_B · FiLM은 S-3(perceptive) 그대로. GPU 3
#  설정 = S-3 체크포인트 args 그대로 + --match_in sem --bank_temp 1 --p9_init <S-3> --p9_freeze 1 --max_step $STEPS (bs 14 · lr 1e-4 · warmup 500 · 손실 그대로)
# 사용: STEPS=50 OUT=smoke … 또는 STEPS=5000 OUT=run nohup bash run_p9_4090.sh > $W/logs/p9_<OUT>.log 2>&1 &
SD=$(cd "$(dirname "$0")" && pwd); GPU=3 source $SD/common.sh || exit 1
CK=$W/prism_full/aup_app_v384_noshapehead_semblock_nopatch_bank/model_final_4090.pt; O=$W/prism_p10/${OUT:-run}; STEPS=${STEPS:-5000}; mkdir -p $O
[ -z "$(others_on_gpu)" ] || { echo "GPU 3에 다른 사람 — 멈춤"; exit 1; }
ARGS=$($W/venv/bin/python - <<PY
import torch, shlex
a = torch.load('$CK', map_location='cpu', weights_only=False)['args']
a.update(match_in="sem", out_dir='$O', max_step=$STEPS, bank_temp=1, p9_init='$CK', p9_freeze=1, save_steps='', save_every=1000, val_every=500 if $STEPS > 500 else $STEPS)
import re; OK = set(re.findall(r"add_argument\('--(\w+)'", open('$PR/train_prism.py').read())) - {'resume'}; a = {k: v for k, v in a.items() if k in OK}   # train_prism 인자만 (계산값 v_res 등이 --v_res_basis 줄임으로 잘못 먹히지 않게)
print(' '.join(f'--{k} {shlex.quote(str(v))}' for k, v in a.items() if v != ''))   # 빈 값은 기본값과 같아 뺌
PY
)
echo "=== P-10 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h) | GPU 3 | step $STEPS → $O"
cd $W/MinD-3D && eval $W/venv/bin/python $PR/train_prism.py $ARGS
echo "=== P10_END $(date '+%m-%d %H:%M:%S')"
