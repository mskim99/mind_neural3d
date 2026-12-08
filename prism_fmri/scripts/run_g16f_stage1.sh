#!/bin/bash
# G-16f 1단계 (12-09): 0단계 토큰 변화 ≥ 1 % → ① · ② · ③ × 104 구조(1단계)만 생성(trellis_tools ss, seed 42) → GT IoU · 짝차 bootstrap (g16f_stage1.py). GPU 0
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
D=$W/prism_g16f; PY=$W/venv/bin/python
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
echo "=== G-16f 1단계 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h)"
$PY - $D <<'P'
import sys, os, numpy as np, torch
D = sys.argv[1]; t = torch.load(f'{D}/stage0_tokens.pt', weights_only=False)
for s, k in (('self', 'T1'), ('off', 'T2'), ('donor', 'T3')):
    os.makedirs(f'{D}/tok_{s}', exist_ok=True)
    for u, x in zip(t['names'], t[k]): np.save(f'{D}/tok_{s}/{u}.npy', x.numpy())
print('TOK_WRITTEN', len(t['names']))
P
wait_gpu_free g16f1
for s in self off donor; do freewait 12000
  mgpy $PR/trellis_tools.py ss --trellis_repo $MG/repo/third_party/TRELLIS --pred $D/tok_$s --ss_noise cpu --bs 1 --seed 42 --out $D/ss_$s 2>&1 | grep -aE "SS_DONE|Error|Traceback"; done
mgpy $PR/g16f_stage1.py $D 2>&1 | tail -40
echo "=== G16F_STAGE1_DONE_SH $(date +%H:%M:%S)"
