#!/bin/bash
# G-16 qual31 생성 (사용자 19:58: 관문 기다리지 말고): 그 모델의 1번 test 추론(진단 1 infer_test) → P-10 생성과 같은 설정(문장 "a {Semantic 예측}" · 쌍 1 조향 α = 0.5 × clip(app[0], ±2) · 얼린 TRELLIS · seed 42, 밝기 쌍 없음)
# 사용: GPU=<2|3> N=<lam006|lam025> bash run_g16gen_4090.sh
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
G=$W/prism_g16; R=$G/diag_$N; I=$R/infer_test/sub-0001_keep; O=$G/gen_$N; TR=$MG/repo/third_party/TRELLIS; TM=microsoft/TRELLIS-text-base; mkdir -p $O/in
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
[ -z "$(others_on_gpu)" ] || { echo "GPU $CUDA_VISIBLE_DEVICES에 다른 사람 — 멈춤"; exit 1; }
echo "=== G-16 생성 $N $(date '+%m-%d %H:%M:%S') | GPU $CUDA_VISIBLE_DEVICES | 코드 $(cd $PR && git log -1 --format=%h)"
$W/venv/bin/python - $I $O/in <<'PY'
import sys, json, numpy as np
I, O = sys.argv[1:]
NM = {'02691156': 'an airplane', '02828884': 'a bench', '02933112': 'a cabinet', '02958343': 'a car', '03001627': 'a chair', '03211117': 'a monitor', '03636649': 'a lamp',
      '03691459': 'a loudspeaker', '04090263': 'a rifle', '04256520': 'a sofa', '04379243': 'a table', '04401088': 'a telephone', '04530566': 'a boat'}   # P-10 · E-2와 같은 낱말
d = np.load(f'{I}/components.npz', allow_pickle=True); cl = [str(c) for c in d['classes']]; pt, st = {}, {}
for n, cp, ap in zip(d['name'], d['cls_pred'], d['app']):
    u = str(n).split('/')[-1]; an = NM[cl[int(cp)]]; z = float(ap[0]); pt[u] = an
    st[u] = {'plus': f'{an} with fine surface details and patterns', 'minus': f'{an} with a smooth plain surface', 'alpha': round(0.5 * float(np.clip(z, -2, 2)), 4), 'z': round(z, 4)}
json.dump(pt, open(f'{O}/prompt_text.json', 'w'), indent=0); json.dump(st, open(f'{O}/steer.json', 'w'), indent=0); print('PREP', len(pt), file=sys.stderr)
PY
export GEN_LOCK=$G/gen_gpu$CUDA_VISIBLE_DEVICES.lock
mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $I/tokens --gen_names ${NAMES:-$W/prism_g14/q31.txt} --slat_text $O/in/prompt_text.json --slat_steer $O/in/steer.json --text_model $TM --seed 42 --save_occ 1 --out $O/gen 2>&1 | grep -aE "\[gen |GEN_DONE|Error|Traceback"
echo "=== G16_GEN_DONE $(date '+%m-%d %H:%M:%S')"
