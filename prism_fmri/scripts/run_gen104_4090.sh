#!/bin/bash
# 체크포인트 하나로 1번 test 104 생성 (12-08 P-10용, E-2와 같은 설정): 추론 → 문장 "a {Semantic 예측}" · 쌍 1 조향 α = 0.5 × clip(app[0], ±2) → 얼린 TRELLIS seed 42 (GPU 0 · 3 반씩, GPU마다 잠금) + 1단계 점유 + 렌더 0 · 45 → sha256
# 사용: CK=<체크포인트> OUT=<폴더> nohup bash run_gen104_4090.sh > $W/logs/<이름>.log 2>&1 &
SD=$(cd "$(dirname "$0")" && pwd); GPU=3 source $SD/common.sh || exit 1
G=$OUT; DR=$W/data/fMRI-Shape; TR=$MG/repo/third_party/TRELLIS; TM=microsoft/TRELLIS-text-base; mkdir -p $G/logs $G/in
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
for g in 0 3; do [ -z "$(CUDA_VISIBLE_DEVICES=$g others_on_gpu)" ] || { echo "GPU $g에 다른 사람 — 멈춤"; exit 1; }; done
echo "=== 104 생성 시작 $(date '+%m-%d %H:%M:%S') | $CK | 코드 $(cd $PR && git log -1 --format=%h)"
I=$G/infer_test/sub-0001_keep
[ $(ls $I/tokens 2>/dev/null | wc -l) -ge 104 ] || (cd $W/MinD-3D && $W/venv/bin/python $PR/infer_prism.py --repo $W/MinD-3D --data_root $DR --ckpt $CK --subs sub-0001 --split test --perceptive keep --out $G/infer_test) 2>&1 | grep -aE "범주 정확도|Error"
$W/venv/bin/python - $I $G/in <<'PY'
import sys, os, json, numpy as np
I, O = sys.argv[1:]
NM = {'02691156': 'an airplane', '02828884': 'a bench', '02933112': 'a cabinet', '02958343': 'a car', '03001627': 'a chair', '03211117': 'a monitor', '03636649': 'a lamp',
      '03691459': 'a loudspeaker', '04090263': 'a rifle', '04256520': 'a sofa', '04379243': 'a table', '04401088': 'a telephone', '04530566': 'a boat'}   # E-2 · Q-1과 같은 낱말
d = np.load(f'{I}/components.npz', allow_pickle=True); cl = [str(c) for c in d['classes']]; pt, st = {}, {}
for n, cp, ap in zip(d['name'], d['cls_pred'], d['app']):
    u = str(n).split('/')[-1]; an = NM[cl[int(cp)]]; z = float(ap[0]); pt[u] = an
    st[u] = {'plus': f'{an} with fine surface details and patterns', 'minus': f'{an} with a smooth plain surface', 'alpha': round(0.5 * float(np.clip(z, -2, 2)), 4), 'z': round(z, 4)}
json.dump(pt, open(f'{O}/prompt_text.json', 'w'), indent=0); json.dump(st, open(f'{O}/steer.json', 'w'), indent=0); print('PREP', len(pt))
PY
ls $I/tokens | sed 's/\.npy$//' > $G/all.txt; split -n l/2 -d $G/all.txt $G/half_
for g in 0 3; do h=$G/half_0$([ $g = 0 ] && echo 0 || echo 1)
  (export CUDA_VISIBLE_DEVICES=$g GEN_LOCK=$G/gen_gpu$g.lock; mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $I/tokens --gen_names $h --slat_text $G/in/prompt_text.json --slat_steer $G/in/steer.json --text_model $TM --seed 42 --save_occ 1 --snap 0,45 --out $G/gen > $G/logs/gen_gpu$g.log 2>&1) &
done; wait
grep -ahE "GEN_DONE|Error|Traceback" $G/logs/gen_gpu*.log | sort | uniq -c; echo "GEN|$(ls $G/gen/*/*.glb | wc -l)|$(date '+%H:%M:%S')"
(cd $G/gen && sha256sum */*.glb > $G/glb.sha256); (cd $I && sha256sum -b tokens/*.npy > $G/tok.sha256); echo "=== GEN104_DONE $(date '+%m-%d %H:%M:%S') | GLB $(wc -l < $G/glb.sha256)"
