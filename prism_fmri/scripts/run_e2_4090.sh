#!/bin/bash
# E-2 (12-07 총괄 인계, 사용자 확인 22:17): 오늘 모델(P-9 토큰 + 얼린 TRELLIS + 쌍 1 조향 · seed 42) 1번 test 104개 GLB → 5090 8지표용
#  문장 · 조향은 Q-1과 같은 식(P-9 Semantic 예측 "a {범주}", α = 0.5 × clip(app[0], ±2)). Q-1 s01 40개는 같은 입력인지 확인하고 다시 씀(링크) → 나머지 64개 생성
#  + 1단계 구조 점유(ss 모드, CPU noise · bs 1 · seed 42 = gen 1단계와 같음) 104개 → G-12와 IoU 비교용
# 사용: nohup bash run_e2_4090.sh <GPU> > $W/logs/e2.log 2>&1 &   (Q-1이 그 GPU를 쓰는 동안은 기다림)
SD=$(cd "$(dirname "$0")" && pwd); GPU=$1 source $SD/common.sh || exit 1
E=$W/prism_e2; Q=$W/prism_q1; I=$W/prism_g10b/infer_test/sub-0001_keep; TR=$MG/repo/third_party/TRELLIS; TM=microsoft/TRELLIS-text-base
export GEN_LOCK=$E/gen_gpu$1.lock; mkdir -p $E/logs $E/in $E/gen
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
while pgrep -f "run_q1_4090.sh $1 " > /dev/null; do sleep 30; done   # 같은 GPU의 Q-1이 끝날 때까지
[ -z "$(others_on_gpu)" ] || { echo "GPU $1에 다른 사람 — 멈춤"; exit 1; }
echo "=== E-2 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h) | GPU $1"
$W/venv/bin/python - $I $E/in $Q/in/s01 <<'PY'
import sys, os, json, numpy as np
I, O, Q1 = sys.argv[1:]
NM = {'02691156': 'an airplane', '02828884': 'a bench', '02933112': 'a cabinet', '02958343': 'a car', '03001627': 'a chair', '03211117': 'a monitor', '03636649': 'a lamp',
      '03691459': 'a loudspeaker', '04090263': 'a rifle', '04256520': 'a sofa', '04379243': 'a table', '04401088': 'a telephone', '04530566': 'a boat'}
d = np.load(f'{I}/components.npz', allow_pickle=True); cl = [str(c) for c in d['classes']]; pt, st = {}, {}
os.makedirs(f'{O}/tokens', exist_ok=True)
for n, cp, ap in zip(d['name'], d['cls_pred'], d['app']):
    u = str(n).split('/')[-1]; an = NM[cl[int(cp)]]; z = float(ap[0]); pt[u] = an
    st[u] = {'plus': f'{an} with fine surface details and patterns', 'minus': f'{an} with a smooth plain surface', 'alpha': round(0.5 * float(np.clip(z, -2, 2)), 4), 'z': round(z, 4)}
    if not os.path.exists(f'{O}/tokens/{u}.npy'): os.symlink(f'{I}/tokens/{u}.npy', f'{O}/tokens/{u}.npy')
q_pt, q_st = json.load(open(f'{Q1}/prompt_text.json')), json.load(open(f'{Q1}/steer.json'))
same = [u for u in q_pt if q_pt[u] == pt[u] and q_st[u] == st[u] and os.path.realpath(f'{Q1}/tokens/{u}.npy') == os.path.realpath(f'{O}/tokens/{u}.npy')]
assert len(same) == len(q_pt) == 40, ('Q-1 s01과 입력이 다름', len(same))
json.dump(pt, open(f'{O}/prompt_text.json', 'w'), indent=0); json.dump(st, open(f'{O}/steer.json', 'w'), indent=0); json.dump(same, open(f'{O}/reuse_q1.json', 'w'))
print('PREP', len(pt), '개 · Q-1 s01과 입력 같음', len(same))
PY
for u in $(cd $Q/gen/s01 && ls); do [ -e $E/gen/$u ] || ln -s $Q/gen/s01/$u $E/gen/$u; done
mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $E/in/tokens --slat_text $E/in/prompt_text.json --slat_steer $E/in/steer.json --text_model $TM --seed 42 --snap 0,45 --out $E/gen > $E/logs/gen.log 2>&1
grep -aE "GEN_DONE|Error|Traceback" $E/logs/gen.log | tail -2; echo "GEN|$(ls $E/gen/*/*.glb | wc -l)|$(date '+%H:%M:%S')"
mgpy $PR/trellis_tools.py ss --trellis_repo $TR --pred $E/in/tokens --ss_noise cpu --bs 1 --seed 42 --out $E/ss 2>&1 | grep -aE "SS_DONE|Error"
(cd $E/gen && sha256sum */*.glb > $E/glb.sha256); echo "=== E2_DONE $(date '+%m-%d %H:%M:%S') | GLB $(wc -l < $E/glb.sha256) | occ $(ls $E/ss/occ | wc -l)"
