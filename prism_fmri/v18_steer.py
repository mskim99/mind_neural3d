# -*- coding: utf-8 -*-
# 11-30 V-18: 정답 값으로 여러 갈래 조향표 만들기 (fMRI 안 씀) — trellis_tools.py gen --steer_runs 입력 {태그: {uid: {"branches": [...]}}}
#  pilot: 범주를 맞힌 물체 8개(범주마다 test 순서 첫 물체, 8개 범주) × 후보마다 α = +1 · −1 → 태그 <후보>_p · <후보>_m (그 갈래 하나만)
#  main : α_k = k × clip(정답 z_k, ±2), k = 0.5
#     c1 = ① 지금 방식 (pc1_cur 한 갈래) · c3 = ③ 두 갈래 (pc1_cur + PC2 후보) · c4 = ④ 대역 갈래 (low · mid · high 후보, 파일럿에서 남은 것만)
#     a_m1 · a_m05 · a_p05 · a_p1 = ② 최적 세기 재료 (pc1_cur, 모든 물체 같은 α = −1 · −0.5 · +0.5 · +1; 고르기는 로컬 분석)
#  --use: main에서 쓸 후보 (예: pc2=pc2_a,low=low_a,mid=,high=high_b — 비우면 그 갈래 뺌)
# 사용: python -I v18_steer.py --mode pilot|main --targets data/v18/targets.json --cands data/v18/cands.json --base_prompt …/prompt_text.json --test_list …/core_test_list.txt --out runs.json [--sets c1,c3,c4] [--use …]
import json, argparse, numpy as np
p = argparse.ArgumentParser()
for k in ('mode', 'targets', 'cands', 'base_prompt', 'test_list', 'out'): p.add_argument('--' + k, required=True)
p.add_argument('--k', type=float, default=0.5); p.add_argument('--sets', default='c1,c3,c4'); p.add_argument('--use', default='pc2=pc2_a,low=low_a,mid=mid_a,high=high_a')
p.add_argument('--n_pilot', type=int, default=8)
a = p.parse_args()
T = json.load(open(a.targets))['targets']; CA = {k: v for k, v in json.load(open(a.cands, encoding='utf-8')).items() if not k.startswith('_')}
BASE = json.load(open(a.base_prompt, encoding='utf-8'))
SYN = {'02691156': 'airplane', '02828884': 'bench', '02933112': 'cabinet', '02958343': 'car', '03001627': 'chair', '03211117': 'monitor', '03636649': 'lamp', '03691459': 'loudspeaker', '04090263': 'rifle', '04256520': 'sofa', '04379243': 'table', '04401088': 'telephone', '04530566': 'boat'}
TE = [l.strip() for l in open(a.test_list) if l.strip()]; U = [k.split('/')[-1] for k in TE]; CAT = {k.split('/')[-1]: k.split('/')[0] for k in TE}
def br(c, u, al): return {'plus': CA[c]['plus'].format(an=BASE[u]), 'minus': CA[c]['minus'].format(an=BASE[u]), 'alpha': round(float(al), 4)}
clip = lambda z: a.k * float(np.clip(z, -2, 2))
R = {}
if a.mode == 'pilot':
    ok = [u for u in U if BASE[u].split(' ', 1)[1] == SYN[CAT[u]]]; seen, P = set(), []
    for u in ok:
        if CAT[u] not in seen: seen.add(CAT[u]); P.append(u)
    P = P[:a.n_pilot]; assert len(P) == a.n_pilot, f'범주 맞힌 범주 {len(P)}개'
    for c in CA:
        for sg, al in (('p', 1.0), ('m', -1.0)): R[f'{c}_{sg}'] = {u: {'branches': [br(c, u, al)]} for u in P}
    print('파일럿 물체', [(u, SYN[CAT[u]]) for u in P])
else:
    use = dict(x.split('=') for x in a.use.split(','))
    for s in a.sets.split(','):
        if s == 'c1': R[s] = {u: {'branches': [br('pc1_cur', u, clip(T[u]['pc1']))]} for u in U}
        elif s == 'c3':
            assert use.get('pc2'), 'c3에는 PC2 후보 필요'; R[s] = {u: {'branches': [br('pc1_cur', u, clip(T[u]['pc1'])), br(use['pc2'], u, clip(T[u]['pc2']))]} for u in U}
        elif s == 'c4':
            G = [g for g in ('low', 'mid', 'high') if use.get(g)]; assert G, 'c4 갈래 없음'
            R[s] = {u: {'branches': [br(use[g], u, clip(T[u][g])) for g in G]} for u in U}
        elif s.startswith('a_'):
            al = {'a_m1': -1.0, 'a_m05': -0.5, 'a_p05': 0.5, 'a_p1': 1.0}[s]; R[s] = {u: {'branches': [br('pc1_cur', u, al)]} for u in U}
    for s, D in R.items():
        A = np.array([[b['alpha'] for b in D[u]['branches']] for u in U]); print(f'V18_STEER {s}: 갈래 {A.shape[1]} · 평균 |α_k| {np.round(np.abs(A).mean(0), 3).tolist()} · ±1에 걸림 {(np.abs(A) >= 2 * a.k - 1e-9).sum(0).tolist()}', flush=True)
json.dump(R, open(a.out, 'w'), indent=1); print('saved', a.out, list(R))
