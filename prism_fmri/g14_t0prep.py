# G-14 추가 (사용자 확인 15:00): ① test r08 · r09 출발점 json ② train 50개(category별 고르게, seed 0)로 t0 고르기 — 자기 자신 뺀 P-10 sem_vec 검색 → t0 0.5 ~ 0.9 출발점 json
# 사용: python g14_t0prep.py <feat sub-0001.npz> <zgt 폴더> <G-14 in 폴더>
import sys, os, json, numpy as np
F, Z, O = sys.argv[1:4]; f = np.load(F); R = json.load(open(f'{O}/retrieval.json'))
for t in (0.8, 0.9): json.dump({u: {'z': f'{Z}/{v["ret"]}.npy', 't0': t} for u, v in R.items()}, open(f'{O}/ssinit_r0{int(t * 10)}.json', 'w'), indent=0)
ntr = [str(x) for x in f['name_tr']]; ok = np.array([os.path.exists(f'{Z}/{k.split("/")[1]}.npy') for k in ntr]); ntr = [k for k, m in zip(ntr, ok) if m]
S = f['sem_tr'][ok].astype(np.float64); S /= np.linalg.norm(S, axis=1, keepdims=True); C = S @ S.T; np.fill_diagonal(C, -9)
cat = np.array([k.split('/')[0] for k in ntr]); rng = np.random.default_rng(0); cats = sorted(set(cat)); per = {c: 50 // len(cats) for c in cats}
for c in rng.permutation(cats)[: 50 - sum(per.values())]: per[c] += 1
pick = sorted(int(i) for c in cats for i in rng.choice(np.where(cat == c)[0], per[c], replace=False))
T = {}
for i in pick:
    u = ntr[i].split('/')[1]; j = int(C[i].argmax()); T[u] = {'cat': cat[i], 'ret': ntr[j].split('/')[1], 'ret_cat': cat[j], 'cos': round(float(C[i, j]), 4)}
json.dump(T, open(f'{O}/retrieval_t50.json', 'w'), indent=0)
open(f'{O}/t50.txt', 'w').write('\n'.join(T) + '\n'); open(f'{O}/t50_full.txt', 'w').write('\n'.join(ntr[i] for i in pick) + '\n')
for t in (0.5, 0.6, 0.7, 0.8, 0.9): json.dump({u: {'z': f'{Z}/{v["ret"]}.npy', 't0': t} for u, v in T.items()}, open(f'{O}/ssinit_t50_{int(t * 10)}.json', 'w'), indent=0)
print(f'G14_T0PREP train 50 (category별 {min(per.values())} ~ {max(per.values())}) · 검색 같은 category {sum(v["ret_cat"] == v["cat"] for v in T.values())}/50 · cos 평균 {np.mean([v["cos"] for v in T.values()]):.3f}', file=sys.stderr)
