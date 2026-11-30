# -*- coding: utf-8 -*-
# 11-30 V-18: 조향 갈래별 정답 값 (test 104개, 피험자와 무관) → data/v18/targets.json
#  pc1 · pc2 = V-10 head 정답(head_s01.npz true: 질감 통계 12개의 범주 평균 뺀 값 / train σ → train PCA → 범주 평균 뺌 / train σ, PC1 부호 = band_hi 양의 상관)
#  low · mid · high = 질감 통계 12개(v9_feat tex_ob, 대역 3 × 방향 4)에서 정답 범주 train 평균을 뺀 값을 대역마다 방향 4개 평균 → train σ로 나눔
#     대역: low 4 ~ 16 · mid 16 ~ 48 · high 48 ~ 160 주기 (v9_feat.py BANDS), tex_ob 순서 = 대역 × 방향 → low 0-3 · mid 4-7 · high 8-11
# 사용 (로컬): python -I -X utf8 v18_targets.py --v9 …/v9_feat.npz --head …/head_s01.npz --ann …/annotations --out data/v18/targets.json
import json, argparse, numpy as np
p = argparse.ArgumentParser()
for k in ('v9', 'head', 'ann', 'out'): p.add_argument('--' + k, required=True)
a = p.parse_args()
lst = lambda s: [l.strip() for l in open(f'{a.ann}/core_{s}_list.txt') if l.strip()]
TR, TE = lst('train'), lst('test'); cat = lambda k: k.split('/')[0]; uid = lambda k: k.split('/')[-1]
Z = np.load(a.v9); K = {str(k): i for i, k in enumerate(Z['keys'])}; T = Z['tex_ob'].astype(np.float64)
ttr, tte = T[[K[k] for k in TR]], T[[K[k] for k in TE]]
cm = {c: ttr[[i for i, k in enumerate(TR) if cat(k) == c]].mean(0) for c in sorted({cat(k) for k in TR})}
rtr = ttr - np.stack([cm[cat(k)] for k in TR]); rte = tte - np.stack([cm[cat(k)] for k in TE])
G = {'low': slice(0, 4), 'mid': slice(4, 8), 'high': slice(8, 12)}; out = {}; info = {}
for g, sl in G.items():
    gtr, gte = rtr[:, sl].mean(1), rte[:, sl].mean(1); sd = gtr.std(); info[g] = {'train_sd': round(float(sd), 4), 'test_sd_z': round(float((gte / sd).std()), 3)}
    for k, v in zip(TE, gte / sd): out.setdefault(uid(k), {})[g] = round(float(v), 4)
H = np.load(a.head); hu = [str(u) for u in H['uid']]
for u, (p1, p2) in zip(hu, H['true'][:, :2]): out[u]['pc1'] = round(float(p1), 4); out[u]['pc2'] = round(float(p2), 4)
assert len(out) == 104 and all(len(v) == 5 for v in out.values())
M = np.array([[out[uid(k)][n] for n in ('pc1', 'pc2', 'low', 'mid', 'high')] for k in TE]); C = np.corrcoef(M.T)
info['corr_test'] = {'names': ['pc1', 'pc2', 'low', 'mid', 'high'], 'r': np.round(C, 3).tolist()}
info['PC_loadings'] = np.round(H['Vt'], 3).tolist()
json.dump({'targets': out, 'info': info}, open(a.out, 'w'), indent=1); print(json.dumps(info, indent=1))
