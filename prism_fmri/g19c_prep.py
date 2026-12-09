# G-19c: test 104 가이던스 목표 = Semantic 예측 category의 train 평균 Uni3D(점유 규칙, gt_emb_train.npz, ok만), L2 정규화. test GT 범주 · 임베딩 안 씀
# 사용: python g19c_prep.py <components.npz(test)> <gt_emb_train.npz> <out 폴더>
import sys, os, json, numpy as np
C, GE, O = sys.argv[1:4]; os.makedirs(f'{O}/emb', exist_ok=True)
comp = np.load(C, allow_pickle=True); cls = [str(c) for c in comp['classes']]; Z = np.load(GE)
cat = np.array([str(x).split('/')[0] for x in Z['name']]); ok = Z['ok'].astype(bool) if 'ok' in Z else np.ones(len(cat), bool); E = Z['emb'].astype(np.float64)
M, N = {}, {}
for c in np.unique(cat):
    m = E[(cat == c) & ok].mean(0); M[c] = m / np.linalg.norm(m); N[c] = int(((cat == c) & ok).sum())
G, P = {}, {}
for n, cp in zip(comp['name'], comp['cls_pred']):
    u = str(n).split('/')[-1]; c = cls[int(cp)]; np.save(f'{O}/emb/{u}_cmean.npy', M[c].astype(np.float32)); G[u] = f'{O}/emb/{u}_cmean.npy'; P[u] = c
json.dump(G, open(f'{O}/guide_cmean.json', 'w'), indent=0); json.dump({'pred_cat': P, 'n_train_per_cat': N}, open(f'{O}/prep_info.json', 'w'), indent=1)
print('G19C_PREP', len(G), 'category별 train 수', N)
