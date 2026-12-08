# G-17 C (CPU): 고정 ViT 몸통 특징(G-16 진단 0의 ㉠, 피험자 1) → 높이 / 바닥 지름 비율 r 릿지, train 1,300에서 물체 단위 5겹 out-of-fold
#  표준화는 fold 안 train 통계, 알파는 fold 안쪽 5겹 교차검증. 범주 안 순열 검정(같은 GT category 안에서만 r 섞기, 1,000번)으로 읽기 p
#  비교: ⓒ 예측 category(P-10 Semantic)의 train 평균 r(이 물체를 뺀 평균) — 물체 단위 절대오차, 범주 안 상관
#  출력: r_pred.json(train104의 out-of-fold 예측 r → g17_B.py --rpred로 ⓓ), C_result.json
# 사용: python g17_C.py --dir /home/oem/jhj/MinD-3D++/prism_g17
import os, sys, json, argparse, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__)); from g17_ratio import points, ratio
p = argparse.ArgumentParser(); p.add_argument('--dir', required=True); p.add_argument('--perm', type=int, default=1000); p.add_argument('--workers', type=int, default=6); a = p.parse_args()
W = '/home/oem/jhj/MinD-3D++'; T = a.dir; rng = np.random.default_rng(0)
allk = [l.strip() for l in open(f'{W}/data/fMRI-Shape/annotations/core_train_list.txt') if l.strip()]
RC = f'{T}/r_train_gt.json'
if not os.path.exists(RC):
    def rgt(k):
        c, u = k.split('/'); f = f'{W}/data/shapenet_b/{c}/{u}/models/model_normalized.obj'
        return (u, c, ratio(points(f))[0]) if os.path.exists(f) else (u, c, None)
    with Pool(a.workers) as pl: R = pl.map(rgt, allk)
    json.dump({u: {'cat': c, 'r': r} for u, c, r in R}, open(RC, 'w'), indent=0)
RG = json.load(open(RC))
F = np.load(f'{W}/prism_g16/feat/sub-0001.npz'); names = [str(x).split('/')[-1] for x in F['name_tr']]; X = F['trunk_tr'].astype(np.float64)
ok = np.array([RG.get(u, {}).get('r') is not None for u in names]); y = np.array([RG[u]['r'] if o else np.nan for u, o in zip(names, ok)])
cat = np.array([RG[u]['cat'] for u in names]); X, y, cat, nm = X[ok], y[ok], cat[ok], [n for n, o in zip(names, ok) if o]
ALPH = np.logspace(-2, 5, 15)
def ridge_fit(Xt, yt, al):
    m, s = Xt.mean(0), Xt.std(0) + 1e-6; Z = (Xt - m) / s; ym = yt.mean(); K = Z @ Z.T / Z.shape[1]
    w = np.linalg.solve(K + al * np.eye(len(Z)), yt - ym); return lambda Xn: ((Xn - m) / s) @ Z.T / Z.shape[1] @ w + ym
def inner_alpha(Xt, yt):
    f = np.arange(len(yt)) % 5; rng.shuffle(f); best, ba = -1e9, ALPH[0]
    for al in ALPH:
        pr = np.zeros_like(yt)
        for k in range(5): pr[f == k] = ridge_fit(Xt[f != k], yt[f != k], al)(Xt[f == k])
        sc = -np.mean((pr - yt) ** 2)
        if sc > best: best, ba = sc, al
    return ba
fold = np.arange(len(y)) % 5; rng.shuffle(fold); oof = np.zeros_like(y); alphas = []
for k in range(5):
    tr, te = fold != k, fold == k; al = inner_alpha(X[tr], y[tr]); alphas.append(float(al)); oof[te] = ridge_fit(X[tr], y[tr], al)(X[te])
# 범주 안 상관 (범주 평균 뺀 나머지끼리) + 범주 안 순열
def within_r(pred, true):
    rp = pred.copy(); rt = true.copy()
    for c in np.unique(cat): m = cat == c; rp[m] -= rp[m].mean(); rt[m] -= rt[m].mean()
    return float(np.corrcoef(rp, rt)[0, 1])
obs = within_r(oof, y); null = []
for _ in range(a.perm):
    yp = y.copy()
    for c in np.unique(cat): m = np.where(cat == c)[0]; yp[m] = y[rng.permutation(m)]
    null.append(within_r(oof, yp))
pv = (np.sum(np.array(null) >= obs) + 1) / (a.perm + 1)
# ⓒ 예측 category 평균(이 물체 빼고) 대비 — train104에서
comp = np.load(f'{T}/infer_train/sub-0001_keep/components.npz', allow_pickle=True); cls = [str(c) for c in comp['classes']]
PRED = {str(n).split('/')[-1]: cls[int(cp)] for n, cp in zip(comp['name'], comp['cls_pred'])}
L = [l.strip().split('/')[1] for l in open(f'{T}/train104.txt') if l.strip()]; idx = {n: i for i, n in enumerate(nm)}
cmean = lambda c, ex: float(np.mean([RG[u]['r'] for u in RG if RG[u]['cat'] == c and RG[u]['r'] is not None and u not in ex]))
ex = set(L)
e_c = [abs(cmean(PRED[u], ex) - RG[u]['r']) for u in L]; e_d = [abs(oof[idx[u]] - RG[u]['r']) for u in L if u in idx]
json.dump({u: float(oof[idx[u]]) for u in L if u in idx}, open(f'{T}/r_pred.json', 'w'), indent=0)
R = {'n_train': int(len(y)), 'alphas': alphas, 'oof_r_all': float(np.corrcoef(oof, y)[0, 1]), 'within_cat_r': obs, 'within_cat_perm_p': float(pv), 'null_mean': float(np.mean(null)),
     'train104_abs_err_c': float(np.mean(e_c)), 'train104_abs_err_d': float(np.mean(e_d)), 'train104_d_better_than_c': int(sum(d < c for d, c in zip(e_d, e_c)))}
json.dump(R, open(f'{T}/C_result.json', 'w'), indent=1); print(json.dumps(R, ensure_ascii=False, indent=1)); print('G17_C_DONE')
