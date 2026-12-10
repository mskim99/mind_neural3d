# G-21 (CPU): fMRI 예측 3D 임베딩의 분산 재조정 진단 — 학습 · 생성 없음, train만
#  G-19f와 같은 릿지(고정 ViT 몸통 1,024 → 점유 규칙 Uni3D 1,024, 범주 층화 5겹 OOF, 표준화 · 알파 fold 안)로 train 1,299 OOF 예측
#  축별 보정 y′ = μ + (σ_GT / σ_OOF)(ŷ − μ): μ · σ_GT · σ_OOF는 train 검증 104를 **뺀** train 물체의 OOF 예측 · GT로만 → train 검증 104에 적용
#  비교(train 검증 104, 자기 GT와 cos): ⓐ 예측 범주 평균(자기 · 104 뺀 train 평균) ⓑ 기존 OOF 예측 ⓒ 보정 예측 ⓓ 보정 예측을 같은 예측 범주 안에서 UID 섞기(대조)
#  판정: 예측 범주 맞은 물체에서 ⓒ − ⓐ 짝차 95 % 하한 > 0 그리고 ⓓ에서 이득이 사라짐
# 사용: python g21.py --out /home/oem/jhj/MinD-3D++/prism_g21
import os, json, argparse, numpy as np
p = argparse.ArgumentParser(); p.add_argument('--out', required=True); a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
W = '/home/oem/jhj/MinD-3D++'; rng = np.random.default_rng(0)
Z = np.load(f'{W}/prism_g19/in/gt_emb_train.npz'); zn = [str(x).split('/')[-1] for x in Z['name']]; zi = {u: i for i, u in enumerate(zn)}
zc = {u: str(x).split('/')[0] for u, x in zip(zn, Z['name'])}; zok = Z['ok'].astype(bool) if 'ok' in Z else np.ones(len(zn), bool)
E = Z['emb'].astype(np.float64); E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-8
F = np.load(f'{W}/prism_g16/feat/sub-0001.npz'); fn = [str(x).split('/')[-1] for x in F['name_tr']]
U = [u for u in fn if u in zi and zok[zi[u]]]; X = np.stack([F['trunk_tr'][fn.index(u)] for u in U]).astype(np.float64); Y = np.stack([E[zi[u]] for u in U]); CT = np.array([zc[u] for u in U])
comp = np.load(f'{W}/prism_g17/infer_train/sub-0001_keep/components.npz', allow_pickle=True); cls = [str(c) for c in comp['classes']]
PC = {str(n).split('/')[-1]: cls[int(cp)] for n, cp in zip(comp['name'], comp['cls_pred'])}
L104 = [l.strip() for l in open(f'{W}/prism_g19/in/train104_uid.txt') if l.strip()]; S104 = set(L104); idx = {u: i for i, u in enumerate(U)}
N_ = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-8)
def strat_folds(cats, k=5, seed=0):
    r = np.random.default_rng(seed); f = np.zeros(len(cats), int)
    for c in np.unique(cats): ii = np.where(cats == c)[0]; r.shuffle(ii); f[ii] = np.arange(len(ii)) % k
    return f
ALPH = np.logspace(-2, 5, 15)
def ridge(Xt, Yt):
    m, s = Xt.mean(0), Xt.std(0) + 1e-6; Zt = (Xt - m) / s; ym = Yt.mean(0); K = Zt @ Zt.T / Zt.shape[1]; w_, V_ = np.linalg.eigh(K); VT = V_.T @ (Yt - ym)
    return lambda Xn, al: ((Xn - m) / s) @ Zt.T / Zt.shape[1] @ (V_ @ (VT / (w_ + al)[:, None])) + ym
FOLD = strat_folds(CT); OOF = np.zeros_like(Y); AL = []
for k in range(5):
    tr, te = np.where(FOLD != k)[0], np.where(FOLD == k)[0]; fi = strat_folds(CT[tr], seed=1); sc = np.zeros(len(ALPH))
    for j in range(5):
        itr, ite = tr[fi != j], tr[fi == j]; r = ridge(X[itr], Y[itr])
        for ia, al in enumerate(ALPH): sc[ia] += np.sum(np.sum(N_(r(X[ite], al)) * Y[ite], 1))
    al = ALPH[np.argmax(sc)]; AL.append(float(al)); OOF[te] = ridge(X[tr], Y[tr])(X[te], al)
fit = np.array([u not in S104 for u in U]); ev = np.array([idx[u] for u in L104])
mu = Y[fit].mean(0); sg = Y[fit].std(0); so = OOF[fit].std(0) + 1e-8; ratio = sg / so
CAL = mu + ratio * (OOF - mu)
cm = {c: N_(Y[fit][CT[fit] == c].mean(0)) for c in np.unique(CT)}
A_ = np.stack([cm[PC[u]] for u in L104]); B_ = N_(OOF[ev]); C_ = N_(CAL[ev]); y = Y[ev]
pcs = np.array([PC[u] for u in L104]); D_ = C_.copy()
for c in np.unique(pcs):
    ii = np.where(pcs == c)[0]
    if len(ii) > 1: D_[ii] = C_[rng.permutation(ii)]
cos = lambda P: np.sum(P * y, 1); ca, cb, cc, cd = cos(A_), cos(B_), cos(C_), cos(D_)
ok = np.array([PC[u] == zc[u] for u in L104])
def boot(x, B=2000):
    bs = [rng.choice(x, len(x)).mean() for _ in range(B)]; return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
def afc(P):
    acc = []
    for i, u in enumerate(L104):
        jj = [j for j, v in enumerate(L104) if zc[v] == zc[u] and j != i]; acc.append(np.mean(P[i] @ y[i] > P[i] @ y[jj].T))
    return float(np.mean(acc))
R = {'alphas': AL, 'ratio_mean': float(ratio.mean()), 'ratio_median': float(np.median(ratio)), 'oof_norm_mean': float(np.linalg.norm(OOF[fit], axis=1).mean()),
     'n104': len(L104), 'n_catok': int(ok.sum()),
     'cos': {k: {'all': float(v.mean()), 'catok': float(v[ok].mean()), 'catx': float(v[~ok].mean()) if (~ok).any() else None} for k, v in (('a_cmean', ca), ('b_oof', cb), ('c_cal', cc), ('d_cal_shuf', cd))},
     'c_minus_a': {'catok_mean': float((cc - ca)[ok].mean()), 'catok_ci95': boot((cc - ca)[ok]), 'catok_win': float(np.mean((cc - ca)[ok] > 0)), 'all_mean': float((cc - ca).mean()), 'all_ci95': boot(cc - ca)},
     'd_minus_a': {'catok_mean': float((cd - ca)[ok].mean()), 'catok_ci95': boot((cd - ca)[ok])},
     'c_minus_b': {'catok_mean': float((cc - cb)[ok].mean()), 'catok_ci95': boot((cc - cb)[ok])},
     'afc': {'a_cmean': afc(A_), 'b_oof': afc(B_), 'c_cal': afc(C_), 'd_cal_shuf': afc(D_)}}
g = R['c_minus_a']['catok_ci95'][0] > 0 and R['d_minus_a']['catok_mean'] < R['c_minus_a']['catok_mean'] / 2
R['verdict'] = 'pass' if g else 'fold'
json.dump(R, open(f'{a.out}/g21_result.json', 'w'), indent=1); print(json.dumps(R, indent=1)); print('G21_DONE')
