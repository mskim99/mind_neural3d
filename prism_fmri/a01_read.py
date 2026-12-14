# -*- coding: utf-8 -*-
# A01 판독 (CPU, 학습 없음 = 판독기만 train에서 맞춤): 특징 ⓐ~ⓔ × 외형 값 ①~⑤ × 네 칸(가 · 나 · 다 · 라), 7명
#  판독기 둘: 선형 릿지(특징 train 표준화, 쌍대식 K = X Xᵀ — 원식과 같은 해) · 커널 릿지(A-11 · A-22: train 평균 빼고 단위 길이 → 코사인 커널)
#   λ = train 5겹(물체 순서 기준 k % 5) 예측 상관 평균 최고, 격자 LAMS × K 대각 평균. 고른 뒤 train 전부로 맞춰 test 104에 적용
#  외형 값: ① 세밀함(1, ok만) ② L*a*b*(3) ③ 저해상도 그림 PCA 10 ④ AlexNet 2층 PCA 10 — PCA는 train 물체(그 피험자 train)로 맞춤 ⑤ 범주(13, 원핫 릿지 → argmax 정확도)
#  칸: 범주 평균 = train 물체의 실제 범주별 평균, test에는 test 물체의 실제 범주 평균(train에서 구한 것)을 뺌 (진단이라 허용)
#   가 = 특징 그대로 · 정답 그대로 / 나 = 특징 그대로 · 정답 범주 평균 뺌 / 다 = 특징 범주 평균 뺌 · 정답 그대로 / 라 = 둘 다 뺌
#  값 = test 차원별 Pearson의 차원 평균 (+ 범주 안 상관: test 범주마다 예측 · 정답 평균 뺀 뒤 상관)
#  ⓐ − ⓑ (라 칸): test 물체 다시 뽑기 2,000번 95 % 구간 (피험자별)
# 사용: python a01_read.py <feat 폴더> <targets npz> <out json>
import os, sys, json, glob, numpy as np
FD, TG, OUT = sys.argv[1:4]; rng = np.random.default_rng(0)
LAMS = [1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1, 3, 10, 30]
T = np.load(TG); TU = {str(u): i for i, u in enumerate(T['uids'])}
def pcorr(P, Y):
    P = P - P.mean(0); Y = Y - Y.mean(0); d = np.sqrt((P * P).sum(0) * (Y * Y).sum(0)); return np.where(d > 0, (P * Y).sum(0) / np.maximum(d, 1e-12), np.nan)
def cat_center(A, cats, ref_A=None, ref_c=None):
    ref_A = A if ref_A is None else ref_A; ref_c = cats if ref_c is None else ref_c; out = A.copy()
    for c in np.unique(cats): out[cats == c] -= ref_A[ref_c == c].mean(0)
    return out
def kernels(Xtr, Xte, kind):
    if kind == 'lin':
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; a, b = (Xtr - mu) / sd, (Xte - mu) / sd
    else:
        mu = Xtr.mean(0); a = Xtr - mu; b = Xte - mu; a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-9; b /= np.linalg.norm(b, axis=1, keepdims=True) + 1e-9
    return a @ a.T, b @ a.T
def fit_pred(Ktr, Kte, Ytr, lam):   # 쌍대 릿지, 절편 = Y 평균
    m = Ytr.mean(0); n = len(Ktr); A = np.linalg.solve(Ktr + lam * np.trace(Ktr) / n * np.eye(n), Ytr - m); return Kte @ A + m
def readout(Xtr, Xte, Ytr, okt, kind, score):
    Ktr, Kte = kernels(Xtr, Xte, kind); n = len(Ktr); fold = np.arange(n) % 5; best, bl = -9, LAMS[0]
    for lam in LAMS:
        P = np.zeros_like(Ytr)
        for f in range(5):
            tr, va = (fold != f) & okt, fold == f; P[va] = fit_pred(Ktr[np.ix_(tr, tr)], Ktr[np.ix_(va, tr)], Ytr[tr], lam)
        s = score(P[okt], Ytr[okt])
        if s > best: best, bl = s, lam
    return fit_pred(Ktr[np.ix_(okt, okt)], Kte[:, okt], Ytr[okt], bl), bl
mcorr = lambda P, Y: float(np.nanmean(pcorr(P, Y)))
acc = lambda P, Y: float((P.argmax(1) == Y.argmax(1)).mean())
def wcorr(P, Y, cats):
    return float(np.nanmean(pcorr(cat_center(P, cats), cat_center(Y, cats))))
FEATS = ['a1024', 'v384', 's384', 'p256', 'app_out']; TGTS = ['fine', 'lab', 'low', 'alex2', 'cat']; CELLS = ['가', '나', '다', '라']
R = {}; BOOT = {}
for fz in sorted(glob.glob(f'{FD}/feat_sub-*.npz')):
    sub = os.path.basename(fz)[5:-4]; z = np.load(fz); keys = [str(k) for k in z['keys']]; ntr = int(z['n_train'])
    uid = [k.split('/')[-1] for k in keys]; cats = np.array([k.split('/')[0] for k in keys]); ix = np.array([TU[u] for u in uid])
    tr, te = np.arange(ntr), np.arange(ntr, len(keys)); ct, ce = cats[tr], cats[te]; CL = sorted(set(ct))
    Y0 = {'fine': T['fine'][ix][:, None].astype(np.float64), 'lab': T['lab'][ix].astype(np.float64), 'cat': np.array([[1.0 * (c == k) for k in CL] for c in cats])}
    okall = {'fine': T['fine_ok'][ix] & ~np.isnan(T['fine'][ix])}
    for t in ('low', 'alex2'):   # train 물체로 PCA 10
        A = T[t][ix].astype(np.float64); mu = A[tr].mean(0); U, S, Vt = np.linalg.svd(A[tr] - mu, full_matrices=False); Y0[t] = (A - mu) @ Vt[:10].T
    R[sub] = {}
    for f in FEATS:
        X = z[f].astype(np.float64); R[sub][f] = {}
        Xc = X.copy(); Xc[tr] = cat_center(X[tr], ct); Xc[te] = cat_center(X[te], ce, X[tr], ct)
        for t in TGTS:
            Y = Y0[t]; ok = okall.get(t, np.ones(len(keys), bool)); Yc = Y.copy()
            if t != 'cat':   # 범주 평균 = 정답 있는 train 물체로
                Yc[tr] = cat_center(Y[tr], ct, Y[tr][ok[tr]], ct[ok[tr]]); Yc[te] = cat_center(Y[te], ce, Y[tr][ok[tr]], ct[ok[tr]])
            for cell, (XX, YY) in zip(CELLS, ((X, Y), (X, Yc), (Xc, Y), (Xc, Yc))):
                if t == 'cat' and cell in ('나', '라'): continue
                for kind in ('lin', 'ker'):
                    sc = acc if t == 'cat' else mcorr
                    P, lam = readout(XX[tr], XX[te], YY[tr], ok[tr], kind, sc)
                    o = ok[te]; v = sc(P[o], YY[te][o]); w = None if t == 'cat' else wcorr(P[o], YY[te][o], ce[o])
                    R[sub][f].setdefault(t, {})[f'{cell}_{kind}'] = {'v': round(v, 4), 'within': None if w is None else round(w, 4), 'lam': lam}
                    if cell == '라' and kind == 'lin' and f in ('a1024', 'v384'): BOOT.setdefault(sub, {}).setdefault(t, {})[f] = (P[o], YY[te][o])
    for t, d in BOOT.get(sub, {}).items():
        if 'a1024' in d and 'v384' in d:
            (Pa, Ya), (Pb, Yb) = d['a1024'], d['v384']; n = len(Ya); bs = []
            for _ in range(2000):
                i = rng.integers(0, n, n); bs.append(mcorr(Pa[i], Ya[i]) - mcorr(Pb[i], Yb[i]))
            R[sub]['diff_라_lin_' + t] = [round(mcorr(Pa, Ya) - mcorr(Pb, Yb), 4), round(float(np.nanpercentile(bs, 2.5)), 4), round(float(np.nanpercentile(bs, 97.5)), 4)]
    print('A01_READ', sub, {f: {t: R[sub][f][t].get('라_lin', R[sub][f][t].get('가_lin'))['v'] for t in TGTS} for f in ('a1024', 'v384', 's384')}, flush=True)
json.dump(R, open(OUT, 'w'), ensure_ascii=False, indent=1); print('A01_READ_DONE')
