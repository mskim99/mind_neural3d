# A-18 ③ (학습 없음, 선형): 자극 영상 프레임 0 물체 영역 평균 L*(물체 = min RGB < 235)를 P-10 특징(var · sem · 이음)에서 읽기
#  특징 = G-13 특징 파일(prism_g13/feat/<sub>.npz, P-10 체크포인트 forward), train 1,300 → test 104, 릿지(알파 train 안 5겹, 상관 기준)
#  잴 것: test 예측 vs 정답 r, 순열 p(10,000번), 범주 안 r(정답 · 예측 모두 test 범주 평균 뺌), train 예측 분포(㉣ 세트 z 표준화용)
# 사용: python a18_read.py <feat npz> <frames 폴더> <out json>
import sys, json, numpy as np
from PIL import Image
F, FR, O = sys.argv[1:4]; Z = np.load(F); rng = np.random.default_rng(0)
def lstar(u):
    a = np.asarray(Image.open(f'{FR}/{u}/0.png').convert('RGB')).astype(np.float64); m = a.min(2) < 235; a = a[m] / 255
    lin = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4); Y = lin @ np.array([0.2126, 0.7152, 0.0722])
    return float(np.mean(np.where(Y > 216 / 24389, 116 * np.cbrt(Y) - 16, Y * 24389 / 27)))
ntr = [str(x) for x in Z['name_tr']]; nte = [str(x) for x in Z['name_te']]
ytr = np.array([lstar(k.split('/')[1]) for k in ntr]); yte = np.array([lstar(k.split('/')[1]) for k in nte]); cte = np.array([k.split('/')[0] for k in nte])
LAM = [10.0 ** e for e in np.arange(-2, 6, 0.5)]
def fit(X, y, lam): mx, my = X.mean(0), y.mean(); U, S, Vt = np.linalg.svd(X - mx, full_matrices=False); w = Vt.T @ ((S / (S ** 2 + lam)) * (U.T @ (y - my))); return lambda Q: (Q - mx) @ w + my
def cv(X, y):
    idx = rng.permutation(len(X)); fo = np.array_split(idx, 5); sc = []
    for lam in LAM:
        p = np.zeros(len(y))
        for f in fo: t = np.setdiff1d(idx, f); p[f] = fit(X[t], y[t], lam)(X[f])
        sc.append(np.corrcoef(p, y)[0, 1])
    return LAM[int(np.nanargmax(sc))]
def resid(v): v = v.copy(); [v.__setitem__(cte == c, v[cte == c] - v[cte == c].mean()) for c in set(cte)]; return v
R = {'target': 'frame0 object mean L*', 'train_mean': round(float(ytr.mean()), 2), 'test_mean': round(float(yte.mean()), 2), 'feat': {}}
for name, X0 in (('var', ('var',)), ('sem', ('sem',)), ('var+sem', ('var', 'sem'))):
    Xtr = np.concatenate([Z[k + '_tr'] for k in X0], 1).astype(np.float64); Xte = np.concatenate([Z[k + '_te'] for k in X0], 1).astype(np.float64)
    m, s = Xtr.mean(0), Xtr.std(0) + 1e-6; Xtr, Xte = (Xtr - m) / s, (Xte - m) / s
    lam = cv(Xtr, ytr); f = fit(Xtr, ytr, lam); p = f(Xte); r = float(np.corrcoef(p, yte)[0, 1])
    null = np.array([np.corrcoef(p, rng.permutation(yte))[0, 1] for _ in range(10000)]); pv = float((1 + (null >= r).sum()) / 10001)
    rw = float(np.corrcoef(resid(p), resid(yte))[0, 1])
    ptr = np.zeros(len(ytr)); idx = rng.permutation(len(ytr))
    for fo in np.array_split(idx, 5): t = np.setdiff1d(idx, fo); ptr[fo] = fit(Xtr[t], ytr[t], lam)(Xtr[fo])   # train 예측 분포(안 본 겹)
    R['feat'][name] = {'lam': lam, 'r': round(r, 4), 'p': round(pv, 5), 'r_within_cat': round(rw, 4), 'pred_train_mean': round(float(ptr.mean()), 3), 'pred_train_sd': round(float(ptr.std()), 3),
                       'pred_test': {k.split('/')[1]: round(float(v), 3) for k, v in zip(nte, p)}}
    print(f'{name}: λ {lam:.3g} · r {r:.3f} (p {pv:.4f}) · 범주 안 r {rw:.3f} · train 예측 평균 {ptr.mean():.2f} sd {ptr.std():.2f}', flush=True)
R['gt_test'] = {k.split('/')[1]: round(float(v), 2) for k, v in zip(nte, yte)}
json.dump(R, open(O, 'w'), indent=0); print('A18_READ_DONE · 정답 L* train 평균', R['train_mean'], '· test', R['test_mean'])
