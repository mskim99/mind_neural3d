# G-19p 통제 ② 1 · 2 (CPU): 촬영 회차 · 제시 순서 메타데이터 점검 + 회차 · 순서만으로 형상 잔차(y − b)를 예측해 보기 (0 근처여야)
#  메타: annotations/sub_000N_beh/shape_<N>_<run>.csv — 회차 = 파일 번호, 순서 = 회차 안 trials.thisN, UID = stim_path. 메타는 진단에만 씀(모델 입력 아님)
#  분할 · b는 G-19p와 같음(범주 층화 5겹 seed 0, b = 그 피험자 P-10 예측 범주의 학습 UID y 평균)
#  특징 = 회차 원-핫(32) + 순서 / 최대 + 그 제곱 → 잔차 릿지(α 안쪽 5겹), ê = N(b + λ r_meta), λ ∈ {0, .25, .5, 1} 안쪽 5겹 → Δ = cos(ê, y) − cos(b, y)
# 사용: python g19p_meta.py --feat <prism_g19p/feat> --out <prism_g19p>
import os, re, glob, json, argparse, numpy as np
p = argparse.ArgumentParser(); p.add_argument('--feat', required=True); p.add_argument('--out', required=True); a = p.parse_args()
W = '/home/oem/jhj/MinD-3D++'; AN = f'{W}/data/fMRI-Shape/annotations'
SUBS = ['sub-0001', 'sub-0002', 'sub-0003', 'sub-0005', 'sub-0006', 'sub-0007', 'sub-0008']
Z = np.load(f'{W}/prism_g19/in/gt_emb_train.npz'); zn = [str(x).split('/')[-1] for x in Z['name']]; zi = {u: i for i, u in enumerate(zn)}
zok = Z['ok'].astype(bool) if 'ok' in Z else np.ones(len(zn), bool); E = Z['emb'].astype(np.float64); E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-8
N_ = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-8)
def meta(sub):
    n = int(sub[-1]); M = {}
    for f in glob.glob(f'{AN}/sub_000{n}_beh/*.csv'):
        run = int(re.search(r'_(\d+)\.csv$', f).group(1)); L = open(f).read().splitlines(); h = L[0].split(','); ip, it = h.index('stim_path'), h.index('trials.thisN')
        for l in L[1:]:
            c = l.split(',')
            if len(c) <= max(ip, it) or not c[ip].strip(): continue
            u = c[ip].strip().split('/')[-1].replace('.mp4', '')
            try: M.setdefault(u, []).append((run, int(float(c[it]))))
            except ValueError: pass
    return M
def strat_folds(cats, k=5, seed=0):
    r = np.random.default_rng(seed); f = np.zeros(len(cats), int)
    for c in np.unique(cats): ii = np.where(cats == c)[0]; r.shuffle(ii); f[ii] = np.arange(len(ii)) % k
    return f
def ridge(Xt, T, al):
    m, s = Xt.mean(0), Xt.std(0) + 1e-6; Zt = (Xt - m) / s; tm = T.mean(0); w = np.linalg.solve(Zt.T @ Zt + al * np.eye(Zt.shape[1]), Zt.T @ (T - tm))
    return lambda Xn: ((Xn - m) / s) @ w + tm
R = {'subjects': {}}
for sub in SUBS:
    D = np.load(f'{a.feat}/{sub}.npz'); names = [str(x).split('/')[-1] for x in D['name']]; cats = [str(x).split('/')[0] for x in D['name']]
    M = meta(sub); keep = [i for i, u in enumerate(names) if zok[zi[u]] and u in M]
    miss = [u for u in names if u not in M]; multi = sum(len(M[u]) > 1 for u in names if u in M)
    U = [names[i] for i in keep]; CT = np.array([cats[i] for i in keep]); PCc = np.array([str(D['cls_pred'][i]) for i in keep]); Y = np.stack([E[zi[u]] for u in U])
    run = np.array([M[u][0][0] for u in U]); order = np.array([M[u][0][1] for u in U]); nr = run.max()
    F = np.concatenate([np.eye(nr)[run - 1], (order / max(order.max(), 1))[:, None], ((order / max(order.max(), 1)) ** 2)[:, None]], 1)
    # 범주 × 회차 분포: 범주별 회차 평균 · 순서 평균의 범주 간 차이(카이제곱 근사 대신 범위)
    crun = {c: float(run[CT == c].mean()) for c in sorted(set(CT))}; cord = {c: float(order[CT == c].mean()) for c in sorted(set(CT))}
    FOLD = strat_folds(CT); oof = np.zeros_like(Y); B = np.zeros_like(Y); lam_sel = []
    for k in range(5):
        tr, te = np.where(FOLD != k)[0], np.where(FOLD == k)[0]
        cm = {c: N_(Y[tr][CT[tr] == c].mean(0)) for c in set(CT[tr])}; fb = N_(Y[tr].mean(0))
        bt = np.stack([cm.get(c, fb) for c in PCc]); B[te] = bt[te]
        Rt = Y[tr] - np.stack([cm[c] for c in CT[tr]])
        fi = strat_folds(CT[tr], seed=1); best, bp = -1e9, None
        for al in (1.0, 10.0, 100.0, 1000.0):
            for lam in (0.0, 0.25, 0.5, 1.0):
                sc = 0
                for j in range(5):
                    itr, ite = tr[fi != j], tr[fi == j]; cmi = {c: N_(Y[itr][CT[itr] == c].mean(0)) for c in set(CT[itr])}; fbi = N_(Y[itr].mean(0))
                    ri = ridge(F[itr], Y[itr] - np.stack([cmi[c] for c in CT[itr]]), al)(F[ite]); bi = np.stack([cmi.get(c, fbi) for c in PCc[ite]])
                    sc += np.sum(np.sum(N_(bi + lam * ri) * Y[ite], 1))
                if sc > best: best, bp = sc, (al, lam)
        lam_sel.append(bp); rr = ridge(F[tr], Rt, bp[0])(F[te]); oof[te] = N_(bt[te] + bp[1] * rr)
        # 잔차 설명력(λ와 무관): 회차 · 순서 릿지가 실제 잔차를 얼마나 맞히나 (OOF R², α 100 고정)
    resid = Y - np.stack([N_(Y[FOLD != FOLD[i]][CT[FOLD != FOLD[i]] == CT[i]].mean(0)) for i in range(len(U))])
    pr = np.zeros_like(resid)
    for k in range(5):
        tr, te = np.where(FOLD != k)[0], np.where(FOLD == k)[0]; pr[te] = ridge(F[tr], resid[tr], 100.0)(F[te])
    r2 = 1 - ((resid - pr) ** 2).sum() / ((resid - resid.mean(0)) ** 2).sum()
    d = np.sum(oof * Y, 1) - np.sum(B * Y, 1)
    R['subjects'][sub] = {'n': len(U), 'missing_meta': len(miss), 'multi_trials': int(multi), 'runs': int(nr), 'order_max': int(order.max()),
                          'cat_run_mean_range': [min(crun.values()), max(crun.values())], 'cat_order_mean_range': [min(cord.values()), max(cord.values())],
                          'resid_r2_oof': float(r2), 'delta_mean': float(d.mean()), 'win': float(np.mean(d > 1e-6)), 'sel_alpha_lambda': lam_sel}
    print(sub, json.dumps(R['subjects'][sub]), flush=True)
json.dump(R, open(f'{a.out}/meta_control.json', 'w'), indent=1); print('G19P_META_DONE')
