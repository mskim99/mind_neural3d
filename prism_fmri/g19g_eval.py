# G-19g (CPU): 3D 형상 임베딩 예측기가 "예측 범주의 평균 b"보다 정답에 가까운가 — 세 방법 + 참고 릿지, 같은 fold 공정 비교
#  분할: train UID 범주 층화 5겹(seed 0), 같은 UID는 피험자가 달라도 같은 fold. 표준화 · 범주 평균 · 하이퍼파라미터는 바깥 fold 학습 UID만(안쪽 5겹)
#  b = N(예측 범주의 학습 UID y 평균). 출처 ㉮ P-10 Semantic 예측(train) · ㉯ 몸통 → 범주 선형 분류(one-hot 릿지) OOF · ㉰ 정답 범주
#  ① b  ② N((1 − λ) b + λ N(릿지(x)))  ③ N(b + λ r_k), r_k = 잔차(y − b_GT범주) 릿지 예측을 학습 잔차 PCA k차원에 사영  ③′ k = 전 차원  (참고) N(릿지(x))
#   잔차 정답은 학습 물체의 GT 범주 평균 기준(물체별 편차만 배우게), 적용은 예측 범주 b에 더함
#   릿지는 출력에 선형이라 PCA 계수 릿지 = 전 차원 잔차 릿지 예측을 같은 PCA 공간에 사영한 것과 같음(같은 α) — 그래서 한 번 풀고 k마다 사영
#  지표: Δ = cos(ê, y) − cos(b, y) 승률 · 평균 / 중앙 · 범주 층화 bootstrap 95 %, 같은 범주 양자택일(같은 fold · 같은 실제 범주), 범주 맞음 / 틀림, 음성 대조(같은 예측 범주 안에서 r 섞기)
# 사용: python g19g_eval.py --out /home/oem/jhj/MinD-3D++/prism_g19g [--subs 1 | 1,6]
import os, json, argparse, numpy as np
p = argparse.ArgumentParser(); p.add_argument('--out', required=True); p.add_argument('--subs', default='1'); p.add_argument('--srcs', default='ga,na,da'); p.add_argument('--lam3', default='0,0.25,0.5,0.75,1,1.5'); p.add_argument('--tag', default=''); a = p.parse_args()
W = '/home/oem/jhj/MinD-3D++'; O = a.out; os.makedirs(O, exist_ok=True)
Z = np.load(f'{W}/prism_g19/in/gt_emb_train.npz'); zn = [str(x).split('/')[-1] for x in Z['name']]; zc = {u: str(x).split('/')[0] for u, x in zip(zn, Z['name'])}
zok = Z['ok'].astype(bool) if 'ok' in Z else np.ones(len(zn), bool); E = Z['emb'].astype(np.float64); E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-8; zi = {u: i for i, u in enumerate(zn)}
SUBS = [int(s) for s in a.subs.split(',')]
FX = {}
for s in SUBS:
    F = np.load(f'{W}/prism_g16/feat/sub-{s:04d}.npz'); FX[s] = {str(x).split('/')[-1]: v for x, v in zip(F['name_tr'], F['trunk_tr'].astype(np.float64))}
U = [u for u in zn if zok[zi[u]] and all(u in FX[s] for s in SUBS)]; n = len(U)
Y = np.stack([E[zi[u]] for u in U]); CT = np.array([zc[u] for u in U]); CATS = sorted(set(CT)); ci = {c: i for i, c in enumerate(CATS)}
comp = np.load(f'{W}/prism_g17/infer_train/sub-0001_keep/components.npz', allow_pickle=True); cls = [str(c) for c in comp['classes']]
P10 = {str(nn).split('/')[-1]: cls[int(cp)] for nn, cp in zip(comp['name'], comp['cls_pred'])}; CP10 = np.array([P10[u] for u in U])
L104 = set(l.strip() for l in open(f'{W}/prism_g19/in/train104_uid.txt') if l.strip()); M104 = np.array([u in L104 for u in U])
rng = np.random.default_rng(0)
def strat_folds(cats, k=5, seed=0):
    r = np.random.default_rng(seed); f = np.zeros(len(cats), int)
    for c in np.unique(cats): ii = np.where(cats == c)[0]; r.shuffle(ii); f[ii] = np.arange(len(ii)) % k
    return f
FOLD = strat_folds(CT)
N_ = lambda V: V / (np.linalg.norm(V, axis=-1, keepdims=True) + 1e-8)
ALPH = np.logspace(-2, 5, 15); LAM2 = np.round(np.arange(0, 1.01, 0.1), 2); LAM3 = [float(x) for x in a.lam3.split(',')]; KS = [8, 16, 32, 64, 128, 1024]
def xrows(idx):  # 학습 행: 피험자들 쌓기(같은 UID는 같은 fold) → (X, 원래 물체 인덱스)
    X = np.concatenate([np.stack([FX[s][U[i]] for i in idx]) for s in SUBS]); return X, np.concatenate([idx] * len(SUBS))
def x1(idx): return np.stack([FX[1][U[i]] for i in idx])
class Ridge:
    def __init__(s, X, T):
        s.m, s.sd = X.mean(0), X.std(0) + 1e-6; Zt = (X - s.m) / s.sd; s.Z = Zt; s.tm = T.mean(0); s.T = T - s.tm
        s.K = Zt @ Zt.T / Zt.shape[1]; s.w, s.V = np.linalg.eigh(s.K); s.VT = s.V.T @ s.T
    def pred(s, Xn, al):
        Kn = ((Xn - s.m) / s.sd) @ s.Z.T / s.Z.shape[1]; return Kn @ (s.V @ (s.VT / (s.w + al)[:, None])) + s.tm
def cmeans(idx): return {c: N_(Y[idx][CT[idx] == c].mean(0)) for c in CATS if (CT[idx] == c).any()}
def bvec(cm, cats, fallback): return np.stack([cm.get(c, fallback) for c in cats])
def logit_pred(tr, te):   # ㉯ 몸통 → 범주: 서버 venv에 sklearn이 없어 로지스틱 대신 one-hot 릿지 분류(argmax, α 1 고정)
    Xtr, rows = xrows(tr); T = np.eye(len(CATS))[[ci[c] for c in CT[rows]]]; r = Ridge(Xtr, T)
    return np.array(CATS)[np.argmax(r.pred(x1(te), 1.0), 1)]
def predcat(src, tr, te):
    if src == 'ga': return CP10[te]
    if src == 'da': return CT[te]
    return logit_pred(tr, te)
def fit_select(tr, src):
    """바깥 학습 UID tr 안쪽 5겹: 릿지 α(y), 잔차 α, λ2, (k, λ3) 고르기 — 안쪽 검증 물체의 평균 cos(최종 ê) 최대"""
    fi = strat_folds(CT[tr], seed=1); best = {}
    sc_r = np.zeros(len(ALPH)); sc2 = np.zeros((len(ALPH), len(LAM2))); sc3 = np.zeros((len(ALPH), len(KS), len(LAM3)))
    for k in range(5):
        itr, ite = tr[fi != k], tr[fi == k]; cm = cmeans(itr); fb = N_(Y[itr].mean(0)); b = bvec(cm, predcat(src, itr, ite), fb); y = Y[ite]
        X, rows = xrows(itr); Rg = Ridge(X, Y[rows]); R = Y[rows] - bvec(cm, CT[rows], fb); Rr = Ridge(X, R)
        Rc = R - R.mean(0); _, _, Vt = np.linalg.svd(Rc[: len(itr)], full_matrices=False); Xi = x1(ite)
        for ia, al in enumerate(ALPH):
            pr = N_(Rg.pred(Xi, al)); sc_r[ia] += np.sum(np.sum(pr * y, 1))
            for il, l in enumerate(LAM2): sc2[ia, il] += np.sum(np.sum(N_((1 - l) * b + l * pr) * y, 1))
            rr = Rr.pred(Xi, al); mu = Rr.tm
            for ik, kk in enumerate(KS):
                rk = rr if kk >= Vt.shape[0] or kk == 1024 else mu + (rr - mu) @ Vt[:kk].T @ Vt[:kk]
                for il, l in enumerate(LAM3): sc3[ia, ik, il] += np.sum(np.sum(N_(b + l * rk) * y, 1))
    best['ridge'] = {'alpha': float(ALPH[np.argmax(sc_r)])}
    i, j = np.unravel_index(np.argmax(sc2), sc2.shape); best['c2'] = {'alpha': float(ALPH[i]), 'lam': float(LAM2[j])}
    s3 = sc3[:, :-1]; i, j, l = np.unravel_index(np.argmax(s3), s3.shape); best['c3'] = {'alpha': float(ALPH[i]), 'k': KS[j], 'lam': float(LAM3[l])}
    s3p = sc3[:, -1]; i, l = np.unravel_index(np.argmax(s3p), s3p.shape); best['c3p'] = {'alpha': float(ALPH[i]), 'k': 1024, 'lam': float(LAM3[l])}
    return best
def run(src):
    PRED = {k: np.zeros_like(Y) for k in ('b', 'ridge', 'c2', 'c3', 'c3p', 'c3_shuf', 'c3p_shuf')}; PC = np.empty(n, dtype=object); SEL = []
    for k in range(5):
        tr, te = np.where(FOLD != k)[0], np.where(FOLD == k)[0]; bs = fit_select(tr, src); SEL.append(bs)
        cm = cmeans(tr); fb = N_(Y[tr].mean(0)); pc = predcat(src, tr, te); PC[te] = pc; b = bvec(cm, pc, fb)
        X, rows = xrows(tr); Rg = Ridge(X, Y[rows]); R = Y[rows] - bvec(cm, CT[rows], fb); Rr = Ridge(X, R)
        Rc = R - R.mean(0); _, _, Vt = np.linalg.svd(Rc[: len(tr)], full_matrices=False); Xi = x1(te)
        PRED['b'][te] = b; pr = N_(Rg.pred(Xi, bs['ridge']['alpha'])); PRED['ridge'][te] = pr
        pr2 = N_(Rg.pred(Xi, bs['c2']['alpha'])); PRED['c2'][te] = N_((1 - bs['c2']['lam']) * b + bs['c2']['lam'] * pr2)
        for key in ('c3', 'c3p'):
            s = bs[key]; rr = Rr.pred(Xi, s['alpha']); mu = Rr.tm; kk = s['k']
            rk = rr if kk == 1024 else mu + (rr - mu) @ Vt[:kk].T @ Vt[:kk]
            PRED[key][te] = N_(b + s['lam'] * rk)
            sh = rk.copy()   # 음성 대조: 같은 예측 범주 안에서 r 섞기(이 fold 검증 물체끼리)
            for c in np.unique(pc):
                ii = np.where(pc == c)[0]
                if len(ii) > 1: sh[ii] = rk[rng.permutation(ii)]
            PRED[key + '_shuf'][te] = N_(b + s['lam'] * sh)
        print(src, 'fold', k, json.dumps(bs), flush=True)
    return PRED, PC, SEL
def afc(Ehat, mask):
    acc = []
    for i in np.where(mask)[0]:
        jj = np.where((CT == CT[i]) & (FOLD == FOLD[i]) & (np.arange(n) != i))[0]
        if len(jj): acc.append(np.mean(Ehat[i] @ Y[i] > Ehat[i] @ Y[jj].T))
    return float(np.mean(acc))
def summ(PRED, PC, mask, key):
    cb = np.sum(PRED['b'] * Y, 1); ce = np.sum(PRED[key] * Y, 1); d = (ce - cb)[mask]; cats = CT[mask]
    bs = []
    for _ in range(2000):
        idx = np.concatenate([rng.choice(np.where(cats == c)[0], (cats == c).sum()) for c in np.unique(cats)]); bs.append(d[idx].mean())
    pcok = (PC == CT)
    return {'n': int(mask.sum()), 'cos': float(ce[mask].mean()), 'cos_b': float(cb[mask].mean()), 'win': float(np.mean(d > 1e-6)), 'tie': float(np.mean(np.abs(d) <= 1e-6)), 'lose': float(np.mean(d < -1e-6)),
            'd_mean': float(d.mean()), 'd_median': float(np.median(d)), 'd_ci95': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], 'afc': afc(PRED[key], mask),
            'win_catok': float(np.mean((ce - cb)[mask & pcok] > 1e-6)) if (mask & pcok).any() else None, 'd_catok': float((ce - cb)[mask & pcok].mean()) if (mask & pcok).any() else None,
            'win_catx': float(np.mean((ce - cb)[mask & ~pcok] > 1e-6)) if (mask & ~pcok).any() else None, 'd_catx': float((ce - cb)[mask & ~pcok].mean()) if (mask & ~pcok).any() else None,
            'n_catok': int((mask & pcok).sum()), 'macro_win': float(np.mean([np.mean((ce - cb)[mask & (CT == c)] > 1e-6) for c in CATS if (mask & (CT == c)).any()]))}
RES = {'subs': SUBS, 'n': n, 'lam3': LAM3, 'by_src': {}}
for src in a.srcs.split(','):
    PRED, PC, SEL = run(src); R = {'sel': SEL, 'predcat_acc': float(np.mean(PC == CT)), 'predcat_acc_104': float(np.mean((PC == CT)[M104]))}
    for key in ('b', 'ridge', 'c2', 'c3', 'c3p', 'c3_shuf', 'c3p_shuf'):
        R[key] = {'all': summ(PRED, PC, np.ones(n, bool), key), 't104': summ(PRED, PC, M104, key)}
        print(src, key, 'all', json.dumps({k: R[key]['all'][k] for k in ('cos', 'win', 'd_mean', 'd_ci95', 'afc')}), flush=True)
    RES['by_src'][src] = R
    np.savez(f'{O}/pred_s{"".join(map(str, SUBS))}{a.tag}_{src}.npz', U=np.array(U), Y=Y, CT=CT, PC=PC.astype(str), FOLD=FOLD, **{k: v.astype(np.float32) for k, v in PRED.items()})
json.dump(RES, open(f'{O}/result_s{"".join(map(str, SUBS))}{a.tag}.json', 'w'), indent=1); print('G19G_DONE')
