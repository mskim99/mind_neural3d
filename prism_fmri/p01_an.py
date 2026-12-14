# -*- coding: utf-8 -*-
# P01 ① 분석 (CPU): 머리 출력 섞기 — 비중 w_k = softmax(−d̃_k / τ), d̃ = (d − min_k d) / (mean_k d − min_k d) (사례마다 거리 크기를 맞춤)
#  τ 0 = 가장 가까운 한 명, ∞ = 균등. 섞는 것 = 출력(범주 확률 · 세밀함 예측)의 가중 평균
#  ⓑ 사례 X(학습한 피험자)는 자기 머리를 뺀 6개, ⓐ 4번은 7개. 고르기: ⓑ 7개 평균 (가중 − 균등) 범주 정확도가 가장 큰 (W, 표준화, τ) → ⓐ에 한 번만
#  잴 것: 범주 정확도(test 104), 세밀함 상관(A-9 전체 표준화 s₁, ok만 — 참고로 머리 정답 app_target.npz s₁도)
# 사용: python p01_an.py <p01 폴더> <W> <out json>
import sys, os, json, numpy as np
D, W, OUT = sys.argv[1:4]; rng = np.random.default_rng(0)
TAUS = [0, 0.1, 0.3, 1, 3, np.inf]; WS = ['W1', 'W2_train', 'W2_test']; NORMS = ['ga', 'na']
def tgt(p):
    z = np.load(p); return {str(k).split('/')[-1]: (float(z['app'][i, 0]), bool(z['ok'][i])) for i, k in enumerate(z['keys'])}
TG, TH = tgt(f'{W}/prism_a9/app_target_global.npz'), tgt(f'{W}/data/shape_targets/app_target.npz')
def weights(d, tau):   # d [H] 또는 [H, N]
    d = np.asarray(d, float); m = d.min(0, keepdims=True); s = d.mean(0, keepdims=True) - m; dn = (d - m) / np.where(s > 0, s, 1)
    if tau == 0: w = (dn == dn.min(0, keepdims=True)).astype(float)
    elif np.isinf(tau): w = np.ones_like(dn)
    else: w = np.exp(-dn / tau)
    return w / w.sum(0, keepdims=True)
def case(X):
    z = np.load(f'{D}/p01_{X}.npz'); subs = [str(s) for s in z['subs']]; cls = [str(c) for c in z['classes']]; keys = [str(k) for k in z['keys']]
    y = np.array([cls.index(k.split('/')[0]) for k in keys]); u = [k.split('/')[-1] for k in keys]
    fg = np.array([TG.get(x, (np.nan, False))[0] for x in u]); okg = np.array([TG.get(x, (0, False))[1] for x in u])
    fh = np.array([TH.get(x, (np.nan, False))[0] for x in u]); okh = np.array([TH.get(x, (0, False))[1] for x in u])
    H = [k for k, s in enumerate(subs) if s != X]
    return dict(z=z, y=y, fg=fg, okg=okg, fh=fh, okh=okh, H=H, own=subs.index(X) if X in subs else None, subs=subs)
def score(c, norm, wv):   # wv [H] 또는 [H, N]
    P = c['z'][f'prob_{norm}'][c['H']]; A = c['z'][f'app_{norm}'][c['H']]
    w = wv if wv.ndim == 2 else np.repeat(wv[:, None], P.shape[1], 1)
    pm = (w[:, :, None] * P).sum(0); am = (w * A).sum(0)
    hit = (pm.argmax(1) == c['y']).astype(float)
    return hit, float(np.corrcoef(am[c['okg']], c['fg'][c['okg']])[0, 1]), float(np.corrcoef(am[c['okh']], c['fh'][c['okh']])[0, 1])
def dist(c, Wn):
    z = c['z']; return z['d1'][c['H']] if Wn == 'W1' else z['d2_train' if Wn == 'W2_train' else 'd2_test'][c['H']]
CASES = sorted(f[4:-4] for f in os.listdir(D) if f.startswith('p01_sub') and f.endswith('.npz'))
LOO = [x for x in CASES if x != 'sub-0004']; R = {'cases': {}, 'grid': {}}
C = {x: case(x) for x in CASES}
for X, c in C.items():
    r = {}
    for norm in NORMS:
        for Wn in WS:
            for tau in TAUS:
                h, fgc, fhc = score(c, norm, weights(dist(c, Wn), tau)); r[f'{norm}|{Wn}|{tau}'] = {'acc': round(h.mean(), 4), 'fine_g': round(fgc, 4), 'fine_h': round(fhc, 4)}
        # 참고: 정답으로 고른 머리 하나(상한), 자기 머리(ⓑ)
        accs = [(c['z'][f'prob_{norm}'][k].argmax(1) == c['y']).mean() for k in range(len(c['subs']))]
        r[f'{norm}|best_single'] = {'acc': round(float(max(accs[k] for k in c['H'])), 4), 'who': c['subs'][max(c['H'], key=lambda k: accs[k])]}
        r[f'{norm}|each_head'] = {c['subs'][k]: round(float(accs[k]), 4) for k in range(len(c['subs']))}
        if c['own'] is not None:
            o = c['own']; A = c['z'][f'app_{norm}'][o]
            r[f'{norm}|own'] = {'acc': round(float(accs[o]), 4), 'fine_g': round(float(np.corrcoef(A[c['okg']], c['fg'][c['okg']])[0, 1]), 4)}
    r['d2_train'] = {c['subs'][k]: round(float(c['z']['d2_train'][k]), 4) for k in c['H']}
    R['cases'][X] = r
# 고르기 (ⓑ 7개 평균 가중 − 균등, 같은 표준화의 균등과)
best = None
for norm in NORMS:
    for Wn in WS:
        for tau in TAUS[:-1]:
            d = [R['cases'][x][f'{norm}|{Wn}|{tau}']['acc'] - R['cases'][x][f'{norm}|W1|inf']['acc'] for x in LOO]
            R['grid'][f'{norm}|{Wn}|{tau}'] = {'mean_diff': round(float(np.mean(d)), 4), 'n_ge_0.02': int(sum(v >= 0.02 for v in d)), 'per': [round(v, 4) for v in d],
                                              'mean_acc': round(float(np.mean([R['cases'][x][f'{norm}|{Wn}|{tau}']['acc'] for x in LOO])), 4)}
            if best is None or np.mean(d) > best[1]: best = ((norm, Wn, tau), float(np.mean(d)))
(norm, Wn, tau), _ = best; R['chosen'] = {'norm': norm, 'W': Wn, 'tau': tau}
for nm in NORMS: R['grid'][f'{nm}|uniform'] = {'mean_acc': round(float(np.mean([R['cases'][x][f'{nm}|W1|inf']['acc'] for x in LOO])), 4)}
R['grid']['own_mean'] = {nm: round(float(np.mean([R['cases'][x][f'{nm}|own']['acc'] for x in LOO])), 4) for nm in NORMS}
if 'sub-0004' in C:   # ⓐ 4번: 고른 설정 한 번 + 짝 부트스트랩
    c = C['sub-0004']; hw, _, _ = score(c, norm, weights(dist(c, Wn), tau)); hu, _, _ = score(c, norm, weights(dist(c, Wn), np.inf))
    h0, _, _ = score(c, norm, weights(dist(c, Wn), 0)); dd = hw - hu; bs = [dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(5000)]
    R['s4'] = {'weighted': round(hw.mean(), 4), 'uniform': round(hu.mean(), 4), 'nearest': round(h0.mean(), 4), 'diff': round(dd.mean(), 4),
               'ci95': [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)], 'best_single': R['cases']['sub-0004'][f'{norm}|best_single'],
               'fine_g': {k: R['cases']['sub-0004'][f'{norm}|{Wn}|{t}']['fine_g'] for k, t in (('weighted', tau), ('uniform', np.inf), ('nearest', 0))}}
json.dump(R, open(OUT, 'w'), ensure_ascii=False, indent=1, default=str)
print('P01_AN chosen', R['chosen'], '| ⓑ grid best', best[1], '| 4번', R.get('s4'))
