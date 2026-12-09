# G-19p 판정 지표 (CPU): cos_all.npz · ehat.npz → ㉠ · ㉡ 표
#  Δ = cos(ê, y) − cos(b, y) (|Δ| ≤ 1e-6 동률). 피험자 균등 평균 = UID마다 7명 Δ 평균. 95 % 구간 = 같은 범주 안 UID 재표집(UID의 7명 · 조건 함께) 2,000회
#  같은 범주 양자택일: 같은 fold · 같은 실제 범주 다른 UID y_v에 대해 cos(ê_su, y_u) > cos(ê_su, y_v), 피험자 · 물체 평균. 기존 릿지(같은 규약) = 피험자별 몸통 → y 릿지 OOF(α 0.316, G-19g 선택값)
#  ㉡: ② − ①, ② − ③(순환 donor), ② − ④ 정답 cos 짝차, 세 비교 동시 구간(본페로니, 98.33 %)
# 사용: python g19p_analyze.py --dir <prism_g19p>
import json, argparse, numpy as np
p = argparse.ArgumentParser(); p.add_argument('--dir', required=True); a = p.parse_args(); O = a.dir
C = np.load(f'{O}/cos_all.npz', allow_pickle=True); EH = np.load(f'{O}/ehat.npz'); FOLD, CT, PC, U = C['FOLD'], C['CT'], C['PC'], C['U']
Y = EH['Y'].astype(np.float32); NS, n = C['b'].shape; rng = np.random.default_rng(0); CATS = sorted(set(CT))
SUBS = ['sub-0001', 'sub-0002', 'sub-0003', 'sub-0005', 'sub-0006', 'sub-0007', 'sub-0008']
idx_c = {c: np.where(CT == c)[0] for c in CATS}
def boot(v, B=2000, q=(2.5, 97.5)):
    bs = [np.mean(np.concatenate([v[rng.choice(idx_c[c], len(idx_c[c]))] for c in CATS])) for _ in range(B)]; return [float(np.percentile(bs, q[0])), float(np.percentile(bs, q[1]))]
def afc(E):
    acc = []
    for s in range(NS):
        S = E[s].astype(np.float32) @ Y.T
        for i in range(n):
            jj = np.where((CT == CT[i]) & (FOLD == FOLD[i]))[0]; jj = jj[jj != i]
            if len(jj): acc.append(np.mean(S[i, i] > S[i, jj]))
    return float(np.mean(acc))
# 기존 릿지 같은 규약
def ridge_afc():
    import os
    X = np.stack([np.load(f'{O}/feat/{s}.npz')['x'] for s in SUBS]); names = [str(x).split('/')[-1] for x in np.load(f'{O}/feat/{SUBS[0]}.npz')['name']]
    ii = [names.index(u) for u in U]; X = X[:, ii].astype(np.float64); E = np.zeros((NS, n, Y.shape[1]), np.float32); cosr = np.zeros((NS, n))
    for s in range(NS):
        for k in range(5):
            tr, te = np.where(FOLD != k)[0], np.where(FOLD == k)[0]; m, sd = X[s, tr].mean(0), X[s, tr].std(0) + 1e-6; Zt = (X[s, tr] - m) / sd; ym = Y[tr].mean(0)
            K = Zt @ Zt.T / Zt.shape[1]; w = np.linalg.solve(K + 0.316 * np.eye(len(tr)), Y[tr] - ym); pr = ((X[s, te] - m) / sd) @ Zt.T / Zt.shape[1] @ w + ym
            pr /= np.linalg.norm(pr, axis=1, keepdims=True); E[s, te] = pr; cosr[s, te] = (pr * Y[te]).sum(1)
    return afc(E), cosr
R = {'n_uid': int(n), 'subjects': SUBS}; ok = (PC == CT[None])
af_r, cos_ridge = ridge_afc(); R['ridge_afc'] = af_r
CONDS = ['c1_shared', 'c2_own', 'c3_donor', 'c3_swapavg', 'c4_mean6', 'c5_off', 'ctl_eta0', 'ctl_rshuf', 'ctl_subjconst']
for k in CONDS + ['ridge']:
    cc = cos_ridge if k == 'ridge' else C[k]; d = cc - C['b']; du = d.mean(0)
    r = {'cos': float(cc.mean()), 'cos_b': float(C['b'].mean()), 'win_u': float(np.mean(du > 1e-6)), 'tie_u': float(np.mean(np.abs(du) <= 1e-6)), 'd_mean': float(du.mean()), 'd_median': float(np.median(du)), 'd_ci95': boot(du),
         'win_pairs': float(np.mean(d > 1e-6)), 'per_subject': {SUBS[s]: {'win': float(np.mean(d[s] > 1e-6)), 'd_mean': float(d[s].mean())} for s in range(NS)},
         'catok': {'win': float(np.mean(d[ok] > 1e-6)), 'd_mean': float(d[ok].mean()), 'n': int(ok.sum())}, 'catx': {'win': float(np.mean(d[~ok] > 1e-6)) if (~ok).any() else None, 'd_mean': float(d[~ok].mean()) if (~ok).any() else None, 'n': int((~ok).sum())},
         'macro_win': float(np.mean([np.mean(du[idx_c[c]] > 1e-6) for c in CATS]))}
    R[k] = r; print(k, json.dumps({x: r[x] for x in ('cos', 'win_u', 'd_mean', 'd_ci95', 'catok')}), flush=True)
for k in ('b', 'c2_own', 'c1_shared'): R[f'afc_{k}'] = afc(EH[k]); print('afc', k, R[f'afc_{k}'], flush=True)
print('afc ridge', af_r)
# ㉡ 짝차 (본페로니 3)
q = (100 * 0.05 / 6, 100 - 100 * 0.05 / 6)
for nm, k in (('own_minus_shared', 'c1_shared'), ('own_minus_donor', 'c3_donor'), ('own_minus_mean6', 'c4_mean6'), ('own_minus_off', 'c5_off'), ('own_minus_swapavg', 'c3_swapavg')):
    d = (C['c2_own'] - C[k]); du = d.mean(0)
    R[nm] = {'mean': float(du.mean()), 'ci_bonf': boot(du, q=q), 'win_u': float(np.mean(du > 1e-6)), 'catok_mean': float(d[ok].mean())}
    print(nm, json.dumps(R[nm]), flush=True)
c2 = R['c2_own']; g1 = c2['win_u'] > 0.5 and c2['d_ci95'][0] > 0 and R['afc_c2_own'] > max(0.5, af_r) and c2['catok']['d_mean'] > 0 and R['ctl_rshuf']['d_mean'] < c2['d_mean'] / 2
g2 = g1 and all(R[x]['ci_bonf'][0] > 0 for x in ('own_minus_shared', 'own_minus_donor', 'own_minus_mean6')) and all(R[x]['catok_mean'] > 0 for x in ('own_minus_shared', 'own_minus_donor', 'own_minus_mean6'))
R['verdict'] = {'g1_shape': bool(g1), 'g2_perceptive': bool(g2)}; print('VERDICT', R['verdict'])
json.dump(R, open(f'{O}/analysis.json', 'w'), indent=1); print('G19P_ANALYZE_DONE')
