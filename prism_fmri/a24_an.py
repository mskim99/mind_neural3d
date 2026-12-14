# -*- coding: utf-8 -*-
# A-24 분석 (5090): A-22 ① 분석(a22_an.py)과 같은 식을 피험자 6 · 8에
#  세밀함 상관 = 생성물 진단 렌더 band_hi 대 자극 band_hi(V-5 v5_feat) 범주 안 상관, 쌍 순서, 순열 p (범주 안 섞기 2,000)
#  차이 = 범주 안 물체 짝 부트스트랩 95 % (5,000) + 바꿔치기 p — 자기 − 섞음(갈래 · 피질), 자기 − 조향 없음, 피질 − 갈래
#  + 8지표 · CLIP 범주 · α 크기 · α 대 세밀함 변화 상관
# 사용: python a24_an.py <출력 json> [피험자 …]
import os, re, sys, json, numpy as np
W = '/home/oem/jhj/MinD-3D++'; T0 = f'{W}/prism_a24'; rng = np.random.default_rng(0); NB = 5000
z5 = np.load(f'{W}/tmp/v5_feat.npz'); IH = [str(n) for n in z5['names']].index('band_hi'); SF = {str(k).split('/')[-1]: v[IH] for k, v in zip(z5['keys'], z5['feat'])}
TE = [l.strip() for l in open(f'{W}/data/fMRI-Shape/annotations/core_test_list.txt') if l.strip()]
U = [k.split('/')[-1] for k in TE]; C = np.array([k.split('/')[0] for k in TE]); GRP = [np.where(C == c)[0] for c in sorted(set(C))]; stim = np.array([SF[u] for u in U])
def cen_g(x, grp):
    x = np.asarray(x, float).copy()
    for g in grp: x[g] -= x[g].mean()
    return x
def wr(x, y, grp): return float(np.corrcoef(cen_g(x, grp), cen_g(y, grp))[0, 1])
def conc(x):
    a = n = 0
    for g in GRP:
        i, j = np.triu_indices(len(g), 1); sx, sy = np.sign(x[g[i]] - x[g[j]]), np.sign(stim[g[i]] - stim[g[j]]); m = (sx != 0) & (sy != 0); a += (sx[m] == sy[m]).sum(); n += m.sum()
    return round(float(a / n), 3)
def perm_p(x):
    r = wr(x, stim, GRP); xc, yc = cen_g(x, GRP), cen_g(stim, GRP); nul = np.empty(2000)
    for t in range(2000):
        yy = yc.copy()
        for g in GRP: yy[g] = yc[rng.permutation(g)]
        nul[t] = np.corrcoef(xc, yy)[0, 1]
    return round(float((1 + (nul >= r).sum()) / 2001), 4)
def values(p):
    V = {}
    for l in open(p, errors='ignore'):
        m = re.match(r'^(?:R2\|)?(2way|10way|LPIPS|PSNR|SSIM|CD|EMD|FPD)\s+([-0-9.]+)', l.strip())
        if m and m.group(1) not in V: V[m.group(1)] = float(m.group(2))
    return V
LAB = {'none': '조향 없음', 'br': '갈래 값 (자기)', 'brsh': '갈래 값 예측 범주 안 섞음', 'cx': '피질 원 신호 값 (자기)', 'cxsh': '피질 값 예측 범주 안 섞음'}
OUT = {}
for k in (sys.argv[2:] or ['8', '6']):
    T = f'{T0}/s{k}'; RE = {}; o = {'gen': {}, 'diff': {}, 'alpha': {}}
    for s in LAB:
        p = f'{T}/react/react_{s}.npz'
        if not os.path.exists(p): continue
        q = np.load(p); M = {str(u).split('/')[-1]: (float(q['feat'][i][IH]), float(q['bright'][i])) for i, u in enumerate(q['uid'])}
        RE[s] = (np.array([M[u][0] for u in U]), np.array([M[u][1] for u in U]))
        J = json.load(open(f'{T}/clip/{s}.json')) if os.path.exists(f'{T}/clip/{s}.json') else {}
        o['gen'][s] = {'label': LAB[s], 'hf_wr': round(wr(RE[s][0], stim, GRP), 3), 'p': perm_p(RE[s][0]), 'pair': conc(RE[s][0]), 'bright': round(float(RE[s][1].mean()), 1),
                       'values': values(f'{T}/out/values_{s}.txt'), 'cat_ok': round(float(np.mean([J[u]['pred'] == c for u, c in zip(U, C) if u in J])), 3) if J else None}
    def diff(a, b):
        ha, hb = RE[a][0], RE[b][0]; d0 = wr(ha, stim, GRP) - wr(hb, stim, GRP); bs = np.empty(NB); sw = np.empty(NB)
        for t in range(NB):
            idx = np.concatenate([rng.choice(g, len(g)) for g in GRP]); cc = C[idx]; gg = [np.where(cc == c)[0] for c in sorted(set(cc))]
            bs[t] = wr(ha[idx], stim[idx], gg) - wr(hb[idx], stim[idx], gg)
            m = rng.random(len(U)) < 0.5; sw[t] = wr(np.where(m, hb, ha), stim, GRP) - wr(np.where(m, ha, hb), stim, GRP)
        return {'d': round(d0, 3), 'ci95': [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)], 'p_swap': round(float((1 + (np.abs(sw) >= abs(d0)).sum()) / (NB + 1)), 4), 'd_pair': round(conc(ha) - conc(hb), 3)}
    for a, b in [('cx', 'cxsh'), ('br', 'brsh'), ('cx', 'none'), ('br', 'none'), ('cxsh', 'none'), ('brsh', 'none'), ('cx', 'br')]:
        if a in RE and b in RE: o['diff'][f'{a}−{b}'] = diff(a, b)
    R = json.load(open(f'{T}/in/runs_a24.json', encoding='utf-8'))
    for s in ('br', 'brsh', 'cx', 'cxsh'):
        if s in RE and 'none' in RE:
            al = np.array([R[s][u]['alpha'] for u in U]); d = RE[s][0] - RE['none'][0]; db = RE[s][1] - RE['none'][1]
            o['alpha'][s] = {'abs_mean': round(float(np.abs(al).mean()), 3), 'r_alpha_dhf_within': round(wr(al, d, GRP), 3), 'r_alpha_dbright': round(float(np.corrcoef(al, db)[0, 1]), 3), 'n_dbright15': int((np.abs(db) > 15).sum())}
    OUT[f's{k}'] = o
    for s, v in o['gen'].items(): print(k, s, v, flush=True)
    for s, v in o['diff'].items(): print(k, s, v, flush=True)
    for s, v in o['alpha'].items(): print(k, 'α', s, v, flush=True)
json.dump(OUT, open(sys.argv[1], 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
