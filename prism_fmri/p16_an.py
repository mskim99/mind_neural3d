# -*- coding: utf-8 -*-
# P-16 분석 (5090): 4×4 LoRA 교환 표 + 얼린 원본 — 칸마다 8지표 · CLIP 범주 정확도 · 1단계 덩어리 수(26-연결, packbits 풀어 셈)
#  행마다: 자기 LoRA − 남의 LoRA 평균, 남의 LoRA 평균 − 얼린 원본 (10-way 차 + 물체별 CD 짝 차 부트스트랩 5,000)
#  순열 검정: 열 이름(LoRA 피험자)을 24가지로 섞어 "대각 평균 − 대각 밖 평균" (10-way · CD)
# 사용: python p16_an.py <출력 json>
import os, re, sys, json, glob, itertools, numpy as np
from scipy import ndimage
W = '/home/oem/jhj/MinD-3D++'; V = '/home/oem/jhj/fair_eval/fair_eval/out'; SUBS = [1, 6, 7, 8]; COLS = SUBS + ['frz']
TE = [l.strip() for l in open(f'{W}/data/fMRI-Shape/annotations/core_test_list.txt') if l.strip()]
U = [k.split('/')[-1] for k in TE]; CAT = {k.split('/')[-1]: k.split('/')[0] for k in TE}
def where(r, c):   # (평가 이름, CLIP json, 1단계 폴더)
    if r in (7, 8) and c in (r, 'frz'):
        t = 'lora' if c == r else 'frz'; return f'g33_s{r}_{t}', f'{W}/prism_g33/clip/g33_s{r}_{t}.json', f'{W}/prism_g33/s{r}/ss_{t}'
    if (r, c) == (1, 'frz'):
        return 'g27B2_frz_s1', f'{W}/prism_g27/B2/clip/g27B2_frz_s1.json', f'{W}/prism_p16/x1_frz/ss'
    b = 'b' if (r, c) == (6, 6) and os.path.exists(f'{V}/p16_x6_6b/values.txt') else ''   # 6:6 방향 보정 렌더 빠짐 → 다시 잰 것 (fix_p16_x66.sh)
    return f'p16_x{r}_{c}{b}', f'{W}/prism_p16/clip/p16_x{r}_{c}{b}.json', f'{W}/prism_p16/x{r}_{c}/ss'
def values(E):
    o = {}
    for l in open(f'{V}/{E}/values.txt', errors='ignore'):
        m = re.match(r'^(?:R2\|)?(2way|10way|LPIPS|PSNR|SSIM|CD|EMD|FPD)\s+([-0-9.]+)', l.strip())
        if m and m.group(1) not in o: o[m.group(1)] = float(m.group(2))
    return o
def cdobj(E):
    d = {}
    for l in list(open(f'{V}/{E}/dist_perobj.csv'))[1:]:
        u, s, cd = l.split(',')[:3]; d.setdefault(u.split('/')[-1].replace('.glb', ''), []).append(float(cd))
    return np.array([np.mean(d[u]) for u in U])
def clipacc(p):
    J = json.load(open(p)); return float(np.mean([J[u]['pred'] == CAT[u] for u in U]))
def blobs(d):
    fs = sorted(glob.glob(f'{d}/*/occ.npy'))
    if len(fs) != 104: return None
    n = []
    for f in fs:
        a = np.load(f); a = np.unpackbits(a)[:64 ** 3].reshape(64, 64, 64) if a.dtype == np.uint8 and a.ndim == 1 else a
        n.append(ndimage.label(a.astype(bool), np.ones((3, 3, 3)))[1])
    return float(np.mean(n))
rng = np.random.default_rng(0); NB = 5000
def boot(d): d = d[~np.isnan(d)]; b = [rng.choice(d, len(d)).mean() for _ in range(NB)]; return [round(float(d.mean()), 4), round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)]
T = {}; CD = {}
for r in SUBS:
    for c in COLS:
        E, cj, ss = where(r, c); k = f'{r}:{c}'
        if not os.path.exists(f'{V}/{E}/values.txt'): T[k] = None; print('없음', k, E); continue
        T[k] = {'eval': E, **values(E), 'clip': clipacc(cj) if os.path.exists(cj) else None, 'blobs': blobs(ss)}; CD[k] = cdobj(E)
out = {'cells': T, 'rows': {}}
for r in SUBS:
    oth = [c for c in SUBS if c != r]; k0 = f'{r}:{r}'; kf = f'{r}:frz'
    if T.get(k0) is None or T.get(kf) is None or any(T.get(f'{r}:{c}') is None for c in oth): continue
    o10 = np.mean([T[f'{r}:{c}']['10way'] for c in oth]); ocd = np.mean([CD[f'{r}:{c}'] for c in oth], 0)
    out['rows'][r] = {'own_10way': T[k0]['10way'], 'others_10way': round(float(o10), 4), 'frz_10way': T[kf]['10way'],
                      'own_minus_others_10way': round(T[k0]['10way'] - o10, 4), 'others_minus_frz_10way': round(o10 - T[kf]['10way'], 4),
                      'own_minus_others_CD': boot(CD[k0] - ocd), 'others_minus_frz_CD': boot(ocd - CD[kf]), 'own_minus_frz_CD': boot(CD[k0] - CD[kf])}
if all(T.get(f'{r}:{c}') for r in SUBS for c in SUBS):
    for m in ('10way', 'CD', 'clip'):
        M = np.array([[T[f'{r}:{c}'][m] for c in SUBS] for r in SUBS]); n = len(SUBS)
        stat = lambda P: np.mean([M[i, P[i]] for i in range(n)]) - np.mean([M[i, j] for i in range(n) for j in range(n) if j != P[i]])
        obs = stat(list(range(n))); null = [stat(list(p)) for p in itertools.permutations(range(n))]
        p = (np.sum(np.array(null) >= obs - 1e-12) if m != 'CD' else np.sum(np.array(null) <= obs + 1e-12)) / len(null)
        out[f'perm_{m}'] = {'diag_minus_off': round(float(obs), 4), 'p': round(float(p), 4), 'n_perm': len(null)}
json.dump(out, open(sys.argv[1], 'w'), indent=1, ensure_ascii=False)
for k, v in T.items(): print(k, v and {m: (round(x, 4) if isinstance(x, float) else x) for m, x in v.items()})
for r, v in out['rows'].items(): print('행', r, v)
for m in ('10way', 'CD', 'clip'):
    if f'perm_{m}' in out: print('순열', m, out[f'perm_{m}'])
