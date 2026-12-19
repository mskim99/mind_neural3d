# -*- coding: utf-8 -*-
# A19 중간 관문 (인계 할 일 4): 7명 "전체 − Base" — 10-way · CD(물체별 짝 차) · 2-way · PSNR
#  전체 = 1 · 6 · 8 A14S3_a14_s<k>(A14 S3 세트 그대로), 2 · 3 · 5 · 7 A19_full_s<k> / Base = Base md 2-1절 5090 표(1 a12_Rnb, 나머지 A15_nb_s<k>)
#  7명 평균 10-way 차 ≥ −0.015 → 종료 코드 0 (2 · 3 · 5 · 7 끄기 진행), 아니면 1
# 사용: python a19_gate.py --out <json>
import json, argparse, sys, numpy as np
p = argparse.ArgumentParser(); p.add_argument('--out', required=True); a = p.parse_args()
FE = '/home/oem/jhj/fair_eval/fair_eval'
FULL = {k: (f'A14S3_a14_s{k}' if k in '168' else f'A19_x_full_s{k}' if k in '235' else f'A19_full_s{k}') for k in '1235678'}   # 12-19 배분 변경: 2 · 3 · 5 전체 = 4090 생성 GLB를 5090에서 평가(A19_x_full_s<k>)
BASE = {k: ('a12_Rnb' if k == '1' else f'A15_nb_s{k}') for k in '1235678'}
KEYS = ['R2|2way', 'R2|10way', 'R2|PSNR', 'CD']
def vals(n): d = dict(l.rstrip('\n').split('\t')[:2] for l in open(f'{FE}/out/{n}/values.txt') if '\t' in l); return {k: float(d[k]) for k in KEYS}
def cdobj(n):
    L = list(open(f'{FE}/out/{n}/dist_perobj.csv')); h = L[0].strip().split(','); i, j = h.index('uid'), h.index('CD')
    o = {}
    for l in L[1:]: r = l.strip().split(','); o.setdefault(r[i], []).append(float(r[j]))
    return {u: float(np.mean(v)) for u, v in o.items()}
R = {}; D = []
for k in FULL:
    f, b = vals(FULL[k]), vals(BASE[k]); cf, cb = cdobj(FULL[k]), cdobj(BASE[k]); us = sorted(set(cf) & set(cb)); d = [cf[u] - cb[u] for u in us]; D += d
    R[k] = {'full': f, 'base': b, 'diff': {x: f[x] - b[x] for x in KEYS}, 'cd_pair': float(np.mean(d)), 'n': len(us)}
    print(f'[s{k}] 10-way {f["R2|10way"]:.4f} − {b["R2|10way"]:.4f} = {f["R2|10way"] - b["R2|10way"]:+.4f} | CD 짝 차 {np.mean(d):+.3f} ({len(us)})', flush=True)
m = float(np.mean([R[k]['diff']['R2|10way'] for k in R])); rg = np.random.default_rng(0); D = np.array(D)
bs = [rg.choice(D, len(D)).mean() for _ in range(5000)]
R['mean'] = {'10way': m, 'cd_pair': float(D.mean()), 'cd_ci': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], **{x: float(np.mean([R[k]['diff'][x] for k in FULL])) for x in KEYS}}
json.dump(R, open(a.out, 'w'), indent=1)
print(f'GATE 7명 평균 10-way 차 {m:+.4f} (기준 ≥ −0.015) | CD 짝 차 {D.mean():+.3f} [{R["mean"]["cd_ci"][0]:+.3f}, {R["mean"]["cd_ci"][1]:+.3f}]', flush=True)
sys.exit(0 if m >= -0.015 else 1)
