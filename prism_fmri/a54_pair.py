# A54: 물체별 CD · EMD 짝 차 (점 뽑기 시드 5개 평균 → 물체 재표집 2만 회, 시드 0). 사용: python a54_pair.py <out 폴더> <켬 이름> <끔 이름> [...쌍 더]
import csv, sys, numpy as np
F, *P = sys.argv[1:]
def rd(n):
    d = {}
    for x in csv.DictReader(open(f'{F}/{n}/dist_perobj.csv')): d.setdefault(x['uid'], []).append((float(x['CD']), float(x['EMD'])))
    assert all(len(v) == 5 for v in d.values()), n; return {k: np.mean(v, 0) for k, v in d.items()}
for on, off in zip(P[::2], P[1::2]):
    a, b = rd(on), rd(off); assert set(a) == set(b), (on, off, len(a), len(b)); K = sorted(a); A = np.array([a[k] for k in K]); B = np.array([b[k] for k in K]); d = A - B
    m = d[np.random.default_rng(0).integers(0, len(d), (20000, len(d)))].mean(1); q = np.percentile(m, [2.5, 97.5], 0)
    for i, n in enumerate(('CD', 'EMD')): print(f'{on} − {off} | {n} {B[:, i].mean():.4f} → {A[:, i].mean():.4f} | 차 {d[:, i].mean():+.4f} [{q[0, i]:+.4f}, {q[1, i]:+.4f}] | 좋아진 물체 {(d[:, i] < 0).sum()} / {len(K)}')
