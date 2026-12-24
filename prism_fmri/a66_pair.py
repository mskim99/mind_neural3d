# A66: 물체별 CD · EMD 짝 차 (점 뽑기 시드 5개 평균 → 물체 재표집 2만 회, 시드 42). 사용: a66_pair.py <out.json> <이름=dist 폴더 ...> -- <a-b ...>
import csv, sys, json, os, numpy as np
o, *R = sys.argv[1:]; i = R.index('--'); D = dict(x.split('=', 1) for x in R[:i]); X = {}; O = {}
for n, p in D.items():
    d = {}
    for x in csv.DictReader(open(f'{p}/dist_perobj.csv')): d.setdefault(x['uid'], []).append((float(x['CD']), float(x['EMD'])))
    assert all(len(v) == 5 for v in d.values()), n; X[n] = {k: np.mean(v, 0) for k, v in d.items()}
U = sorted(next(iter(X.values()))); ix = np.random.default_rng(42).integers(0, len(U), (20000, len(U)))
for n, p in D.items(): assert set(X[n]) == set(U), n; m = np.mean([X[n][u] for u in U], 0); O[n] = {'FPD': json.load(open(f'{p}/fpd.json'))['FPD'], 'CD': m[0], 'EMD': m[1]}; print(n, ' '.join(f'{k} {v:.4f}' for k, v in O[n].items()))
for q in R[i + 1:]:
    a, b = q.split('-'); d = np.array([X[a][u] - X[b][u] for u in U]); m = d[ix].mean(1); c = np.percentile(m, [2.5, 97.5], 0)
    for j, n in enumerate(('CD', 'EMD')): O[f'{q} {n}'] = [d[:, j].mean(), c[0, j], c[1, j], int((d[:, j] < 0).sum()), len(U)]; print(f'{q} {n} {d[:, j].mean():+.4f} [{c[0, j]:+.4f}, {c[1, j]:+.4f}] 좋아진 {(d[:, j] < 0).sum()} / {len(U)}')
json.dump(O, open(o, 'w'), ensure_ascii=False, indent=1, default=float)
